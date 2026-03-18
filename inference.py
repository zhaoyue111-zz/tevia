import os
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="lightning_fabric")

import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from utils.dataset import QaTa
from engine.wrapper import TeViaWrapper
from utils.util import get_parser
import matplotlib.pyplot as plt
from PIL import Image
import torchvision
from utils.config import CfgNode
import sys
# 让反序列化能找到 __main__.CfgNode
sys.modules['__main__'].CfgNode = CfgNode

class InferenceEngine:
    def __init__(self, model_path, args):
        """
        推理引擎初始化
        Args:
            model_path: 训练好的模型检查点路径
            args: 模型配置参数
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.args = args

        # 加载模型
        self.model = TeViaWrapper(args).to(self.device)
        ckpt = torch.load(model_path, map_location='cpu', weights_only=False)["state_dict"]
        self.model.load_state_dict(ckpt, strict=True)
        self.model.eval()

        # 获取tokenizer用于文本编码
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained("microsoft/BiomedVLP-CXR-BERT-specialized",trust_remote_code=True)

        print(f"Model loaded from {model_path}")
        print(f"Device: {self.device}")

    def prepare_input(self, image_path, text_prompt):
        """
        准备推理输入
        Args:
            image_path: 目标图像路径
            text_prompt: 文本提示
        Returns:
            model_input: 模型输入格式
        """
        # 图像预处理
        from monai.transforms import Compose, LoadImage, EnsureChannelFirst, NormalizeIntensity, ToTensor

        transform = Compose([
            LoadImage(image_only=True, reader='PILReader'),
            EnsureChannelFirst(),
            # NormalizeIntensity(channel_wise=True),
            ToTensor()
        ])

        image = transform(image_path) # [1,224,224]
        # if image.shape[0] == 1:  # 如果是单通道，复制为3通道
        #     image = image.repeat(3, 1, 1) # [B,1,224,224]

        # 文本编码
        text_encoding = self.tokenizer.encode_plus(
            text_prompt,
            padding='max_length',
            max_length=24,
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )

        text_input = {
            'input_ids': text_encoding['input_ids'],
            'attention_mask': text_encoding['attention_mask']
        }

        # 创建伪ground truth (推理时不需要，但模型接口要求)
        gt = torch.zeros(1, 1, 224, 224)  # [B,1,224,224]

        return ([image.unsqueeze(0), text_input, gt], gt)

    def compute_similarity_heatmap(self, word_pixel_sim, text_input):
        """
        计算像素-文本相似度热力图
        Args:
            word_pixel_sim: [B, L, H, W] 词-像素相似度
            text_input: 文本输入字典
        Returns:
            heatmap: [B, H, W] 聚合相似度热力图
        """
        # 获取有效的词（排除特殊token）
        ids = text_input['input_ids']
        mask = text_input['attention_mask']

        if isinstance(ids, torch.Tensor):
            if ids.ndim == 2:
                ids = ids[0]
            input_ids = ids.detach().cpu().tolist()  # -> [L]
        else:
            input_ids = ids[0] if isinstance(ids, list) and len(ids) > 0 and isinstance(ids[0], list) else ids

        if isinstance(mask, torch.Tensor):
            if mask.ndim == 2:
                mask = mask[0]
            attention_mask = mask.detach().cpu().tolist()
        else:
            attention_mask = mask[0] if isinstance(mask, list) and len(mask) > 0 and isinstance(mask[0], list) else mask

        # 转换为tokens
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids)

        # 提取有效词的相似度图
        valid_sim_maps = []
        for i, (mask, token) in enumerate(zip(attention_mask, tokens)):
            if mask == 1 and token not in ["[CLS]", "[SEP]", "[PAD]"]:
                valid_sim_maps.append(word_pixel_sim[0, i])  # [H, W]

        if len(valid_sim_maps) == 0:
            # 如果没有有效词，返回全1热力图
            return torch.ones_like(word_pixel_sim[0, 0])

        # 聚合策略：取最大值或平均值
        stacked_maps = torch.stack(valid_sim_maps, dim=0)  # [N, H, W]

        # 使用最大值聚合（更关注最相关的区域）
        heatmap = stacked_maps.max(dim=0)[0]  # [H, W]

        return heatmap

    def refine_pseudo_label(self, pseudo_label, similarity_heatmap, threshold=0.3):
        """
        使用相似度热力图优化伪标签
        Args:
            pseudo_label: [H, W] 原始伪标签 (二值化)
            similarity_heatmap: [H, W] 相似度热力图
            threshold: 相似度阈值，低于此值的像素将被过滤
        Returns:
            refined_label: [H, W] 优化后的伪标签
        """
        # 二值化伪标签
        binary_pseudo = (pseudo_label > 0.5).float()

        # 应用相似度阈值
        similarity_mask = (similarity_heatmap > threshold).float()

        # 相似度加权：保留高相似度区域
        refined_label = binary_pseudo * similarity_mask

        # 可选：使用软权重而不是硬阈值
        # refined_label = binary_pseudo * similarity_heatmap

        return refined_label

    def inference_single_sample(self, image_path, text_prompt, similarity_threshold=0.3):
        """
        对单个样本进行完整推理
        Args:
            image_path: 图像路径
            text_prompt: 文本提示
            similarity_threshold: 相似度阈值
        Returns:
            dict: 包含各种结果的字典
        """
        # 准备输入
        model_input, gt = self.prepare_input(image_path, text_prompt) # [[[1,1,224,224],{"attention_mask":[1,24],"input_ids":[1,24]},[1,1,224,224]],[1,1,224,224]]

        # 移动到设备
        image = model_input[0].to(self.device) #[1,1,224,224]
        text = {k: v.to(self.device) for k, v in model_input[1].items()}
        gt = gt.to(self.device)

        with torch.no_grad():
            # 模型推理
            preds, txt_means, vis_means, word_pixel_sim = self.model.model.forward(data=[image, text, gt],epoch=0)
            # preds: [1,1,224,224]  word_pixel_sim: [1,24,224,224]
            # 获取伪标签
            pseudo_label = preds[0, 0].cpu()  # [H, W]

            # 计算相似度热力图
            similarity_heatmap = self.compute_similarity_heatmap(
                word_pixel_sim.cpu(), text
            )  # [H, W]

            # 优化伪标签
            refined_label = self.refine_pseudo_label(
                pseudo_label, similarity_heatmap, similarity_threshold
            )

            # 获取视觉特征用于分析
            # 这里我们用word_pixel_sim作为基础特征图

        return {
            'pseudo_label': pseudo_label.numpy(),  # [H,W]
            'similarity_heatmap': similarity_heatmap.numpy(),# [H,W]
            'refined_label': refined_label.numpy(),# [H,W]
            'original_pred': (pseudo_label > 0.5).numpy(),# [H,W]
            'refined_pred': (refined_label > 0.5).numpy()# [H,W]
        }

    def visualize_results(self, results, save_path='inference_results.png'):
        """
        可视化推理结果
        Args:
            results: 推理结果字典
            save_path: 保存路径
        """
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        # 原始伪标签
        axes[0, 0].imshow(results['pseudo_label'], cmap='gray')
        axes[0, 0].set_title('Original Pseudo Label')
        axes[0, 0].axis('off')

        # 相似度热力图
        im = axes[0, 1].imshow(results['similarity_heatmap'], cmap='jet', vmin=0, vmax=1)
        axes[0, 1].set_title('Similarity Heatmap')
        axes[0, 1].axis('off')
        plt.colorbar(im, ax=axes[0, 1])

        # 优化后的伪标签
        axes[0, 2].imshow(results['refined_label'], cmap='gray')
        axes[0, 2].set_title('Refined Pseudo Label')
        axes[0, 2].axis('off')

        # 二值化对比
        axes[1, 0].imshow(results['original_pred'], cmap='gray')
        axes[1, 0].set_title('Binary Original')
        axes[1, 0].axis('off')

        axes[1, 1].imshow(results['refined_pred'], cmap='gray')
        axes[1, 1].set_title('Binary Refined')
        axes[1, 1].axis('off')

        # 差异图
        diff = results['original_pred'].astype(float) - results['refined_pred'].astype(float)
        axes[1, 2].imshow(diff, cmap='RdBu', vmin=-1, vmax=1)
        axes[1, 2].set_title('Difference (Red=Removed)')
        axes[1, 2].axis('off')

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
        plt.close()

def main():
    # 解析参数
    args = get_parser()

    # 设置推理参数
    model_path = "ckpt/medseg_fold1.ckpt"  # 修改为你的模型路径
    image_path = "data/CT_MRI_DATA/Target/image/EAP/pngs/CYST_PA38_slice_051.png"  # 修改为测试图像路径
    text_prompt = "Liver segmentation. Regions 1. Dominant lobe left. Vertical band middle. Size 15–35%. Holes none. Minor regions 0. Spread broad."
    # 创建推理引擎
    engine = InferenceEngine(model_path, args)

    # 执行推理
    results = engine.inference_single_sample(
        image_path,
        text_prompt,
        similarity_threshold=0.3
    )

    # 可视化结果
    engine.visualize_results(results,save_path="right.png")

    # 打印统计信息
    print(f"\n=== 推理结果统计 ===")
    print(f"原始伪标签前景像素: {results['original_pred'].sum()}")
    print(f"优化后伪标签前景像素: {results['refined_pred'].sum()}")
    # print(f"移除的假阳性像素: {(results['original_pred'] - results['refined_pred']).sum()}")
    print(f"相似度热力图统计: min={results['similarity_heatmap'].min():.3f}, "
          f"max={results['similarity_heatmap'].max():.3f}, "
          f"mean={results['similarity_heatmap'].mean():.3f}")

if __name__ == '__main__':
    main()