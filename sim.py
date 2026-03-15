"""
图像-文本对齐相似度记录回调（不修改项目原有文件，按需引入使用）
- 随机固定 10 个训练样本，每轮验证后计算这 10 个样本的 image-text 余弦相似度
- 绘制相似度柱状图并写入 TensorBoard
"""
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
import pytorch_lightning as pl


def _move_batch_to_device(batch, device):
    """把 batch 里的 tensor 移到 device，保持 dict 结构。"""
    x, y = batch
    out_x = []
    for item in x:
        if torch.is_tensor(item):
            out_x.append(item.to(device))
        elif isinstance(item, dict):
            out_x.append({k: v.to(device) if torch.is_tensor(v) else v for k, v in item.items()})
        else:
            out_x.append(item)
    return out_x, y.to(device)


def compute_alignment_similarity(pl_module, txt_means, vis_means):
    """
    对每个样本、每个 level 算余弦相似度，再对 level 取平均得到每个样本一个标量。
    txt_means / vis_means: list of 3 tensors, each (B, dim)
    返回: (B,) 的相似度，已 detach 且 cpu。
    """
    assert len(txt_means) == len(vis_means)
    sims_per_level = []
    for t, v in zip(txt_means, vis_means):
        # (B,)
        s = F.cosine_similarity(t, v, dim=-1)
        sims_per_level.append(s)
    # (3, B) -> (B,)
    sims = torch.stack(sims_per_level, dim=0).mean(dim=0)
    return sims.detach().cpu().numpy()


class AlignmentLoggingCallback(pl.Callback):
    """
    每轮验证结束后，对固定 10 个样本计算 image-text 相似度并画图写入 TensorBoard。
    """

    def __init__(self, full_dataset, train_indices_for_fold, num_samples=10, seed=42):
        """
        full_dataset: 完整 QaTa 数据集（与 train 用的 root/csv 一致的那份）
        train_indices_for_fold: 当前 fold 的训练集索引（Subset 在 full_dataset 上的下标）
        num_samples: 固定采样的样本数，默认 10
        seed: 随机采样的种子，保证每轮用的是同一 10 个样本
        """
        super().__init__()
        self.full_dataset = full_dataset
        self.train_indices = np.asarray(train_indices_for_fold)
        self.num_samples = min(num_samples, len(self.train_indices))
        self.seed = seed
        self.sample_indices = None   # 在 setup 里从 train_indices 里随机选 10 个
        self.loader = None
        self.sample_filenames = []

    def setup(self, trainer, pl_module, stage=None):
        if self.sample_indices is not None:
            return
        rng = np.random.default_rng(self.seed)
        self.sample_indices = rng.choice(
            self.train_indices, size=self.num_samples, replace=False
        )
        subset = Subset(self.full_dataset, self.sample_indices)
        self.loader = DataLoader(subset, batch_size=self.num_samples, shuffle=False, num_workers=0)
        if hasattr(self.full_dataset, "image_list"):
            self.sample_filenames = [self.full_dataset.image_list[i] for i in self.sample_indices]
        else:
            self.sample_filenames = [f"sample_{i}" for i in range(self.num_samples)]

    def on_validation_epoch_end(self, trainer, pl_module):
        self.setup(trainer, pl_module)
        device = next(pl_module.parameters()).device
        pl_module.eval()
        with torch.no_grad():
            batch = next(iter(self.loader))
            x, _ = _move_batch_to_device(batch, device)
            preds, txt_means, vis_means = pl_module(x)
        pl_module.train()

        sims = compute_alignment_similarity(pl_module, txt_means, vis_means)
        assert len(sims) == self.num_samples

        fig = self._plot_similarity(sims)
        if trainer.logger is not None and hasattr(trainer.logger, "experiment"):
            trainer.logger.experiment.add_figure(
                "alignment/cosine_similarity_10_samples",
                fig,
                global_step=trainer.global_step,
            )
        plt.close(fig)

    def _plot_similarity(self, sims):
        fig, ax = plt.subplots(figsize=(10, 4))
        x = np.arange(len(sims))
        bars = ax.bar(x, sims, color="steelblue", edgecolor="navy", alpha=0.8)
        ax.axhline(y=0, color="gray", linestyle="-", linewidth=0.5)
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("Cosine similarity (avg over levels)")
        ax.set_xlabel("Sample index")
        ax.set_title("Image-Text alignment (fixed 10 samples)")
        if len(self.sample_filenames) == len(sims):
            short_names = [n[:20] + "…" if len(n) > 20 else n for n in self.sample_filenames]
            ax.set_xticks(x)
            ax.set_xticklabels(short_names, rotation=45, ha="right")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        return fig


# ---------------------------------------------------------------------------
# 使用方式（在 train.py 中）：
# ---------------------------------------------------------------------------
# 1. 在文件顶部增加导入：
#    from alignment_logging_callback import AlignmentLoggingCallback
#
# 2. 在 for fold, (train_idx, valid_idx) in enumerate(...): 循环内，
#    创建 callback 并加入 Trainer 的 callbacks 列表，例如：
#
#    alignment_cb = AlignmentLoggingCallback(
#        full_dataset=ds,
#        train_indices_for_fold=train_idx,
#        num_samples=10,
#        seed=42,
#    )
#
#    trainer = pl.Trainer(
#        ...
#        callbacks=[model_ckpt, alignment_cb],
#        ...
#    )
#
# 3. 训练时每轮验证结束后，TensorBoard 的 "alignment/cosine_similarity_10_samples"
#    会出现一张柱状图，横轴为 10 个固定样本，纵轴为该样本的 image-text 余弦相似度（三层平均）。
