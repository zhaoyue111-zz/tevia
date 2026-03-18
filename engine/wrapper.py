from transformers import AutoTokenizer

from utils.model import TeViaSeg
from monai.losses import DiceCELoss
from torchmetrics import Dice # torchmetrics version=0.11.4
from torchmetrics.classification import BinaryJaccardIndex
import torch
import torch.nn as nn
import pytorch_lightning as pl
from copy import deepcopy
import pandas as pd
import os
import sys
import numpy as np
import datetime
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from thop import profile, clever_format
import torchvision
import imageio
from torchmetrics import Metric
# -----------------------------------------------------------------------------
# wrapper.py
# -----------------------------------------------------------------------------
class TeViaWrapper(pl.LightningModule):

    @property
    def device(self):
        return self._device

    def _attach_vis_hooks(self):
        def attach(layer):
            def layer_fwd_hook(mod, inp, out):
                x = inp[0]
                v = out[0] if isinstance(out, (tuple, list)) else out
                layer._dbg_x = x.detach()
                layer._dbg_vis_out = v.detach()

            def self_hook(mod, inp, out):
                v = out[0] if isinstance(out, (tuple, list)) else out
                layer._dbg_self = v.detach()

            def cross_hook(mod, inp, out):
                v = out[0] if isinstance(out, (tuple, list)) else out
                layer._dbg_cross = v.detach()

            if getattr(layer, "_hooks_attached", False):
                return
            layer.register_forward_hook(layer_fwd_hook)
            layer.self_attn.register_forward_hook(self_hook)
            layer.cross_attn.register_forward_hook(cross_hook)
            layer._hooks_attached = True

        attach(self.model.decoder16.guide_layer)
        attach(self.model.decoder8.guide_layer)
        attach(self.model.decoder4.guide_layer)

    def __init__(self, args):

        super(TeViaWrapper, self).__init__()

        self.model = TeViaSeg(args.bert_type, args.vision_type, args.project_dim)
        self.device=args.device
        self.lr = args.lr
        self.history = {}
        self.tokenizer = AutoTokenizer.from_pretrained("microsoft/BiomedVLP-CXR-BERT-specialized",
                                                       trust_remote_code=True)

        self.loss_fn = DiceCELoss()

        # metrics_dict = {"acc": ForegroundAccuracy(), "dice": Dice(), "MIoU": BinaryJaccardIndex()}
        metrics_dict = { "dice": Dice(),
                         "MIoU": BinaryJaccardIndex() }

        self.train_metrics = nn.ModuleDict(metrics_dict)
        self.val_metrics = deepcopy(self.train_metrics)
        self.test_metrics = deepcopy(self.train_metrics)
        self.save_hyperparameters()

        # __init__ 末尾调用
        self._has_vis_hooks = False
        if not self._has_vis_hooks:
            self._attach_vis_hooks()
            self._has_vis_hooks = True

    # 1 训练前调用一次
    def configure_optimizers(self):

        optimizer = torch.optim.AdamW(self.model.parameters(),lr =  0.0003)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max =200, eta_min=1e-6)

        return {"optimizer":optimizer,"lr_scheduler":lr_scheduler}


    def sim(self, x, y):

        return F.cosine_similarity(x, y, dim=-1)

    def distanceloss(self,txt_means, vis_means):
        losses = []

        for i, (txt_mean, vis_mean) in enumerate(zip(txt_means, vis_means)):
            loss = (1 - self.sim(txt_mean, vis_mean))
            #loss = self.wasserstein_distance(txt_mean, vis_mean)
            losses.append(loss)

        total_loss = torch.mean(torch.stack(losses))
        return total_loss


    def forward(self,x):

       return self.model.forward(x,self.trainer.current_epoch)

    # train/val/test都会调用
    def shared_step(self,batch,batch_idx):
        x, y = batch
        x = [item.to(self.device) if torch.is_tensor(item) else item for item in x]
        y = y.to(self.device)

        #image, text, gt = x
        #preds = self(x)
        preds, txt_means, vis_means, word_pixel_sim= self(x)  # preds:[B,1,224,224]
        # print(image_feat.shape,text_feat.shape)

        # #preds,os1 = self(x)
        # print("[TeViaWrapper] preds.shape:",preds.shape)
        # print("[TeViaWrapper] y.shape:", y.shape)

        distanceloss = self.distanceloss(txt_means, vis_means)  #info_nce_loss  distanceloss
        dice_loss= self.loss_fn(preds, y)

        self.log("train/distanceloss", distanceloss, on_step=True, on_epoch=True, prog_bar=False, sync_dist=True)
        self.log("train/dice_loss", dice_loss, on_step=True, on_epoch=True, prog_bar=False, sync_dist=True)
        self.log("train/scale_16", self.model.decoder16.guide_layer.scale, on_step=True, on_epoch=True, prog_bar=False,
                 sync_dist=True)
        self.log("train/scale_8", self.model.decoder8.guide_layer.scale, on_step=True, on_epoch=True, prog_bar=False,
                 sync_dist=True)
        self.log("train/scale_4", self.model.decoder4.guide_layer.scale, on_step=True, on_epoch=True, prog_bar=False,
                 sync_dist=True)

        loss = self.loss_fn(preds, y) + 0.1 * distanceloss
        return {'loss': loss, 'preds': preds.detach(), 'y': y.detach(), 'word_sim': word_pixel_sim.detach()}

    # =============  *.step: 每个训练 batch 调用一次，内部调用 shared_step
    def training_step(self, batch, batch_idx):
        return self.shared_step(batch,batch_idx)

    def _tokenmap(self, tkn, H, W):
        # tkn: [B,N,C] -> [B,1,H,W] (token能量)
        m = tkn.norm(dim=2)  # [B,N]
        m = m[0].view(H, W).unsqueeze(0).unsqueeze(0)
        m = F.interpolate(m, size=(224, 224), mode='bilinear', align_corners=False)
        # 归一化到[0,1]
        mn = m.amin(dim=(2, 3), keepdim=True);
        mx = m.amax(dim=(2, 3), keepdim=True)
        return (m - mn) / (mx - mn + 1e-6)  # [1,1,224,224]

    def _log_vis_fusion(self, stage_name, layer, H, global_step):
        # 取到钩子缓存
        x = getattr(layer, "_dbg_x", None)
        s = getattr(layer, "_dbg_self", None)
        c = getattr(layer, "_dbg_cross", None)
        vout = getattr(layer, "_dbg_vis_out", None)
        if any(z is None for z in (x, s, c, vout)):
            return

        # 重建 before / delta / after
        vis_before = x + layer.self_attn_norm(s)
        delta = layer.scale * layer.cross_attn_norm(c)
        vis_after = vis_before + delta

        # 空间图
        m_before = self._tokenmap(vis_before, H, H)
        m_delta = self._tokenmap(delta, H, H)
        m_after = self._tokenmap(vis_after, H, H)

        log = self.logger.experiment
        log.add_image(f"vis_fusion/{stage_name}_before", m_before, global_step, dataformats="CHW")
        log.add_image(f"vis_fusion/{stage_name}_delta", m_delta, global_step, dataformats="CHW")
        log.add_image(f"vis_fusion/{stage_name}_after", m_after, global_step, dataformats="CHW")

    def validation_step(self, batch, batch_idx):
        outputs = self.shared_step(batch, batch_idx)
        # print("[TeViaWrapper] outputs:",outputs)  # dict:3 {'loss:', 'preds': [B,1,224,224], 'y':[B,1,224,224]}
        # 可视化分割结果（只取第一个batch）
        preds = outputs['preds'][0] # [1,224,224]
        gts = outputs['y'][0] # [1,224,224]

        grid_pred = torchvision.utils.make_grid((preds.sigmoid() > 0.5).float()) # normalize: (x-min)/(max-min)，对于二值化的mask，相当于没做normalize
        grid_gt = torchvision.utils.make_grid(gts.float())
        self.logger.experiment.add_image("val_segmentation/val_pred", grid_pred, self.current_epoch)
        self.logger.experiment.add_image("val_segmentation/val_gt", grid_gt, self.current_epoch)

        # 记录词-像素相似度热力图（仅取前5个有效词）
        if 'word_sim' in outputs:
            word_sim = outputs['word_sim']  # [B,L,H,W]
            text = batch[0][1]
            ids = text['input_ids'][0].cpu().tolist()
            mask = text['attention_mask'][0].cpu().tolist()
            tokens = self.tokenizer.convert_ids_to_tokens(ids)
            maps = word_sim[0].cpu()  # [L,H,W]
            kept = []
            for i, (m, tok) in enumerate(zip(mask, tokens)):
                if m == 1 and tok not in ["[CLS]", "[SEP]", "[PAD]"]:
                    kept.append((i, tok))
            for i, tok in kept[:5]:
                m = maps[i]
                self.logger.experiment.add_image(f"val_word_map/{tok}", m, self.current_epoch, dataformats="HW")

        # 在 validation_step 末尾加：
        self._log_vis_fusion("os16", self.model.decoder16.guide_layer, H=7, global_step=self.current_epoch)
        self._log_vis_fusion("os8", self.model.decoder8.guide_layer, H=14, global_step=self.current_epoch)
        self._log_vis_fusion("os4", self.model.decoder4.guide_layer, H=28, global_step=self.current_epoch)

        return outputs

    def test_step(self, batch, batch_idx):
        out = self.shared_step(batch, batch_idx)
        preds, y = out['preds'], out['y']
        x = batch[0]  # 原图

        # 只保存前几个样本，避免日志太大
        if batch_idx < 10:
            # 原图
            img = x[0][0].cpu().numpy()
            img = np.transpose(img, (1, 2, 0)) if img.ndim == 3 else img.squeeze()
            img = (img - img.min()) / (img.max() - img.min())  # 归一化到 0-1
            self.logger.experiment.add_image(f"test/image_{batch_idx}", img, dataformats="HWC")

            # GT
            gt = y[0].cpu().numpy().squeeze()
            self.logger.experiment.add_image(f"test/gt_{batch_idx}", gt, dataformats="HW")

            # 预测
            pred_mask = (preds[0].sigmoid() > 0.5).cpu().numpy().squeeze()
            self.logger.experiment.add_image(f"test/pred_{batch_idx}", pred_mask, dataformats="HW")

        return out
    # =====================================

    # 推理时调用
    def predict_step(self, batch, batch_idx):
        if isinstance(batch,list) and len(batch)==2:
            return self(batch[0])
        else:
            return self(batch)

    # ================ *_step_end：在分布式训练时，每个 GPU 的结果会先汇总到这里，在里面调用 metrics 并 log ======
    def shared_step_end(self,outputs,stage):
        metrics = self.train_metrics if stage=="train" else (
            self.val_metrics if stage=="val" else self.test_metrics)
        for name in metrics:
            step_metric = metrics[name](outputs['preds'], outputs['y']).item()
            self.log(f"{stage}/{name}", step_metric, prog_bar=True, sync_dist=True)
        return outputs["loss"].mean()

    def training_step_end(self, outputs):
        return {'loss':self.shared_step_end(outputs,"train")}

    def validation_step_end(self, outputs):
        return {'val_loss':self.shared_step_end(outputs,"val")}

    def test_step_end(self, outputs):
        return {'test_loss':self.shared_step_end(outputs,"test")}
    # =================================


    # ============= *_epoch_end：每个 epoch 结束后调用一次，用来计算并打印/记录整个 epoch 的平均 loss 和 metrics =========
    def shared_epoch_end(self,outputs,stage="train"):
        metrics = self.train_metrics if stage=="train" else (
            self.val_metrics if stage=="val" else self.test_metrics)

        epoch = self.trainer.current_epoch
        stage_loss = torch.mean(torch.tensor([t[(stage+"_loss").replace('train_','')] for t in outputs])).item()
        dic = {"epoch":epoch,stage+"_loss":stage_loss}

        for name in metrics:
            epoch_metric = metrics[name].compute().item()
            metrics[name].reset()
            dic[stage+"_"+name] = epoch_metric
        if stage == "val":
            self.log("hp_metric", dic["val_dice"], prog_bar=True)
        if stage != 'test':
            self.history[epoch] = dict(self.history.get(epoch, {}), **dic)
        return dic

    def training_epoch_end(self, outputs):
        dic = self.shared_epoch_end(outputs,stage="train")
        self.print(dic)
        dic.pop("epoch",None)
        self.log_dict(dic, logger=True,sync_dist=True)

    def validation_epoch_end(self, outputs):
        dic = self.shared_epoch_end(outputs,stage="val")
        self.print_bar()
        self.print(dic)
        dic.pop("epoch",None)
        self.log_dict(dic, logger=True,sync_dist=True)

        #log when reach best score
        ckpt_cb = self.trainer.checkpoint_callback
        monitor = ckpt_cb.monitor
        mode = ckpt_cb.mode
        arr_scores = self.get_history()[monitor]
        best_score_idx = np.argmax(arr_scores) if mode=="max" else np.argmin(arr_scores)
        if best_score_idx==len(arr_scores)-1:
            self.print("<<<<<< reach best {0} : {1} >>>>>>".format(
                monitor,arr_scores[best_score_idx]),file = sys.stderr)

    def test_epoch_end(self, outputs):
        dic = self.shared_epoch_end(outputs,stage="test")
        dic.pop("epoch",None)
        self.print(dic)
        self.log_dict(dic, logger=True,sync_dist=True)

        # ✅ 在测试结束后计算 cosine similarity
        if hasattr(self, "all_image_feats") and hasattr(self, "all_text_feats"):
            image_all = torch.cat(self.all_image_feats, dim=0)  # (N, 512)
            text_all = torch.cat(self.all_text_feats, dim=0)    # (N, 512)

            # normalize
            image_all = F.normalize(image_all, dim=1)
            text_all = F.normalize(text_all, dim=1)

            sim = F.cosine_similarity(image_all, text_all, dim=1)  # (N,)
            sim_mean = sim.mean().item()

            self.print(f"[TEST] Cosine Similarity Mean: {sim_mean:.4f}")
            self.log("test_cosine_similarity_mean", sim_mean, prog_bar=True, sync_dist=True)

            del self.all_image_feats, self.all_text_feats
    # =================================


    def _compute_complexity(self, batch):

        # 解包真实输入数据
        (x, y) = batch
        image, text_dict,gt = x  # 假设x结构为[image, text, dataset_id]

        # 转换文本输入格式
        text_input = {
            'input_ids': text_dict['input_ids'],
            'attention_mask': text_dict['attention_mask']
        }

        # 构造模型输入格式
        model_input = ([image, text_input, gt],1)

        # 计算FLOPs和Params
        with torch.no_grad():
            flops, params = profile(
                self.model,
                inputs=model_input,
                verbose=False
            )

        # 格式化输出
        flops, params = clever_format([flops, params], "%.3f")

        # 记录到日志
        self.logger.experiment.add_text(
            "Model Complexity",
            f"FLOPs: {flops}<br>Params: {params}",
            global_step=self.global_step
        )

        # 打印到控制台
        print(f"\nModel Complexity Analysis:")
        print(f"FLOPs: {flops}")
        print(f"Params: {params}")

        self._computed_complexity = True
        return 0

    def get_history(self):
        return pd.DataFrame(self.history.values())

    def print_bar(self):
        nowtime = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        self.print("\n"+"="*80 + "%s"%nowtime)

    @device.setter
    def device(self, value):
        self._device = value
