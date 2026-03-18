import argparse
from engine.wrapper import TeViaWrapper
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import pytorch_lightning as pl
from utils.dataset import QaTa
import utils.config as config
import os
from pytorch_lightning.loggers import TensorBoardLogger

from utils.util import get_parser


def evaluate_one_model(model_path, args, dl_test):
    model = TeViaWrapper(args)
    ckpt = torch.load(model_path, map_location='cpu', weights_only=False)["state_dict"]
    model.load_state_dict(ckpt, strict=True)
    model.eval()
    trainer = pl.Trainer(accelerator='gpu', devices=1, strategy="auto")
    results = trainer.test(model, dl_test, verbose=False)[0]
    return results

if __name__ == '__main__':
    args = get_parser()
    if not hasattr(np, "Inf"):
        np.Inf = np.inf

    # load model
    model = TeViaWrapper(args)

    # dataloader
    ds_test = QaTa(csv_path="/kaggle/input/mosmed/prompt/test.csv",
                   root_path="/kaggle/input/mosmed/Test",
                   image_size=args.image_size)
    dl_test = DataLoader(ds_test, batch_size=args.valid_batch_size, shuffle=False, num_workers=4)

    model_dir = "/kaggle/working/save_model"
    model_files = [os.path.join(model_dir, f) for f in os.listdir(model_dir) if f.endswith(".ckpt")]
    print(f"发现 {len(model_files)} 个模型，将依次测试")
    # 存储所有折的指标
    all_results = []
    for model_path in sorted(model_files):
        print(f"测试模型: {model_path}")
        metrics = evaluate_one_model(model_path, args, dl_test)
        all_results.append(metrics) # 计算 mean±std
        print("\n========== 最终 mean ± std 结果 ==========") # 获取所有指标名称
        metric_names = all_results[0].keys()
        for metric in metric_names:
            values = np.array([res[metric] for res in all_results])
            mean = values.mean()
            std = values.std()
            print(f"{metric}: {mean:.4f} ± {std:.4f}")