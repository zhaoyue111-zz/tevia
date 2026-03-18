import os
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="lightning_fabric")

import random
import numpy as np
import torch

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader
from utils.dataset import QaTa
from engine.wrapper import TeViaWrapper
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
import torch.multiprocessing
from utils.util import get_parser
torch.multiprocessing.set_sharing_strategy('file_system')
from sklearn.model_selection import GroupKFold
from torch.utils.data import Subset

# -----------------------------------------------------------------------------
# train.py
# -----------------------------------------------------------------------------
if __name__ == '__main__':
    set_seed(42)

    if not hasattr(np, "Inf"):
        np.Inf = np.inf

    args = get_parser()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("device:", device)

    ds = QaTa(csv_path=args.train_csv_path,
              root_path=args.train_root_path,
              mode="train",
              image_size=args.image_size)

    image_names = ds.image_list
    groups = []
    for name in image_names:
        base = os.path.splitext(name)[0]
        case_id = base.split("_slice_")[0]
        groups.append(case_id)

    groups = np.array(groups)
    indices = np.arange(len(ds))
    gkf = GroupKFold(n_splits=5)

    for fold, (train_idx, valid_idx) in enumerate(gkf.split(indices, groups=groups)):
        print(f"Fold {fold + 1}")

        ds_train = Subset(ds, train_idx)
        ds_valid = Subset(ds, valid_idx)

        dl_train = DataLoader(ds_train, batch_size=args.train_batch_size, shuffle=True, num_workers=4)
        dl_valid = DataLoader(ds_valid, batch_size=args.valid_batch_size, shuffle=False, num_workers=4)

        model = TeViaWrapper(args)
        model = model.to(device)

        model_ckpt = ModelCheckpoint(
            dirpath=args.model_save_path,
            filename=f"{args.model_save_filename}_fold{fold + 1}",
            monitor='val_loss',
            save_top_k=1,
            mode='min',
            verbose=True,
        )

        logger = TensorBoardLogger("logs", name=f"TeVia_fold{fold + 1}")
        trainer = pl.Trainer(logger=logger,
                             min_epochs=args.min_epochs, max_epochs=args.max_epochs,
                             accelerator="gpu", # "gpu"
                             devices=1,
                             callbacks=[model_ckpt],
                             enable_progress_bar=False,
                             )

        print(f"start training fold {fold + 1}")
        trainer.fit(model, dl_train, dl_valid)
        print(f"done training fold {fold + 1}")