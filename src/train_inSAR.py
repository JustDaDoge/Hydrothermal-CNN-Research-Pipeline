from pathlib import Path

import torch
from torch.optim import AdamW

from nn.layers import value_classifier
from nn.losses import get_loss
from nn.trainer import Trainer
from dataset import build_inSAR_dataloaders
from torchmetrics.classification import BinaryAUROC
from utils.setseed import set_seed

DATA_DIR = Path("/content/drive/MyDrive/mining_project/data")
CHECKPOINT_DIR = Path("/content/drive/MyDrive/mining_project/checkpoints")
SPLIT_DIR = DATA_DIR / "dataset_splits"

if __name__ == "__main__":
    set_seed(42)

    model = value_classifier()

    optimizer = AdamW(
        model.parameters(),
        lr=3e-4,
        weight_decay=1e-4
    )

    criterion = get_loss("bce")

    print("Retrieving dataloaders...")
    inSAR_train_loader, _, inSAR_val_loader = build_inSAR_dataloaders(
        DATA_DIR / "processed_inSAR_value_deduped_balanced.npy",
        DATA_DIR / "processed_inSAR_negative_deduped.npy",
        normalization="minmax",
        split_dir=SPLIT_DIR
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        patience=2,
        mode="min",
        factor=0.3
    )

    metric = BinaryAUROC().to(device)

    grad_scaler = torch.amp.GradScaler(
        enabled=device.type == "cuda"
    )

    inSAR_trainer = Trainer(
        model,
        optimizer,
        criterion,
        inSAR_train_loader,
        inSAR_val_loader,
        device,
        scheduler,
        "inSAR",
        metric,
        grad_scaler
    )

    print("Fitting")
    inSAR_trainer.fit(50, 5)

    print("all_done")
