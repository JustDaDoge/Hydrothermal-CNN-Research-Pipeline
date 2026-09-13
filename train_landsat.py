from pathlib import Path

import torch
from torch.optim import AdamW

from nn.layers import value_classifier, deeper_value_classifier
from nn.losses import get_loss
from nn.trainer import Trainer
from dataset import build_landsat_dataloaders
from torchmetrics.classification import BinaryAUROC
from utils.setseed import set_seed

DATA_DIR = Path("/content/drive/MyDrive/mining_project/data")
SPLIT_DIR = DATA_DIR / "dataset_splits"

if __name__ == "__main__":
    set_seed(42)

    model = deeper_value_classifier()

    optimizer = AdamW(
        model.parameters(),
        lr=3e-4,
        weight_decay=1e-4
    )

    criterion = get_loss("bce")

    print("Retrieving dataloaders...")
    landsat_train_loader, _, landsat_val_loader = build_landsat_dataloaders(
        DATA_DIR / "landsat_value_processed_sc",
        DATA_DIR / "landsat_negative_processed_sc",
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

    landsat_trainer = Trainer(
        model,
        optimizer,
        criterion,
        landsat_train_loader,
        landsat_val_loader,
        device,
        scheduler,
        "Landsat",
        metric,
        grad_scaler
    )

    print("Training...")
    landsat_trainer.fit(50, 5)
