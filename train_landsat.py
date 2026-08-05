import torch
from torch.optim import AdamW

from nn.layers import value_classifier
from nn.losses import get_loss
from nn.trainer import Trainer
from dataset import build_landsat_dataloaders
from torchmetrics.classification import BinaryAUROC
from utils.setseed import set_seed

if __name__=="__main__":
    set_seed(42)

    model = value_classifier()

    optimizer = AdamW(
        model.classify.parameters(),
        lr=1e-3,
        weight_decay=1e-4
    )

    criterion = get_loss("bce")

    print("Retrieving dataloaders...")
    landsat_train_loader, _, landsat_val_loader = build_landsat_dataloaders("landsat_value_processed", "landsat_negative_processed")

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

    print("Training head...")
    landsat_trainer.fit_head(50, 5)

    print("Training resnet...")
    landsat_trainer.fit_resnet(50, 4)
