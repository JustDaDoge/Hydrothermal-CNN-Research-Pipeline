import torch
import torch.nn as nn
from torch.optim import Adam

from nn.layers import value_classifier
from nn.losses import get_loss
from nn.trainer import Trainer
from dataset import build_inSAR_dataloaders, build_landsat_dataloaders

if __name__=="__main__":
    patience = 5

    model = value_classifier()

    optimizer = Adam(
        model,
        lr=0.001
    )

    criteran = get_loss("bce")

    inSAR_train_loader, inSAR_val_loader, inSAR_test_loader = build_inSAR_dataloaders("processed_inSAR_data.npy", "processed_inSAR_negatives.npy")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=patience)

    inSAR_trainer = Trainer(
        model,
        optimizer,
        criteran,
        inSAR_train_loader,
        inSAR_val_loader,
        device,
        scheduler,
        "inSAR"
    )

    inSAR_trainer.fit_head(50, 5)
