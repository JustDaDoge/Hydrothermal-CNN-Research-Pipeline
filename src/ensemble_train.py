from pathlib import Path
import torch
import torch.nn as nn
from torch.optim import AdamW
from torchmetrics.classification import BinaryAUROC
from nn.layers import value_classifier, deeper_value_classifier
from utils.setseed import set_seed
from ensemble import InSAREnsemble
from ensemble_dataset import build_ensemble_dataloaders
from ensemble_trainer import EnsembleTrainer

DATA_DIR = Path("/content/drive/MyDrive/mining_project/data")
CHECKPOINT_DIR = Path("/content/drive/MyDrive/mining_project/checkpoints")
SPLIT_DIR = DATA_DIR / "dataset_splits"
PAIRING_CSV = DATA_DIR / "ensemble_pairing.csv"

INSAR_VALUE_METADATA = DATA_DIR / "lithology_matched_value_metadata.csv"
INSAR_NEGATIVE_METADATA = DATA_DIR / "lithology_matched_negative_metadata.csv"

LANDSAT_VALUE_METADATA = DATA_DIR / "value_success_nw.csv"
LANDSAT_NEGATIVE_METADATA = DATA_DIR / "negative_success_nwf.csv"

LANDSAT_VALUE_CROP_DIR = DATA_DIR / "value_landsat_nw"
LANDSAT_NEGATIVE_CROP_DIR = DATA_DIR / "negative_landsat_nwf"

INSAR_CHECKPOINT = CHECKPOINT_DIR / "inSAR" / "bestinSAR_v2.pt"
LANDSAT_CHECKPOINT = CHECKPOINT_DIR / "Landsat" / "best_Landsat.pt"

ENSEMBLE_CHECKPOINT = CHECKPOINT_DIR / "ensemble_best.pt"
ENSEMBLE_HISTORY = CHECKPOINT_DIR / "ensemble_history.pt"

BATCH_SIZE = 32
EPOCHS = 30


def load_checkpoint(model, path, device):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    c = torch.load(path, map_location=device, weights_only=False)
    state = c.get("model_state", c.get("state_dict", c)) if isinstance(c, dict) else c
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    insar = load_checkpoint(value_classifier(), INSAR_CHECKPOINT, device)
    landsat = load_checkpoint(deeper_value_classifier(), LANDSAT_CHECKPOINT, device)

    train_loader, val_loader, test_loader = build_ensemble_dataloaders(
        SPLIT_DIR,
        PAIRING_CSV,
        INSAR_VALUE_METADATA,
        INSAR_NEGATIVE_METADATA,
        LANDSAT_VALUE_METADATA,
        LANDSAT_NEGATIVE_METADATA,
        LANDSAT_VALUE_CROP_DIR,
        LANDSAT_NEGATIVE_CROP_DIR,
        BATCH_SIZE,
        normalization="minmax",
    )

    # Initialize model with unfrozen branches for fine-tuning
    model = InSAREnsemble(insar, landsat, initial_insar_weight=0.5, learn_weight=True, freeze_branches=False)

    # Differential learning rates: lower for pretrained backbones, higher for blending weight
    param_groups = [
        {"params": [model.weight_logit], "lr": 1e-3, "weight_decay": 0.0},
        {"params": model.insar_model.parameters(), "lr": 1e-5, "weight_decay": 1e-4},
        {"params": model.landsat_model.parameters(), "lr": 1e-5, "weight_decay": 1e-4},
    ]

    opt = AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-6)

    # Initialize EnsembleTrainer
    trainer = EnsembleTrainer(
        model,
        opt,
        nn.BCELoss(),
        train_loader,
        val_loader,
        device,
        scheduler,
        threshold=0.5,
    )

    best_auc = trainer.fit(EPOCHS)
    print("Best validation AUC:", best_auc)

    # Evaluate test set
    test_metrics, _, _ = trainer.test(test_loader)
    print("\n--- Final Ensemble Test Results ---")
    print(f"AUC:       {test_metrics['auc']:.4f}")
    print(f"Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"Precision: {test_metrics['precision']:.4f}")
    print(f"Recall:    {test_metrics['recall']:.4f}")
    print(f"F1 Score:  {test_metrics['f1']:.4f}")

    # Record complete test metrics in training history dictionary
    history = trainer.get_history()
    history["test_metrics"] = test_metrics

    trainer.save(ENSEMBLE_CHECKPOINT, ENSEMBLE_HISTORY)


if __name__ == "__main__":
    main()
