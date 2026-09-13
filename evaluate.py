import os
import sys

import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
from tqdm.auto import tqdm
from nn.layers import value_classifier, deeper_value_classifier
from nn.losses import get_loss
from dataset import build_landsat_dataloaders
from torchmetrics.classification import BinaryAUROC
import torchvision.transforms.functional as F
from utils.normalization import global_z_score, normalize


SPLITS_DIR = "/content/drive/MyDrive/mining_project/data/dataset_splits"
DATA_DIR = "/content/drive/MyDrive/mining_project/data"


# ---------------------------------------------------------
# Test-Time Augmentation
# ---------------------------------------------------------
def tta_average(model, x):
    """
    Average predictions from the original image and
    horizontal/vertical flips.
    """

    predictions = [
        model(x),
        model(F.hflip(x)),
        model(F.vflip(x)),
    ]

    return torch.stack(predictions).mean(dim=0)


# ---------------------------------------------------------
# Load File Utility
# ---------------------------------------------------------
def load_array_file(base_path):
    """Utility to load either .npy or .npz split files."""
    if os.path.exists(f"{base_path}.npy"):
        return np.load(f"{base_path}.npy")
    elif os.path.exists(f"{base_path}.npz"):
        data = np.load(f"{base_path}.npz")
        return data[data.files[0]]
    else:
        raise FileNotFoundError(f"Could not find {base_path}.npy or {base_path}.npz")


# ---------------------------------------------------------
# Test DataLoader
# ---------------------------------------------------------
def get_test_loader(model_type, batch_size=32, normalization="minmax"):
    model_type = model_type.lower()

    if model_type == "insar":
        # Load raw split arrays
        train_x = np.load(os.path.join(SPLITS_DIR, "inSAR_train_x.npy")).astype(np.float32)
        test_x = np.load(os.path.join(SPLITS_DIR, "inSAR_test_x.npy")).astype(np.float32)
        test_y = np.load(os.path.join(SPLITS_DIR, "inSAR_test_y.npy")).astype(np.float32)

        if normalization == "global_zscore":
            train_mean_ch1 = np.nanmean(train_x[:, 0, :, :])
            train_std_ch1 = np.nanstd(train_x[:, 0, :, :])
            train_median_ch1 = np.nanmedian(train_x[:, 0, :, :])

            train_mean_ch3 = np.nanmean(train_x[:, 2, :, :])
            train_std_ch3 = np.nanstd(train_x[:, 2, :, :])
            train_median_ch3 = np.nanmedian(train_x[:, 2, :, :])

            test_x[:, 0, :, :] = global_z_score(test_x[:, 0, :, :], train_mean_ch1, train_std_ch1, train_median_ch1)
            test_x[:, 2, :, :] = global_z_score(test_x[:, 2, :, :], train_mean_ch3, train_std_ch3, train_median_ch3)
            test_x[:, 1, :, :] = np.nan_to_num(test_x[:, 1, :, :], nan=0)

        elif normalization == "minmax":
            train_min_ch1 = np.nanmin(train_x[:, 0, :, :])
            train_max_ch1 = np.nanmax(train_x[:, 0, :, :])

            train_min_ch2 = np.nanmin(train_x[:, 1, :, :])
            train_max_ch2 = np.nanmax(train_x[:, 1, :, :])

            train_min_ch3 = np.nanmin(train_x[:, 2, :, :])
            train_max_ch3 = np.nanmax(train_x[:, 2, :, :])

            train_median_ch1 = np.nanmedian(train_x[:, 0, :, :])
            train_median_ch2 = np.nanmedian(train_x[:, 1, :, :])
            train_median_ch3 = np.nanmedian(train_x[:, 2, :, :])

            if np.isnan(train_median_ch1):
                train_median_ch1 = 0.0
            if np.isnan(train_median_ch2):
                train_median_ch2 = 0.0
            if np.isnan(train_median_ch3):
                train_median_ch3 = 0.0

            test_x[:, 0, :, :] = normalize(test_x[:, 0, :, :], train_min_ch1, train_max_ch1, train_median_ch1)
            test_x[:, 1, :, :] = normalize(test_x[:, 1, :, :], train_min_ch2, train_max_ch2, train_median_ch2)
            test_x[:, 2, :, :] = normalize(test_x[:, 2, :, :], train_min_ch3, train_max_ch3, train_median_ch3)

        else:
            raise ValueError(f"Unsupported normalization: {normalization}")

        # Convert to PyTorch Dataset
        tensor_x = torch.from_numpy(test_x).float()
        tensor_y = torch.from_numpy(test_y).float()

        dataset = TensorDataset(tensor_x, tensor_y)
        return DataLoader(dataset, batch_size=batch_size, shuffle=False)

    elif model_type == "landsat":
        _, test_loader, _ = build_landsat_dataloaders(
            f"{DATA_DIR}/landsat_value_processed_sc",
            f"{DATA_DIR}/landsat_negative_processed_sc",
            batch_size=batch_size,
            normalization=normalization,
        )
        return test_loader
    else:
        raise ValueError(f"Invalid model type: {model_type}")


# ---------------------------------------------------------
# Evaluation
# ---------------------------------------------------------
def evaluate(
    model,
    test_loader,
    device,
    use_tta=False,
):
    """
    Evaluate a binary classifier.

    Returns:
        loss
        accuracy
        AUC
        precision
        recall
        F1
        confusion matrix counts
    """

    model.eval()

    criterion = get_loss("bce")

    auc_metric = BinaryAUROC().to(device)

    total_loss = 0.0
    total = 0
    correct = 0

    true_pos = 0
    true_neg = 0
    false_pos = 0
    false_neg = 0

    all_predictions = []
    all_labels = []

    pbar = tqdm(
        test_loader,
        desc="Evaluation",
        leave=False,
    )

    with torch.no_grad():

        for x, y in pbar:

            # Move data to same device as model
            x = x.to(device)

            y = (
                y.float()
                .squeeze()
                .unsqueeze(1)
                .to(device)
            )

            # Model prediction
            if use_tta:
                raw_output = tta_average(model, x)
            else:
                raw_output = model(x)

            # Loss
            loss = criterion(
                raw_output,
                y,
            )

            # Probabilities
            probabilities = torch.sigmoid(
                raw_output
            )

            # Binary predictions
            binary_predictions = (
                probabilities >= 0.5
            ).float()

            # Store predictions for AUC
            all_predictions.append(
                probabilities.detach()
            )

            all_labels.append(
                y.detach()
            )

            # Running statistics
            batch_size = y.size(0)

            total_loss += (
                loss.item() * batch_size
            )

            correct += (
                binary_predictions == y
            ).sum().item()

            total += batch_size

            # -------------------------------------------------
            # Confusion matrix
            # -------------------------------------------------
            true_pos += (
                (binary_predictions == 1)
                & (y == 1)
            ).sum().item()

            true_neg += (
                (binary_predictions == 0)
                & (y == 0)
            ).sum().item()

            false_pos += (
                (binary_predictions == 1)
                & (y == 0)
            ).sum().item()

            false_neg += (
                (binary_predictions == 0)
                & (y == 1)
            ).sum().item()

            pbar.set_postfix(
                loss=f"{loss.item():.3f}",
                acc=f"{correct / total:.3f}",
            )

    # Aggregate predictions
    all_predictions = torch.cat(
        all_predictions
    )

    all_labels = torch.cat(
        all_labels
    )

    # Final metrics
    average_loss = total_loss / total

    accuracy = correct / total

    auc = auc_metric(
        all_predictions,
        all_labels,
    ).item()

    epsilon = 1e-8

    precision = (
        true_pos
        / (true_pos + false_pos + epsilon)
    )

    recall = (
        true_pos
        / (true_pos + false_neg + epsilon)
    )

    f1 = (
        2 * precision * recall
        / (precision + recall + epsilon)
    )

    return {
        "loss": average_loss,
        "accuracy": accuracy,
        "auc": auc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positive": true_pos,
        "true_negative": true_neg,
        "false_positive": false_pos,
        "false_negative": false_neg,
    }

def print_results(results, name):

    print(f"\n{name} Results")
    print("-" * 40)

    print(f"Loss:       {results['loss']:.4f}")
    print(f"Accuracy:   {results['accuracy']:.4f}")
    print(f"AUC:        {results['auc']:.4f}")
    print(f"Precision:  {results['precision']:.4f}")
    print(f"Recall:     {results['recall']:.4f}")
    print(f"F1:         {results['f1']:.4f}")

    print("\nConfusion Matrix")
    print("-" * 40)

    print(
        f"True positives:  {results['true_positive']}"
    )
    print(
        f"True negatives:  {results['true_negative']}"
    )
    print(
        f"False positives: {results['false_positive']}"
    )
    print(
        f"False negatives: {results['false_negative']}"
    )

# ---------------------------------------------------------
# Main
# ---------------------------------------------------------
if __name__ == "__main__":

    model_type = input(
        "Which model? (inSAR/Landsat): "
    ).strip().lower()

    if model_type not in {"insar", "landsat"}:
        sys.exit(
            "Invalid model type. "
            "Please enter 'inSAR' or 'Landsat'."
        )

    # Device
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Using device: {device}")

    # Create model
    model = value_classifier()

    # Load checkpoint
    if model_type == "insar":

        checkpoint_path = (
            "model/inSAR/best.pt"
        )

    else:
        model = deeper_value_classifier()
        checkpoint_path = (
            "model/Landsat/best.pt"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint["model_state"]
    )

    model = model.to(device)

    print(
        f"Loaded checkpoint: "
        f"{checkpoint_path}"
    )

    # Test loader
    test_loader = get_test_loader(
        model_type,
        batch_size=32,
        normalization="minmax"
    )

    # Standard evaluation
    print("\n===== Standard Evaluation =====")

    results = evaluate(
        model,
        test_loader,
        device,
        use_tta=False,
    )

    print_results(
        results,
        "Standard",
    )

    # Optional TTA evaluation
    print("\n===== TTA Evaluation =====")

    tta_results = evaluate(
        model,
        test_loader,
        device,
        use_tta=True,
    )

    print_results(
        tta_results,
        "TTA",
    )
