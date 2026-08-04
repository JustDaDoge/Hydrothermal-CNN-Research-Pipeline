from dataset import build_inSAR_dataloaders, build_landsat_dataloaders
import torch
import torch.nn as nn
import numpy as np
from tqdm.auto import tqdm
from nn.losses import get_loss
from nn.layers import value_classifier
from torchmetrics.classification import BinaryAUROC
import torchvision.transforms.functional as F
import sys

def TTA_avg(model, x):
    flipped_horizontal = F.hflip(x)
    flipped_vertical = F.vflip(x)
    rotated = torch.rot90(x, 1, (2,3))

    pred = (
        model(x) +
        model(flipped_horizontal) +
        model(flipped_vertical) +
        model(rotated)
    ) / 4.0

    return pred
def get_test_loader(positive_folder, negative_folder, model_type, batch_size=32):
    model_type = model_type.lower()

    if model_type == "insar":
        _, test, _ = build_inSAR_dataloaders(positive_folder, negative_folder, batch_size)

        return test

    elif model_type == "landsat":
        _, test, _ = build_landsat_dataloaders(positive_folder, negative_folder, batch_size)

        return test
    else:
        print("Invalid model type - Please try again")
        return None

def evalulate(model, test_loader):
    model.eval()

    total = 0
    correct = 0
    total_loss = 0.0

    criterion = get_loss("bce")

    pbar = tqdm(
        test_loader,
        desc="Evalulation",
        leave=False
    )

    all_labels = []
    all_probs = []

    auc_metric = BinaryAUROC()

    true_pos = 0
    true_neg = 0
    false_pos = 0
    false_neg = 0

    with torch.no_grad():
        for x, y in pbar:
            y = y.float().unsqueeze(1)

            raw_output = TTA_avg(model, x)

            loss = criterion(raw_output, y)

            predictions = nn.sigmoid(raw_output)

            all_probs.append(predictions.detach())
            all_labels.append(y.detach())

            predictions = (predictions > 0.5).float()

            true_pos += ((predictions == 1) & (y == 1)).sum().item()
            true_neg += ((predictions == 0) & (y == 0)).sum().item()
            false_pos += ((predictions == 1) & (y == 0)).sum().item()
            false_neg += ((predictions == 0) & (y == 1)).sum().item()

            correct += (predictions==y).item().count()
            total_loss += loss.item() * y.size(0)
            total += y.size(0)

            pbar.set_postfix(acc=f"{correct/total:.3f}", loss=f"{loss.item():.3f}")

    avg_loss = total_loss/total
    final_acc = correct/total
    auc = auc_metric(
        torch.cat(all_probs),
        torch.cat(all_labels)
    )

    epsilon = 1e-7
    precision = true_pos / (true_pos + false_pos + epsilon)
    recall = true_pos / (true_pos + false_neg + epsilon)
    f1_score = 2 * ((precision * recall) / (precision + recall + epsilon))

    return avg_loss, final_acc, auc, precision, recall, f1_score

if __name__ == "__main__":
    model = value_classifier()

    model_type = input("Which model?: ")

    if model_type.lower() == "insar":
        checkpoint = torch.load('model/inSAR/best.pt', weights_only=True)

    elif model_type.lower() == "landsat":
        checkpoint = torch.load('model/Landsat/best.pt', weights_only=True)
    else:
        sys.exit("Invalid model type")

    weights = checkpoint["model_state"]
    model.load_state_dict(weights)

    positive_path = ("processed_inSAR_data.npy" if model_type.lower() == "insar" else "landsat_value_processed")
    negative_path = ("processed_inSAR_negatives.npy" if model_type.lower() == "insar" else "landsat_negative_processed")

    print(evalulate(model, get_test_loader(positive_path, negative_path, model_type)))
