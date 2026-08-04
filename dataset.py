import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from process_data import normalize

from pathlib import Path

#set-up inSAR dataset class
class embedding_dataset(Dataset):
    def __init__(self, embeddings, labels):
        self.embeddings = embeddings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.embeddings[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.float32)
        )

def build_landsat_dataset(positive_folder, negative_folder):

    positive_folder = Path(positive_folder)

    positive_files = sorted(
        positive_folder.glob("*.npy")
    )

    negative_folder = Path(negative_folder)

    negative_files = sorted(
        negative_folder.glob("*.npy")
    )

    print("\nLandsat dataset")
    print(f"Positive: {len(positive_files)}")
    print(f"Negative: {len(negative_files)}")

    embeddings = []
    labels = []
    #get all target landsat data
    for file in positive_files:
        sample_data = np.load(file)

        for channel in range(3):
            sample_data[channel] = normalize(sample_data[channel])

        embeddings.append(sample_data)

        labels.append(1)
    #get all negative landsat data
    for file in negative_files:
        sample_data = np.load(file)

        for channel in range(3):
            sample_data[channel] = normalize(sample_data[channel])

        embeddings.append(sample_data)

        labels.append(0)

    labels = np.array(labels)

    embeddings = np.stack(embeddings)

    train_x, test_x, train_y, test_y = train_test_split(
        embeddings,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    #25% of 80% of 20% of the original dataset
    train_x, val_x, train_y, val_y = train_test_split(
        train_x,
        train_y,
        test_size=0.25,
        random_state=42,
        stratify=train_y
    )

    print(f"Train: {len(train_y)}")
    print(f"Validation: {len(val_y)}")
    print(f"Test: {len(test_y)}")

    print(f"Train positives: {sum(train_y)}")
    print(f"Train negatives: {len(train_y) - sum(train_y)}")

    return(
        embedding_dataset(train_x, train_y),
        embedding_dataset(test_x, test_y),
        embedding_dataset(val_x, val_y)
    )

def build_inSAR_dataset(positive_file, negative_file):
    value_spots = np.load(positive_file)

    negative_spots = np.load(negative_file)

    print("\ninSAR dataset")
    print(f"Positive: {len(value_spots)}")
    print(f"Negative: {len(negative_spots)}")

    embeddings = np.concatenate([value_spots, negative_spots], axis=0)

    positive_labels = np.ones(len(value_spots))
    negative_labels = np.zeros(len(negative_spots))

    labels = np.concatenate([positive_labels, negative_labels])

    train_x, test_x, train_y, test_y = train_test_split(
        embeddings,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    train_x, val_x, train_y, val_y = train_test_split(
        train_x,
        train_y,
        test_size=0.25,
        random_state=42,
        stratify=train_y
    )

    print(f"Train: {len(train_y)}")
    print(f"Validation: {len(val_y)}")
    print(f"Test: {len(test_y)}")

    print(f"Train positives: {sum(train_y)}")
    print(f"Train negatives: {len(train_y) - sum(train_y)}")

    return(
        embedding_dataset(train_x, train_y),
        embedding_dataset(test_x, test_y),
        embedding_dataset(val_x, val_y)
    )

def build_landsat_dataloaders(positive_folder, negative_folder, batch_size=32):
    g = torch.Generator()
    g.manual_seed(42)

    train, test, val = build_landsat_dataset(positive_folder, negative_folder)

    return(
        DataLoader(train, batch_size=batch_size, shuffle=True, generator=g),
        DataLoader(test, batch_size=batch_size),
        DataLoader(val, batch_size=batch_size)
    )

def build_inSAR_dataloaders(positive_path, negative_path, batch_size=32):
    g = torch.Generator()
    g.manual_seed(42)

    train, test, val = build_inSAR_dataset(positive_path, negative_path)

    return(
        DataLoader(train, batch_size=batch_size, shuffle=True, generator=g),
        DataLoader(test, batch_size=batch_size),
        DataLoader(val, batch_size=batch_size)
    )

if __name__ == "__main__":
    inSAR_train_loader, inSAR_test_loader, inSAR_val_loader = build_inSAR_dataloaders("processed_inSAR_data.npy", "processed_inSAR_negatives.npy")

    landsat_train_loader, landsat_test_loader, landsat_val_loader = build_landsat_dataloaders("landsat_value_processed", "landsat_negative_processed")

    print(f"train batches - inSAR: {len(inSAR_train_loader)}, landsat: {len(landsat_train_loader)}.")

    print(f"test batches - inSAR: {len(inSAR_test_loader)}, landsat: {len(landsat_test_loader)}. ")

    print(f"val batches - inSAR: {len(inSAR_val_loader)}, landsat: {len(landsat_val_loader)}.")
