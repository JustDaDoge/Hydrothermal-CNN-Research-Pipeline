import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from utils.normalization import (
    normalize,
    global_z_score,
    robust_z_score,
    percentile_clip_standardization
)
from pathlib import Path
import torch.nn.functional as F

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

def resize_landsat(arr, size=(128, 128)):
    """
    Resize a Landsat sample from (C, H, W) to (C, size[0], size[1]).
    """

    tensor = torch.from_numpy(arr.astype(np.float32))

    # (C, H, W) -> (1, C, H, W)
    tensor = tensor.unsqueeze(0)

    tensor = F.interpolate(
        tensor,
        size=size,
        mode="bilinear",
        align_corners=False
    )

    # (1, C, H, W) -> (C, H, W)
    return tensor.squeeze(0).numpy()

def build_landsat_dataset(positive_folder, negative_folder, normalization="minmax"):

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
        sample_data = np.load(file).astype(np.float32)

        embeddings.append(sample_data)

        labels.append(1)
    #get all negative landsat data
    for file in negative_files:
        sample_data = np.load(file).astype(np.float32)

        embeddings.append(sample_data)

        labels.append(0)

    labels = np.array(labels)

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

    if normalization == "global_zscore":

        train_mean = []

        train_std = []

        train_median = []

        for c in range(3):
            values = np.concatenate([
                x[c][np.isfinite(x[c])] for x in train_x
            ])

            train_mean.append(np.mean(values))
            train_std.append(np.std(values))
            train_median.append(np.median(values))

    elif normalization == "robust_zscore":
        q25 = []
        q75 = []
        train_median = []

        for c in range(3):
            values = np.concatenate([
                x[c][np.isfinite(x[c])] for x in train_x
            ])

            q25_1, q75_1 = np.nanpercentile(values, [25, 75])
            q25.append(q25_1)
            q75.append(q75_1)

            train_median.append(np.median(values))

    elif normalization == "percentile":
        p1 = []
        p99 = []
        train_median = []

        for c in range(3):
            values = np.concatenate([
                x[c][np.isfinite(x[c])] for x in train_x
            ])

            p1_1, p99_1 = np.percentile(values, [1, 99])
            p1.append(p1_1)
            p99.append(p99_1)

            train_median.append(np.median(values))

    else:
        train_min = []
        train_max = []
        train_median = []

        for c in range(3):
            values = np.concatenate([
                x[c][np.isfinite(x[c])]
                for x in train_x
            ])

            train_min.append(values.min())
            train_max.append(values.max())
            train_median.append(np.median(values))

    def process_sample(arr):

        if normalization == "global_zscore":
            for c in range(3):
                arr[c] = global_z_score(
                    arr[c],
                    train_mean[c],
                    train_std[c],
                    nan_fill=train_median[c]
                )
        elif normalization == "robust_zscore":
            for c in range(3):
                arr[c] = robust_z_score(
                    arr[c],
                    train_median[c],
                    q25[c],
                    q75[c]
                )
        elif normalization == "percentile":
            for c in range(3):
                arr[c] = percentile_clip_standardization(
                    arr[c],
                    p1[c],
                    p99[c],
                    nan_fill=train_median[c]
                )
        else:
            #assumming minmax otherwise
            for c in range(3):
                arr[c] = normalize(
                    arr[c],
                    train_min[c],
                    train_max[c],
                    nan_fill=train_median[c]
                )

        arr = resize_landsat(arr)

        return arr

    train_x = [process_sample(x) for x in train_x]
    val_x = [process_sample(x) for x in val_x]
    test_x = [process_sample(x) for x in test_x]

    #all values are now stacked
    train_x = np.stack(train_x)
    val_x = np.stack(val_x)
    test_x = np.stack(test_x)

    print(f"Train: {len(train_y)}")
    print(f"Validation: {len(val_y)}")
    print(f"Test: {len(test_y)}")

    print(f"Train positives: {sum(train_y)}")
    print(f"Train negatives: {len(train_y) - sum(train_y)}")

    for name, channel in [
        ("SWIR1", val_x[:, 0]),
        ("SWIR2", val_x[:, 1]),
        ("ratio", val_x[:, 2])
    ]:
        print(
            name,
            "min =", np.min(channel),
            "max =", np.max(channel),
            "mean =", np.mean(channel),
            "std =", np.std(channel)
        )

    check_data("LANDSAT CHECK", train_x)

    return(
        embedding_dataset(train_x, train_y),
        embedding_dataset(test_x, test_y),
        embedding_dataset(val_x, val_y)
    )

def build_inSAR_dataset(positive_file, negative_file, normalization="global_zscore"):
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
    if normalization == "global_zscore":
        train_mean_ch1 = np.nanmean(train_x[:, 0, :, :])
        train_std_ch1 = np.nanstd(train_x[:, 0, :, :])
        train_median_ch1 = np.nanmedian(train_x[:, 0, :, :])

        train_mean_ch3 = np.nanmean(train_x[:, 2, :, :])
        train_std_ch3 = np.nanstd(train_x[:, 2, :, :])
        train_median_ch3 = np.nanmedian(train_x[:, 2, :, :])

        train_x[:, 0, :, :] = global_z_score(train_x[:, 0, :, :], train_mean_ch1, train_std_ch1, train_median_ch1)
        train_x[:, 2, :, :] = global_z_score(train_x[:, 2, :, :], train_mean_ch3, train_std_ch3, train_median_ch3)
        train_x[:, 1, :, :] = np.nan_to_num(train_x[:, 1, :, :], nan=0)

        val_x[:, 0, :, :] = global_z_score(val_x[:, 0, :, :], train_mean_ch1, train_std_ch1, train_median_ch1)
        val_x[:, 2, :, :] = global_z_score(val_x[:, 2, :, :], train_mean_ch3, train_std_ch3, train_median_ch3)
        val_x[:, 1, :, :] = np.nan_to_num(val_x[:, 1, :, :], nan=0)

        test_x[:, 0, :, :] = global_z_score(test_x[:, 0, :, :], train_mean_ch1, train_std_ch1, train_median_ch1)
        test_x[:, 2, :, :] = global_z_score(test_x[:, 2, :, :], train_mean_ch3, train_std_ch3, train_median_ch3)
        test_x[:, 1, :, :] = np.nan_to_num(test_x[:, 1, :, :], nan=0)

    elif normalization == "robust_zscore":
        q25_ch1, q75_ch1 = np.nanpercentile(train_x[:, 0, :, :], [25, 75])
        q25_ch3, q75_ch3 = np.nanpercentile(train_x[:, 2, :, :], [25, 75])

        train_median_ch1 = np.nanmedian(train_x[:, 0, :, :])
        train_median_ch3 = np.nanmedian(train_x[:, 2, :, :])

        train_x[:, 0, :, :] = robust_z_score(train_x[:, 0, :, :], train_median_ch1, q25_ch1, q75_ch1)
        train_x[:, 2, :, :] = robust_z_score(train_x[:, 2, :, :], train_median_ch3, q25_ch3, q75_ch3)
        train_x[:, 1, :, :] = np.nan_to_num(train_x[:, 1, :, :], nan=0)

        val_x[:, 0, :, :] = robust_z_score(val_x[:, 0, :, :], train_median_ch1, q25_ch1, q75_ch1)
        val_x[:, 2, :, :] = robust_z_score(val_x[:, 2, :, :], train_median_ch3, q25_ch3, q75_ch3)
        val_x[:, 1, :, :] = np.nan_to_num(val_x[:, 1, :, :], nan=0)

        test_x[:, 0, :, :] = robust_z_score(test_x[:, 0, :, :], train_median_ch1, q25_ch1, q75_ch1)
        test_x[:, 2, :, :] = robust_z_score(test_x[:, 2, :, :], train_median_ch3, q25_ch3, q75_ch3)
        test_x[:, 1, :, :] = np.nan_to_num(test_x[:, 1, :, :], nan=0)

    elif normalization == "percentile":
        p1_ch1, p99_ch1 = np.nanpercentile(train_x[:, 0, :, :], [1, 99])
        p1_ch3, p99_ch3 = np.nanpercentile(train_x[:, 2, :, :], [1, 99])

        train_x[:, 0, :, :] = percentile_clip_standardization(train_x[:, 0, :, :], p1_ch1, p99_ch1)
        train_x[:, 2, :, :] = percentile_clip_standardization(train_x[:, 2, :, :], p1_ch3, p99_ch3)
        train_x[:, 1, :, :] = np.nan_to_num(train_x[:, 1, :, :], nan=0)

        val_x[:, 0, :, :] = percentile_clip_standardization(val_x[:, 0, :, :], p1_ch1, p99_ch1)
        val_x[:, 2, :, :] = percentile_clip_standardization(val_x[:, 2, :, :], p1_ch3, p99_ch3)
        val_x[:, 1, :, :] = np.nan_to_num(val_x[:, 1, :, :], nan=0)

        test_x[:, 0, :, :] = percentile_clip_standardization(test_x[:, 0, :, :], p1_ch1, p99_ch1)
        test_x[:, 2, :, :] = percentile_clip_standardization(test_x[:, 2, :, :], p1_ch3, p99_ch3)
        test_x[:, 1, :, :] = np.nan_to_num(test_x[:, 1, :, :], nan=0)

    else:
        #assumming standard min/max normalization otherwise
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

        train_x[:, 0, :, :] = normalize(train_x[:, 0, :, :], train_min_ch1, train_max_ch1, train_median_ch1)
        train_x[:, 1, :, :] = normalize(train_x[:, 1, :, :], train_min_ch2, train_max_ch2, train_median_ch2)
        train_x[:, 2, :, :] = normalize(train_x[:, 2, :, :], train_min_ch3, train_max_ch3, train_median_ch3)

        val_x[:, 0, :, :] = normalize(val_x[:, 0, :, :], train_min_ch1, train_max_ch1, train_median_ch1)
        val_x[:, 1, :, :] = normalize(val_x[:, 1, :, :], train_min_ch2, train_max_ch2, train_median_ch2)
        val_x[:, 2, :, :] = normalize(val_x[:, 2, :, :], train_min_ch3, train_max_ch3, train_median_ch3)

        test_x[:, 0, :, :] = normalize(test_x[:, 0, :, :], train_min_ch1, train_max_ch1, train_median_ch1)
        test_x[:, 1, :, :] = normalize(test_x[:, 1, :, :], train_min_ch2, train_max_ch2, train_median_ch2)
        test_x[:, 2, :, :] = normalize(test_x[:, 2, :, :], train_min_ch3, train_max_ch3, train_median_ch3)


    print(f"Train: {len(train_y)}")
    print(f"Validation: {len(val_y)}")
    print(f"Test: {len(test_y)}")

    print(f"Train positives: {sum(train_y)}")
    print(f"Train negatives: {len(train_y) - sum(train_y)}")

    for name, channel in [
        ("phase", val_x[:, 0]),
        ("corr", val_x[:, 1]),
        ("gradient", val_x[:, 2])
    ]:
        print(
            name,
            "min =", np.min(channel),
            "max =", np.max(channel),
            "mean =", np.mean(channel),
            "std =", np.std(channel)
        )

    return(
        embedding_dataset(train_x, train_y),
        embedding_dataset(test_x, test_y),
        embedding_dataset(val_x, val_y)
    )

def build_landsat_dataloaders(positive_folder, negative_folder, batch_size=32, normalization="minmax"):
    g = torch.Generator()
    g.manual_seed(42)

    train, test, val = build_landsat_dataset(positive_folder, negative_folder, normalization=normalization)

    return(
        DataLoader(train, batch_size=batch_size, shuffle=True, generator=g),
        DataLoader(test, batch_size=batch_size),
        DataLoader(val, batch_size=batch_size)
    )

def build_inSAR_dataloaders(positive_path, negative_path, batch_size=32, normalization="minmax"):
    g = torch.Generator()
    g.manual_seed(42)

    train, test, val = build_inSAR_dataset(positive_path, negative_path, normalization=normalization)

    return(
        DataLoader(train, batch_size=batch_size, shuffle=True, generator=g),
        DataLoader(test, batch_size=batch_size),
        DataLoader(val, batch_size=batch_size)
    )

def check_data(name, data):

    print(f"\n{name}")

    print("NaN:", np.isnan(data).sum())
    print("+Inf:", np.isposinf(data).sum())
    print("-Inf:", np.isneginf(data).sum())

    print("All finite:", np.isfinite(data).all())

    print("Min:", np.nanmin(data))
    print("Max:", np.nanmax(data))

if __name__ == "__main__":
    inSAR_path = Path("new_inSAR_data")
    inSAR_train_loader, inSAR_test_loader, inSAR_val_loader = build_inSAR_dataloaders(inSAR_path / "processed_inSAR_value_sc.npy", inSAR_path / "processed_inSAR_negative_sc.npy")

    landsat_train_loader, landsat_test_loader, landsat_val_loader = build_landsat_dataloaders("landsat_value_processed_sc", "landsat_negative_processed_sc", normalization="minmax")

    print(f"train batches - inSAR: {len(inSAR_train_loader)}, Landsat: {len(landsat_train_loader)}")

    print(f"test batches - inSAR: {len(inSAR_test_loader)}, Landsat: {len(landsat_test_loader)}")

    print(f"val batches - inSAR: {len(inSAR_val_loader)}, Landsat: {len(landsat_val_loader)}")
