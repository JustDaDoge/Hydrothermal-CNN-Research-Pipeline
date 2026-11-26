import json

import numpy as np
import pandas as pd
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


# -----------------------------------------------------------------------------
# Saved split handling
# -----------------------------------------------------------------------------
# The split is created ONCE and then reused. Raw (pre-normalization) samples
# and labels are saved as .npy files. A CSV records the source of every sample,
# its original index/file, label, and split. This prevents a new random split
# from being generated every time training is started.
# -----------------------------------------------------------------------------

def _save_split(split_dir, dataset_name, split_name, x, y):
    split_dir = Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)

    np.save(split_dir / f"{dataset_name}_{split_name}_x.npy", np.asarray(x))
    np.save(split_dir / f"{dataset_name}_{split_name}_y.npy", np.asarray(y))


def _load_split(split_dir, dataset_name, split_name):
    split_dir = Path(split_dir)

    x_path = split_dir / f"{dataset_name}_{split_name}_x.npy"
    y_path = split_dir / f"{dataset_name}_{split_name}_y.npy"

    if not x_path.exists() or not y_path.exists():
        return None

    x = np.load(x_path)
    y = np.load(y_path)

    if len(x) != len(y):
        raise ValueError(
            f"Saved {dataset_name} {split_name} split is invalid: "
            f"{len(x)} samples but {len(y)} labels."
        )

    return x, y


def _any_split_exists(split_dir, dataset_name):
    split_dir = Path(split_dir)
    return any(
        (split_dir / f"{dataset_name}_{split}_x.npy").exists()
        or (split_dir / f"{dataset_name}_{split}_y.npy").exists()
        for split in ("train", "val", "test")
    )


def _all_splits_exist(split_dir, dataset_name):
    split_dir = Path(split_dir)
    return all(
        (split_dir / f"{dataset_name}_{split}_x.npy").exists()
        and (split_dir / f"{dataset_name}_{split}_y.npy").exists()
        for split in ("train", "val", "test")
    )


def _save_metadata(split_dir, dataset_name, rows):
    split_dir = Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = split_dir / f"{dataset_name}_metadata.csv"
    pd.DataFrame(rows).to_csv(metadata_path, index=False)


def _load_metadata(split_dir, dataset_name):
    metadata_path = Path(split_dir) / f"{dataset_name}_metadata.csv"

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Saved split .npy files exist for {dataset_name}, but the metadata "
            f"file is missing: {metadata_path}"
        )

    metadata = pd.read_csv(metadata_path)

    required_columns = {
        "dataset",
        "sample_id",
        "split",
        "label",
        "source_file",
        "source_index"
    }

    missing = required_columns - set(metadata.columns)
    if missing:
        raise ValueError(
            f"Metadata file {metadata_path} is missing columns: {sorted(missing)}"
        )

    return metadata


def _validate_saved_split(split_dir, dataset_name):
    metadata = _load_metadata(split_dir, dataset_name)

    for split in ("train", "val", "test"):
        loaded = _load_split(split_dir, dataset_name, split)
        if loaded is None:
            raise FileNotFoundError(
                f"Saved {dataset_name} split is incomplete: missing {split} .npy files."
            )

        x, y = loaded
        metadata_split = metadata[metadata["split"] == split]

        if len(metadata_split) != len(y):
            raise ValueError(
                f"Metadata/sample count mismatch for {dataset_name} {split}: "
                f"metadata has {len(metadata_split)}, .npy has {len(y)}."
            )

        metadata_labels = metadata_split["label"].to_numpy(dtype=np.float32)
        if not np.array_equal(metadata_labels, y.astype(np.float32)):
            raise ValueError(
                f"Metadata labels do not match saved labels for {dataset_name} {split}."
            )

    # Verify that every sample belongs to exactly one split.
    expected = len(metadata)
    actual = sum(
        len(_load_split(split_dir, dataset_name, split)[1])
        for split in ("train", "val", "test")
    )
    if expected != actual:
        raise ValueError(
            f"Metadata/sample count mismatch for {dataset_name}: "
            f"metadata has {expected}, saved splits have {actual}."
        )

    return metadata


def _normalization_stats_path(split_dir, dataset_name, normalization):
    return Path(split_dir) / f"{dataset_name}_{normalization}_stats.json"


def _save_normalization_stats(split_dir, dataset_name, normalization, stats):
    """
    Persist the train-split-derived normalization statistics so they can be
    reapplied later (e.g. by the ensemble pipeline) WITHOUT recomputing them
    from data that may not always be conveniently at hand, and without ever
    risking drift from what a given checkpoint was actually trained with.

    stats is a plain JSON-serializable dict, e.g.:
        {"channel_0": {"min": ..., "max": ..., "median": ...}, ...}
    """
    split_dir = Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)

    path = _normalization_stats_path(split_dir, dataset_name, normalization)

    with open(path, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"Saved {normalization} normalization stats for {dataset_name} to: {path}")


def load_normalization_stats(split_dir, dataset_name, normalization="minmax"):
    """
    Load previously saved train-split-derived normalization statistics for
    dataset_name ("inSAR" or "landsat"). Raises FileNotFoundError with a
    clear message if build_inSAR_dataset/build_landsat_dataset has never
    been run (with this normalization type) against this split_dir.
    """
    path = _normalization_stats_path(split_dir, dataset_name, normalization)

    if not path.exists():
        raise FileNotFoundError(
            f"No saved {normalization} normalization stats found for "
            f"{dataset_name} at {path}. Run build_inSAR_dataset / "
            f"build_landsat_dataset (or build_*_dataloaders) once against "
            f"the existing saved split at {split_dir} to generate it - this "
            f"does NOT create a new split or require retraining, since the "
            f"split is already persisted and stats are a deterministic "
            f"function of the saved training split."
        )

    with open(path, "r") as f:
        return json.load(f)


def _print_split_counts(dataset_name, train_y, val_y, test_y):
    print(f"Train: {len(train_y)}")
    print(f"Validation: {len(val_y)}")
    print(f"Test: {len(test_y)}")

    print(f"Train positives: {int(np.sum(train_y))}")
    print(f"Train negatives: {len(train_y) - int(np.sum(train_y))}")

    print(f"Validation positives: {int(np.sum(val_y))}")
    print(f"Validation negatives: {len(val_y) - int(np.sum(val_y))}")

    print(f"Test positives: {int(np.sum(test_y))}")
    print(f"Test negatives: {len(test_y) - int(np.sum(test_y))}")


# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------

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

    # Handles inputs shaped (C, H, W) or (H, W)
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)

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


def _create_landsat_split(positive_folder, negative_folder, split_dir):
    positive_folder = Path(positive_folder)
    negative_folder = Path(negative_folder)

    positive_files = sorted(positive_folder.glob("*.npy"))
    negative_files = sorted(negative_folder.glob("*.npy"))

    print("\nCreating new saved Landsat split")
    print(f"Positive: {len(positive_files)}")
    print(f"Negative: {len(negative_files)}")

    embeddings = []
    labels = []
    source_files = []
    source_indices = []

    for file_index, file in enumerate(positive_files):
        arr = np.load(file).astype(np.float32)
        arr = resize_landsat(arr, size=(128, 128))  # Resize directly on retrieval
        embeddings.append(arr)
        labels.append(1)
        source_files.append(str(file))
        source_indices.append(file_index)

    for file_index, file in enumerate(negative_files):
        arr = np.load(file).astype(np.float32)
        arr = resize_landsat(arr, size=(128, 128))  # Resize directly on retrieval
        embeddings.append(arr)
        labels.append(0)
        source_files.append(str(file))
        source_indices.append(file_index)

    labels = np.asarray(labels, dtype=np.float32)
    indices = np.arange(len(labels))

    train_idx, test_idx, train_y, test_y = train_test_split(
        indices,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    train_idx, val_idx, train_y, val_y = train_test_split(
        train_idx,
        train_y,
        test_size=0.25,
        random_state=42,
        stratify=train_y
    )

    split_indices = {
        "train": train_idx,
        "val": val_idx,
        "test": test_idx
    }

    split_labels = {
        "train": train_y,
        "val": val_y,
        "test": test_y
    }

    metadata_rows = []

    for split_name in ("train", "val", "test"):
        idx = split_indices[split_name]
        x = [embeddings[i] for i in idx]
        y = split_labels[split_name]

        x = np.stack(x)
        _save_split(split_dir, "landsat", split_name, x, y)

        for row_index, original_index in enumerate(idx):
            metadata_rows.append({
                "dataset": "landsat",
                "sample_id": f"landsat_{original_index}",
                "split": split_name,
                "split_index": row_index,
                "label": int(labels[original_index]),
                "source_file": source_files[original_index],
                "source_index": int(source_indices[original_index])
            })

    _save_metadata(split_dir, "landsat", metadata_rows)


def build_landsat_dataset(
    positive_folder,
    negative_folder,
    normalization="minmax",
    split_dir=None
):
    """
    Build the Landsat datasets using a persistent train/val/test split.

    The first run creates and saves the split under split_dir. Every later run
    loads the exact same split from .npy files and never calls train_test_split.
    """

    if split_dir is None:
        split_dir = Path(positive_folder).resolve().parent / "dataset_splits"
    else:
        split_dir = Path(split_dir)

    if _all_splits_exist(split_dir, "landsat"):
        print("\nLoading existing saved Landsat split; no new split is being created.")
    elif _any_split_exists(split_dir, "landsat"):
        raise RuntimeError(
            f"An incomplete Landsat split already exists in {split_dir}. "
            "Refusing to recreate/overwrite it automatically. Delete the incomplete "
            "split manually if you intentionally want to start over."
        )
    else:
        _create_landsat_split(positive_folder, negative_folder, split_dir)
    metadata = _validate_saved_split(split_dir, "landsat")

    train_x, train_y = _load_split(split_dir, "landsat", "train")
    val_x, val_y = _load_split(split_dir, "landsat", "val")
    test_x, test_y = _load_split(split_dir, "landsat", "test")

    _print_split_counts("Landsat", train_y, val_y, test_y)

    # Normalization statistics are calculated ONLY from the saved training
    # split, never from validation/test data.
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
                x[c][np.isfinite(x[c])] for x in train_x
            ])

            train_min.append(values.min())
            train_max.append(values.max())
            train_median.append(np.median(values))

        _save_normalization_stats(
            split_dir,
            "landsat",
            "minmax",
            {
                f"channel_{c}": {
                    "min": float(train_min[c]),
                    "max": float(train_max[c]),
                    "median": float(train_median[c]),
                }
                for c in range(3)
            },
        )

    def process_sample(arr):
        arr = arr.copy()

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
            for c in range(3):
                arr[c] = normalize(
                    arr[c],
                    train_min[c],
                    train_max[c],
                    nan_fill=train_median[c]
                )

        return resize_landsat(arr)

    train_x = np.stack([process_sample(x) for x in train_x])
    val_x = np.stack([process_sample(x) for x in val_x])
    test_x = np.stack([process_sample(x) for x in test_x])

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

    return (
        embedding_dataset(train_x, train_y),
        embedding_dataset(test_x, test_y),
        embedding_dataset(val_x, val_y)
    )


def _create_inSAR_split(positive_file, negative_file, split_dir):
    value_spots = np.load(positive_file).astype(np.float32)
    negative_spots = np.load(negative_file).astype(np.float32)

    print("\nCreating new saved inSAR split")
    print(f"Positive: {len(value_spots)}")
    print(f"Negative: {len(negative_spots)}")

    embeddings = np.concatenate([value_spots, negative_spots], axis=0)

    positive_labels = np.ones(len(value_spots), dtype=np.float32)
    negative_labels = np.zeros(len(negative_spots), dtype=np.float32)
    labels = np.concatenate([positive_labels, negative_labels])

    source_files = (
        [str(Path(positive_file))] * len(value_spots)
        + [str(Path(negative_file))] * len(negative_spots)
    )
    source_indices = (
        list(range(len(value_spots)))
        + list(range(len(negative_spots)))
    )

    indices = np.arange(len(labels))

    train_idx, test_idx, train_y, test_y = train_test_split(
        indices,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    train_idx, val_idx, train_y, val_y = train_test_split(
        train_idx,
        train_y,
        test_size=0.25,
        random_state=42,
        stratify=train_y
    )

    split_indices = {
        "train": train_idx,
        "val": val_idx,
        "test": test_idx
    }

    split_labels = {
        "train": train_y,
        "val": val_y,
        "test": test_y
    }

    metadata_rows = []

    for split_name in ("train", "val", "test"):
        idx = split_indices[split_name]
        x = embeddings[idx]
        y = split_labels[split_name]

        _save_split(split_dir, "inSAR", split_name, x, y)

        for row_index, original_index in enumerate(idx):
            metadata_rows.append({
                "dataset": "inSAR",
                "sample_id": f"inSAR_{original_index}",
                "split": split_name,
                "split_index": row_index,
                "label": int(labels[original_index]),
                "source_file": source_files[original_index],
                "source_index": int(source_indices[original_index])
            })

    _save_metadata(split_dir, "inSAR", metadata_rows)


def build_inSAR_dataset(
    positive_file,
    negative_file,
    normalization="global_zscore",
    split_dir=None
):
    """
    Build the inSAR datasets using a persistent train/val/test split.

    The first run creates and saves the split under split_dir. Every later run
    loads the exact same split from .npy files and never calls train_test_split.
    """

    if split_dir is None:
        split_dir = Path(positive_file).resolve().parent / "dataset_splits"
    else:
        split_dir = Path(split_dir)

    if _all_splits_exist(split_dir, "inSAR"):
        print("\nLoading existing saved inSAR split; no new split is being created.")
    elif _any_split_exists(split_dir, "inSAR"):
        raise RuntimeError(
            f"An incomplete inSAR split already exists in {split_dir}. "
            "Refusing to recreate/overwrite it automatically. Delete the incomplete "
            "split manually if you intentionally want to start over."
        )
    else:
        _create_inSAR_split(positive_file, negative_file, split_dir)

    metadata = _validate_saved_split(split_dir, "inSAR")

    train_x, train_y = _load_split(split_dir, "inSAR", "train")
    val_x, val_y = _load_split(split_dir, "inSAR", "val")
    test_x, test_y = _load_split(split_dir, "inSAR", "test")

    _print_split_counts("inSAR", train_y, val_y, test_y)

    # Normalization statistics are calculated ONLY from the saved training
    # split, never from validation/test data.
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

        _save_normalization_stats(
            split_dir,
            "inSAR",
            "minmax",
            {
                "channel_0": {
                    "min": float(train_min_ch1),
                    "max": float(train_max_ch1),
                    "median": float(train_median_ch1),
                },
                "channel_1": {
                    "min": float(train_min_ch2),
                    "max": float(train_max_ch2),
                    "median": float(train_median_ch2),
                },
                "channel_2": {
                    "min": float(train_min_ch3),
                    "max": float(train_max_ch3),
                    "median": float(train_median_ch3),
                },
            },
        )

        train_x[:, 0, :, :] = normalize(train_x[:, 0, :, :], train_min_ch1, train_max_ch1, train_median_ch1)
        train_x[:, 1, :, :] = normalize(train_x[:, 1, :, :], train_min_ch2, train_max_ch2, train_median_ch2)
        train_x[:, 2, :, :] = normalize(train_x[:, 2, :, :], train_min_ch3, train_max_ch3, train_median_ch3)

        val_x[:, 0, :, :] = normalize(val_x[:, 0, :, :], train_min_ch1, train_max_ch1, train_median_ch1)
        val_x[:, 1, :, :] = normalize(val_x[:, 1, :, :], train_min_ch2, train_max_ch2, train_median_ch2)
        val_x[:, 2, :, :] = normalize(val_x[:, 2, :, :], train_min_ch3, train_max_ch3, train_median_ch3)

        test_x[:, 0, :, :] = normalize(test_x[:, 0, :, :], train_min_ch1, train_max_ch1, train_median_ch1)
        test_x[:, 1, :, :] = normalize(test_x[:, 1, :, :], train_min_ch2, train_max_ch2, train_median_ch2)
        test_x[:, 2, :, :] = normalize(test_x[:, 2, :, :], train_min_ch3, train_max_ch3, train_median_ch3)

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

    return (
        embedding_dataset(train_x, train_y),
        embedding_dataset(test_x, test_y),
        embedding_dataset(val_x, val_y)
    )


def build_landsat_dataloaders(
    positive_folder,
    negative_folder,
    batch_size=32,
    normalization="minmax",
    split_dir=None
):
    g = torch.Generator()
    g.manual_seed(42)

    train, test, val = build_landsat_dataset(
        positive_folder,
        negative_folder,
        normalization=normalization,
        split_dir=split_dir
    )

    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, generator=g),
        DataLoader(test, batch_size=batch_size),
        DataLoader(val, batch_size=batch_size)
    )


def build_inSAR_dataloaders(
    positive_path,
    negative_path,
    batch_size=32,
    normalization="minmax",
    split_dir=None
):
    g = torch.Generator()
    g.manual_seed(42)

    train, test, val = build_inSAR_dataset(
        positive_path,
        negative_path,
        normalization=normalization,
        split_dir=split_dir
    )

    return (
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
    DATA_DIR = "/content/drive/MyDrive/mining_project/data"
    """
    landsat_train_loader, landsat_test_loader, landsat_val_loader = build_landsat_dataloaders(
        f"{DATA_DIR}/value_landsat_clean",
        f"{DATA_DIR}/negative_landsat_clean",
        normalization="minmax"
    )
    """

    inSAR_train_loader, inSAR_test_loader, inSAR_val_loader = build_inSAR_dataloaders(
        f"{DATA_DIR}/processed_inSAR_value_deduped_balanced.npy",
        f"{DATA_DIR}/processed_inSAR_negative_deduped.npy"
    )

    print(f"train batches - inSAR: {len(inSAR_train_loader)}")
    print(f"test batches - inSAR: {len(inSAR_test_loader)}")
    print(f"val batches - inSAR: {len(inSAR_val_loader)}")
