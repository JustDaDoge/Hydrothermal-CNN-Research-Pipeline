from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from dataset import load_normalization_stats
from utils.normalization import normalize


MANIFEST_COLUMNS = {
    "label",
    "center_lon",
    "center_lat",
    "point_id",
    "insar_sample_num",
    "landsat_sample_num",
    "landsat_file",
    "final_valid_fraction",
    "ndvi_mean",
}

LANDSAT_SOURCE_COLUMNS = {
    "sample_num",
    "landsat_file",
    "center_lon",
    "center_lat",
    "final_valid_fraction",
    "cropland_fraction",
    "ndvi_mean",
    "water_fraction",
}


def _load_saved_split(split_dir, dataset_name, split):
    split_dir = Path(split_dir)
    x_path = split_dir / f"{dataset_name}_{split}_x.npy"
    y_path = split_dir / f"{dataset_name}_{split}_y.npy"

    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError(
            f"Missing {dataset_name} {split} files in {split_dir}: "
            f"{x_path.name}, {y_path.name}"
        )

    x = np.load(x_path).astype(np.float32)
    y = np.load(y_path).astype(np.float32)

    if len(x) != len(y):
        raise ValueError(f"{dataset_name} {split}: X/Y length mismatch")

    return x, y


def _load_metadata(split_dir, dataset_name):
    path = Path(split_dir) / f"{dataset_name}_metadata.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {dataset_name} metadata: {path}")

    df = pd.read_csv(path)
    required = {
        "dataset", "sample_id", "split", "split_index",
        "label", "source_file", "source_index"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"{dataset_name} metadata missing columns: {sorted(missing)}"
        )
    return df


def _validate_manifest(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Combined manifest not found: {path}")

    df = pd.read_csv(path)
    missing = MANIFEST_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"combined_manifest.csv missing columns: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError("combined_manifest.csv is empty")
    if df.point_id.duplicated().any():
        raise ValueError("combined_manifest.csv contains duplicate point_id values")
    if not df.label.isin([0, 1]).all():
        raise ValueError("Manifest labels must be 0 or 1")

    return df

def _make_bridged_insar_lookup(insar_metadata, insar_val_meta_path, insar_neg_meta_path):
    """
    Bridge ensemble_pairing insar_sample_num to inSAR_metadata split indices.

    insar_sample_num == lithology metadata's `sample_num`.
    lithology metadata row index == inSAR_metadata's `source_index`.
    """
    val_df = pd.read_csv(insar_val_meta_path)
    val_df["label"] = 1
    val_df["source_index"] = val_df.index

    neg_df = pd.read_csv(insar_neg_meta_path)
    neg_df["label"] = 0
    neg_df["source_index"] = neg_df.index

    lith_df = pd.concat([val_df, neg_df], ignore_index=True)

    # Merge lithology sample_num with inSAR_metadata split info via (label, source_index)
    merged = pd.merge(
        insar_metadata,
        lith_df[["label", "source_index", "sample_num"]],
        on=["label", "source_index"],
        how="inner",
    )

    lookup = {}
    for _, row in merged.iterrows():
        key = (int(row.label), int(row.sample_num))
        lookup[key] = {
            "split": str(row.split),
            "split_index": int(row.split_index),
            "sample_id": str(row.sample_id),
            "source_file": str(row.source_file),
        }
    return lookup

def _load_landsat_source_metadata(value_path, negative_path):
    """
    Load the CANONICAL Landsat crop metadata used for ensemble pairing:
    value_success_nw.csv (label=1) / negative_success_nwf.csv (label=0).

    This is NOT a train/val/test split - it's the raw success metadata
    from the multispectral processing pipeline, a separate dataset from
    whatever produced dataset_splits/landsat_*.npy for the standalone
    Landsat classifier. Per Henry, this Landsat source has no leakage
    relationship to the InSAR model's split, so it carries no "split"
    column at all - every combined sample's split comes purely from its
    InSAR component (see build_ensemble_datasets below).
    """
    value_path = Path(value_path)
    negative_path = Path(negative_path)

    if not value_path.exists():
        raise FileNotFoundError(f"Missing Landsat value metadata: {value_path}")
    if not negative_path.exists():
        raise FileNotFoundError(f"Missing Landsat negative metadata: {negative_path}")

    value_df = pd.read_csv(value_path)
    negative_df = pd.read_csv(negative_path)

    for name, df in [("value", value_df), ("negative", negative_df)]:
        missing = LANDSAT_SOURCE_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(
                f"Landsat {name} metadata missing columns: {sorted(missing)}"
            )

    value_df = value_df.copy()
    value_df["label"] = 1

    negative_df = negative_df.copy()
    negative_df["label"] = 0

    combined = pd.concat([value_df, negative_df], ignore_index=True)

    if combined.duplicated(subset=["label", "sample_num"]).any():
        raise ValueError(
            "Duplicate (label, sample_num) pairs found across "
            "value_success_nw.csv / negative_success_nwf.csv."
        )

    return combined


def _make_landsat_file_lookup(landsat_source):
    """(label, sample_num) -> landsat_file, from the canonical source CSVs."""
    lookup = {}
    for row in landsat_source.itertuples(index=False):
        key = (int(row.label), int(row.sample_num))
        lookup[key] = str(row.landsat_file)
    return lookup


def resize_landsat(arr, size=(128, 128)):
    """
    Resize a raw Landsat crop from (C, H, W) [or (H, W)] to
    (C, size[0], size[1]). Mirrors dataset.py's resize_landsat so crops
    loaded directly from disk here match the (3, 128, 128) shape the
    frozen Landsat classifier expects.
    """
    tensor = torch.from_numpy(np.asarray(arr, dtype=np.float32))

    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)

    tensor = tensor.unsqueeze(0)

    tensor = F.interpolate(
        tensor, size=size, mode="bilinear", align_corners=False
    )

    return tensor.squeeze(0).numpy()


def _apply_minmax_stats(arr, stats):
    """
    Apply per-channel minmax normalization using stats saved by
    dataset.py's build_inSAR_dataset / build_landsat_dataset - the SAME
    train-split-derived min/max/median each frozen branch was actually
    trained with. arr is (C, H, W); stats has one "channel_{c}" entry per
    channel, each with "min"/"max"/"median".

    This mirrors dataset.py's minmax branch exactly: every channel goes
    through normalize(x, min, max, median) uniformly (InSAR's correlation
    channel is NOT special-cased under minmax - that special-casing only
    happens in the global_zscore/robust_zscore branches, which are not in
    use here).
    """
    arr = arr.copy()

    for c in range(arr.shape[0]):
        channel_stats = stats[f"channel_{c}"]
        arr[c] = normalize(
            arr[c],
            channel_stats["min"],
            channel_stats["max"],
            channel_stats["median"],
        )

    return arr


def _load_landsat_array(landsat_root_by_label, label, landsat_file):
    """
    Load one raw Landsat crop from disk and resize it to (3, 128, 128).

    landsat_root_by_label maps label -> directory the landsat_file
    filenames (e.g. "sample_7.npy") are relative to. Value and negative
    crops live in separate folders, so the root depends on the label.
    If landsat_file is already an absolute path, Path.__truediv__
    ignores the root automatically.
    """
    root = landsat_root_by_label[label]
    path = Path(root) / landsat_file

    if not path.exists():
        raise FileNotFoundError(
            f"Landsat crop file not found: {path} "
            f"(label={label}, landsat_file={landsat_file}). "
            "Check LANDSAT_VALUE_CROP_DIR / LANDSAT_NEGATIVE_CROP_DIR "
            "in ensemble_train.py."
        )

    arr = np.load(path).astype(np.float32)
    return resize_landsat(arr)


class PairedEmbeddingDataset(Dataset):
    """Paired 4x4-km InSAR/Landsat samples from the combined manifest."""

    def __init__(self, insar_x, landsat_x, labels, point_ids, metadata):
        if not (len(insar_x) == len(landsat_x) == len(labels) == len(point_ids)):
            raise ValueError("Paired dataset lengths differ")

        self.insar = np.asarray(insar_x, dtype=np.float32)
        self.landsat = np.asarray(landsat_x, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.float32)
        self.point_ids = np.asarray(point_ids)
        self.metadata = metadata.reset_index(drop=True)

        if self.insar.ndim != 4 or self.insar.shape[1:] != (3, 50, 50):
            raise ValueError(f"Expected InSAR shape (N,3,50,50), got {self.insar.shape}")
        if self.landsat.ndim != 4 or self.landsat.shape[1:] != (3, 128, 128):
            raise ValueError(f"Expected Landsat shape (N,3,128,128), got {self.landsat.shape}")
        if not np.isfinite(self.insar).all():
            raise ValueError("InSAR contains NaN/Inf")
        if not np.isfinite(self.landsat).all():
            raise ValueError("Landsat contains NaN/Inf")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return (
            torch.from_numpy(self.insar[index]),
            torch.from_numpy(self.landsat[index]),
            torch.tensor(self.labels[index], dtype=torch.float32),
        )


def build_ensemble_datasets(
    split_dir,
    manifest_path,
    insar_val_meta_path,
    insar_neg_meta_path,
    landsat_value_metadata_path,
    landsat_negative_metadata_path,
    landsat_value_crop_dir,
    landsat_negative_crop_dir,
    normalization="minmax",
):
    split_dir = Path(split_dir)
    manifest = _validate_manifest(manifest_path)

    insar_meta = _load_metadata(split_dir, "inSAR")
    # Use the bridged lookup here:
    insar_lookup = _make_bridged_insar_lookup(
        insar_meta, insar_val_meta_path, insar_neg_meta_path
    )

    insar = {s: _load_saved_split(split_dir, "inSAR", s) for s in ("train", "val", "test")}

    # Both frozen branches were trained on minmax-normalized inputs (per
    # Henry) - the raw split arrays and raw Landsat crops loaded above/
    # below are NOT normalized, so we apply the exact train-derived stats
    # each branch was actually trained with (see dataset.py). A single
    # set of stats covers both labels, since build_inSAR_dataset /
    # build_landsat_dataset compute them from the combined (value +
    # negative) train split, not per-label.
    insar_stats = load_normalization_stats(split_dir, "inSAR", normalization)
    landsat_stats = load_normalization_stats(split_dir, "landsat", normalization)

    landsat_source = _load_landsat_source_metadata(
        landsat_value_metadata_path, landsat_negative_metadata_path
    )
    landsat_file_lookup = _make_landsat_file_lookup(landsat_source)

    landsat_root_by_label = {
        1: landsat_value_crop_dir,
        0: landsat_negative_crop_dir,
    }

    split_rows = {s: [] for s in ("train", "val", "test")}
    unmatched_insar = unmatched_landsat = 0

    for _, row in manifest.iterrows():
        label = int(row.label)
        ikey = (label, int(row.insar_sample_num))
        lkey = (label, int(row.landsat_sample_num))

        im = insar_lookup.get(ikey)
        canonical_landsat_file = landsat_file_lookup.get(lkey)

        if im is None:
            unmatched_insar += 1
            continue
        if canonical_landsat_file is None:
            unmatched_landsat += 1
            continue

        # Cross-check the manifest's own copy against the canonical
        # source, in case the manifest has gone stale since it was built.
        if str(row.landsat_file) != canonical_landsat_file:
            raise ValueError(
                f"Landsat file mismatch for point_id={row.point_id}: "
                f"manifest says {row.landsat_file}, canonical source "
                f"says {canonical_landsat_file}"
            )

        split = im["split"]
        split_rows[split].append((row, im, canonical_landsat_file))

    print(f"Manifest rows: {len(manifest)}")
    print(f"Unmatched InSAR rows (not in InSAR train/val/test split): {unmatched_insar}")
    print(f"Unmatched Landsat rows (sample_num not found in source CSVs): {unmatched_landsat}")

    datasets = {}
    for split in ("train", "val", "test"):
        rows = split_rows[split]
        if not rows:
            raise ValueError(f"No valid paired samples found for {split}")

        ix, lx, y, point_ids = [], [], [], []
        metadata_rows = []

        for row, im, landsat_file in rows:
            iidx = im["split_index"]
            label = int(row.label)

            insar_arr = _apply_minmax_stats(insar[split][0][iidx], insar_stats)

            landsat_arr = _load_landsat_array(
                landsat_root_by_label, label, landsat_file
            )
            landsat_arr = _apply_minmax_stats(landsat_arr, landsat_stats)

            ix.append(insar_arr)
            lx.append(landsat_arr)
            y.append(label)
            point_ids.append(int(row.point_id))
            metadata_rows.append(row.to_dict())

        metadata_df = pd.DataFrame(metadata_rows)
        datasets[split] = PairedEmbeddingDataset(
            np.stack(ix), np.stack(lx), np.asarray(y, dtype=np.float32),
            point_ids, metadata_df
        )

        positives = int(np.sum(y))
        print(
            f"Ensemble {split}: {len(y)} paired | "
            f"positives={positives} | negatives={len(y)-positives}"
        )

    return datasets["train"], datasets["val"], datasets["test"]


def build_ensemble_dataloaders(
    split_dir,
    manifest_path,
    insar_val_meta_path,
    insar_neg_meta_path,
    landsat_value_metadata_path,
    landsat_negative_metadata_path,
    landsat_value_crop_dir,
    landsat_negative_crop_dir,
    batch_size=32,
    normalization="minmax",
):
    train, val, test = build_ensemble_datasets(
        split_dir,
        manifest_path,
        insar_val_meta_path,
        insar_neg_meta_path,
        landsat_value_metadata_path,
        landsat_negative_metadata_path,
        landsat_value_crop_dir,
        landsat_negative_crop_dir,
        normalization=normalization,
    )
    generator = torch.Generator().manual_seed(42)

    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, generator=generator),
        DataLoader(val, batch_size=batch_size, shuffle=False),
        DataLoader(test, batch_size=batch_size, shuffle=False),
    )
