"""
Deduplicate the inSAR value/negative datasets, then downsample the value set
to roughly match the negative count for a balanced training set.

Usage:
    python dedupe_and_balance.py

Adjust the CONFIG block below to point at your actual file paths.
"""

import numpy as np
import pandas as pd
from pathlib import Path

# CONFIG
VALUE_NPY = "processed_inSAR_value.npy"
NEGATIVE_NPY = "processed_inSAR_negative.npy"

# Optional: set to None if you don't have / don't want to sync metadata.
# Must be in the SAME ROW ORDER as the corresponding .npy file.
VALUE_METADATA_CSV = "processed_inSAR_value_metadata.csv"
NEGATIVE_METADATA_CSV = "processed_inSAR_negative_metadata.csv"

OUTPUT_DIR = Path("deduped_output")
RANDOM_SEED = 42
# ======================================================================


def dedupe_dataset(arr: np.ndarray, metadata: pd.DataFrame | None, label: str):
    """
    Remove exact byte-for-byte duplicate samples (keeping the first occurrence
    of each). Returns the deduplicated array and (optionally) the
    correspondingly filtered metadata DataFrame.
    """
    n = arr.shape[0]
    seen = {}
    keep_mask = np.zeros(n, dtype=bool)

    for i in range(n):
        h = hash(arr[i].tobytes())
        if h not in seen:
            seen[h] = i
            keep_mask[i] = True

    n_kept = keep_mask.sum()
    n_removed = n - n_kept
    print(f"[{label}] {n:,} -> {n_kept:,} samples "
          f"({n_removed:,} exact duplicates removed, "
          f"{n_removed / n * 100:.2f}%)")

    deduped_arr = arr[keep_mask]

    deduped_meta = None
    if metadata is not None:
        if len(metadata) != n:
            raise ValueError(
                f"[{label}] metadata has {len(metadata)} rows but array has "
                f"{n} samples — they must be in matching order/length. "
                f"Skipping metadata sync for this dataset."
            )
        deduped_meta = metadata.loc[keep_mask].reset_index(drop=True)

    return deduped_arr, deduped_meta


def balance_by_downsampling(arr, metadata, target_n, rng, label):
    """Randomly downsample arr (and matching metadata) to target_n samples."""
    n = arr.shape[0]
    if n <= target_n:
        print(f"[{label}] already at or below target ({n:,} <= {target_n:,}), "
              f"no downsampling needed.")
        return arr, metadata

    idx = rng.choice(n, size=target_n, replace=False)
    idx.sort()  # keep original relative ordering, easier to eyeball/debug

    print(f"[{label}] downsampled {n:,} -> {target_n:,} samples")

    balanced_arr = arr[idx]
    balanced_meta = metadata.iloc[idx].reset_index(drop=True) if metadata is not None else None
    return balanced_arr, balanced_meta


def load_metadata(path):
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        print(f"  (metadata file not found at {p}, proceeding without it)")
        return None
    return pd.read_csv(p)


def main():
    rng = np.random.default_rng(RANDOM_SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Load ----
    print("Loading datasets...")
    val = np.load(VALUE_NPY)
    neg = np.load(NEGATIVE_NPY)
    val_meta = load_metadata(VALUE_METADATA_CSV)
    neg_meta = load_metadata(NEGATIVE_METADATA_CSV)

    print(f"Loaded value: {val.shape}, negative: {neg.shape}")

    # ---- Dedupe ----
    print("\nDeduplicating...")
    val_dd, val_meta_dd = dedupe_dataset(val, val_meta, "value")
    neg_dd, neg_meta_dd = dedupe_dataset(neg, neg_meta, "negative")

    # ---- Balance (downsample value to roughly match negative count) ----
    print("\nBalancing classes...")
    target_n = neg_dd.shape[0]
    val_balanced, val_meta_balanced = balance_by_downsampling(
        val_dd, val_meta_dd, target_n, rng, "value"
    )

    # ---- Save ----
    print("\nSaving outputs...")
    np.save(OUTPUT_DIR / "processed_inSAR_value_deduped_balanced.npy", val_balanced)
    np.save(OUTPUT_DIR / "processed_inSAR_negative_deduped.npy", neg_dd)

    # Also save the deduped-but-NOT-downsampled value set, in case you want
    # the full deduped pool later when you resample negatives up instead.
    np.save(OUTPUT_DIR / "processed_inSAR_value_deduped_full.npy", val_dd)

    if val_meta_balanced is not None:
        val_meta_balanced.to_csv(
            OUTPUT_DIR / "processed_inSAR_value_metadata_deduped_balanced.csv", index=False
        )
    if val_meta_dd is not None:
        val_meta_dd.to_csv(
            OUTPUT_DIR / "processed_inSAR_value_metadata_deduped_full.csv", index=False
        )
    if neg_meta_dd is not None:
        neg_meta_dd.to_csv(
            OUTPUT_DIR / "processed_inSAR_negative_metadata_deduped.csv", index=False
        )

    print("\n=== Final summary ===")
    print(f"Value (deduped, full pool):      {val_dd.shape[0]:,} samples")
    print(f"Value (deduped + balanced):      {val_balanced.shape[0]:,} samples")
    print(f"Negative (deduped):              {neg_dd.shape[0]:,} samples")
    print(f"\nOutputs written to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
