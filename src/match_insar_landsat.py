"""
match_insar_landsat.py

Builds the manifest for the combined (InSAR + Landsat) ensemble
dataset.

Strategy (one-to-one):
    1. Match InSAR crops to Landsat crops by exact (center_lon,
       center_lat), since that is the only shared key between the
       two metadata sets (InSAR uses point_id, Landsat only has
       its own sample_num).
    2. Landsat has ~1 crop per location. InSAR can have 1-8 crops
       per location (multiple Sentinel-1 date pairs). For any
       location with more than one InSAR match, keep only the
       single BEST InSAR crop (highest mean of unw_valid_fraction
       / corr_valid_fraction), so every combined sample corresponds
       to a unique location and there is no reuse of a Landsat
       crop across multiple combined samples.
    3. Optionally downsample the VALUE combined set toward the
       NEGATIVE combined count to soften class imbalance, controlled
       by TARGET_RATIO (value : negative).

This script only reads metadata CSVs and writes a manifest CSV. It
does NOT copy or duplicate the actual .npy arrays - the manifest
records which InSAR sample_num and which Landsat file to pull from
the existing datasets when building the combined dataset tensors.

Run with DRY_RUN = True first to sanity check the counts before
writing the manifest.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------
INSAR_DIR = Path("new_inSAR_data/newest/deduped_output/lithology_matched_output_final/matched_insar_dataset")
LANDSAT_DIR = Path("new_landsat_data")

INSAR_VALUE_METADATA = INSAR_DIR / "lithology_matched_value_metadata.csv"
INSAR_NEGATIVE_METADATA = INSAR_DIR / "lithology_matched_negative_metadata.csv"

LANDSAT_VALUE_METADATA = LANDSAT_DIR / "value_success_nw.csv"
LANDSAT_NEGATIVE_METADATA = LANDSAT_DIR / "negative_success_nwf.csv"

OUTPUT_DIR = Path("combined_dataset")
MANIFEST_NAME = "combined_manifest.csv"

# value : negative count ratio to downsample VALUE toward.
# e.g. 1.0 = fully balanced, 1.5 = keep value at 1.5x negative count.
# Set to None to skip downsampling entirely.
TARGET_RATIO = 1.0

RANDOM_SEED = 42

# If True, only prints statistics - does not write the manifest.
DRY_RUN = False


# ---------------------------------------------------------
# Matching
# ---------------------------------------------------------
def match_insar_to_landsat(insar_metadata, landsat_metadata, label):
    """
    Match InSAR crops to Landsat crops by exact (center_lon,
    center_lat), then keep only the single best InSAR crop per
    matched location.

    Returns a DataFrame with one row per matched LOCATION
    (one-to-one InSAR <-> Landsat).
    """

    insar = insar_metadata.rename(
        columns={"sample_num": "insar_sample_num"}
    )[
        [
            "point_id",
            "center_lon",
            "center_lat",
            "insar_sample_num"
        ]
    ].copy()

    landsat = landsat_metadata.rename(
        columns={"sample_num": "landsat_sample_num"}
    )[
        [
            "landsat_sample_num",
            "landsat_file",
            "center_lon",
            "center_lat",
            "final_valid_fraction",
            "ndvi_mean",
        ]
    ].copy()

    merged = insar.merge(
        landsat,
        on=["center_lon", "center_lat"],
        how="inner",
    )

    print(f"\n[{label}] raw matched rows (before dedup): {len(merged)}")

    n_locations = merged[
        ["center_lon", "center_lat"]
    ].drop_duplicates().shape[0]

    print(f"[{label}] unique matched locations: {n_locations}")

    # Sort so the best crop (highest quality, then smallest
    # days_apart as a tiebreaker) comes first within each location,
    # then keep only the first row per location.
    merged = merged.sort_values(
        by=["center_lon", "center_lat"],
        ascending=[True, True],
    )

    deduped = merged.drop_duplicates(
        subset=["center_lon", "center_lat"],
        keep="first",
    ).reset_index(drop=True)

    n_multi = len(merged) - len(deduped)

    print(
        f"[{label}] dropped {n_multi} lower-quality duplicate "
        f"InSAR crops -> {len(deduped)} one-to-one combined samples"
    )

    deduped["label"] = label

    return deduped


# ---------------------------------------------------------
# Downsampling
# ---------------------------------------------------------
def downsample_value(value_df, negative_count, target_ratio, seed=RANDOM_SEED):
    """
    Randomly downsample the value combined set so that
    len(value_df) ~= target_ratio * negative_count.

    Does nothing if target_ratio is None or value is already
    at/under the target size.
    """

    if target_ratio is None:
        print("\nTARGET_RATIO is None - skipping downsampling.")
        return value_df

    target_count = int(round(target_ratio * negative_count))

    if len(value_df) <= target_count:
        print(
            f"\nValue count ({len(value_df)}) already at or below "
            f"target ({target_count}) - no downsampling needed."
        )
        return value_df

    rng = np.random.default_rng(seed)

    sampled_idx = rng.choice(
        value_df.index,
        size=target_count,
        replace=False,
    )

    downsampled = value_df.loc[sampled_idx].reset_index(drop=True)

    print(
        f"\nDownsampled VALUE from {len(value_df)} -> "
        f"{len(downsampled)} samples "
        f"(target ratio {target_ratio}:1 vs {negative_count} negatives)"
    )

    return downsampled


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------
def main():

    insar_val = pd.read_csv(INSAR_VALUE_METADATA)
    insar_neg = pd.read_csv(INSAR_NEGATIVE_METADATA)

    landsat_val = pd.read_csv(LANDSAT_VALUE_METADATA)
    landsat_neg = pd.read_csv(LANDSAT_NEGATIVE_METADATA)

    value_matches = match_insar_to_landsat(
        insar_val, landsat_val, label=1
    )

    negative_matches = match_insar_to_landsat(
        insar_neg, landsat_neg, label=0
    )

    value_matches = downsample_value(
        value_matches,
        negative_count=len(negative_matches),
        target_ratio=TARGET_RATIO,
    )

    combined = pd.concat(
        [value_matches, negative_matches],
        ignore_index=True,
    )

    total = len(combined)
    n_value = int((combined["label"] == 1).sum())
    n_negative = int((combined["label"] == 0).sum())

    print("\n==========================================")
    print("COMBINED DATASET SUMMARY")
    print("==========================================")
    print(f"Total combined samples: {total}")
    print(
        f"Value:    {n_value} "
        f"({100 * n_value / total:.1f}%)"
    )
    print(
        f"Negative: {n_negative} "
        f"({100 * n_negative / total:.1f}%)"
    )
    print(f"Ratio (value:negative): {n_value / n_negative:.3f}:1")

    output_columns = [
        "label",
        "center_lon",
        "center_lat",
        "point_id",
        "insar_sample_num",
        "landsat_sample_num",
        "landsat_file",
        "final_valid_fraction",
        "ndvi_mean",
    ]

    combined = combined[output_columns]

    if DRY_RUN:
        print(
            "\nDRY_RUN is True - manifest NOT written. "
            "Set DRY_RUN = False to save the manifest."
        )
        print("\nManifest preview:")
        print(combined.head(10).to_string(index=False))
        return combined

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest_path = OUTPUT_DIR / MANIFEST_NAME

    combined.to_csv(manifest_path, index=False)

    print(f"\nManifest saved to: {manifest_path}")

    return combined


if __name__ == "__main__":
    main()
