"""
build_matched_insar_npy.py

Turns matched_pairs.csv (output of match_insar_by_lithology.py) into new
.npy sample arrays that plug directly into the existing InSAR pipeline --
same shape/usage as processed_inSAR_value.npy / processed_inSAR_negative.npy
in dataset.py's build_inSAR_dataset / build_inSAR_dataloaders (the same
functions train_inSAR.py already calls).

Produces, in --out-dir:
    lithology_matched_value.npy               (N_value, 3, 50, 50)
    lithology_matched_negative.npy            (N_negative, 3, 50, 50)
    lithology_matched_value_metadata.csv      (one row per value crop)
    lithology_matched_negative_metadata.csv   (one row per negative crop)

Each metadata CSV's row order matches its corresponding .npy exactly, and
each row includes center_lon/center_lat for that crop's location -- pulled
from the original value/negative metadata CSVs by point_id (matched_pairs.csv
itself doesn't carry coordinates, only point_id + lithology_code + distance_km).

WHY POSITION-BASED, NOT sample_num-VALUE-BASED, INDEXING
---------------------------------------------------------
sample_num in processed_inSAR_value_metadata_deduped_full.csv /
processed_inSAR_negative_metadata_deduped.csv is a label assigned before
deduping and is NOT contiguous (e.g. value sample_num goes up to 12959
across only 12562 rows), so it cannot be used as a direct index into the
deduped .npy arrays. This script instead assumes the deduped .npy and its
paired metadata CSV are row-aligned (row i of the CSV == row i of the
.npy -- how they'd be saved together in the same processing step) and
builds a sample_num -> row-position lookup FROM the CSV. It asserts the
.npy length matches the CSV row count first, so a bad alignment fails
loudly instead of silently returning the wrong crop.

If that assertion fails for you, it means the .npy was NOT saved
row-aligned with this particular metadata CSV -- check whether an
un-deduped version of the .npy is what actually matches sample_num as a
direct index, and point --value-npy/--negative-npy at that instead.

USAGE
-----
python build_matched_insar_npy.py \
    --matched-pairs matched_pairs.csv \
    --value-metadata ../processed_inSAR_value_metadata_deduped_full.csv \
    --negative-metadata ../processed_inSAR_negative_metadata_deduped.csv \
    --value-npy ../processed_inSAR_value_deduped_full.npy \
    --negative-npy ../processed_inSAR_negative_deduped.npy \
    --mode one \
    --out-dir matched_insar_dataset
"""

import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd


def parse_list_col(series):
    """matched_pairs.csv stores sample-number lists as string reprs like
    '[123, 456]' (round-tripped through CSV) -- parse back into real
    python lists of ints."""
    def _parse(v):
        if isinstance(v, list):
            return v
        return [int(x) for x in ast.literal_eval(v)]
    return series.apply(_parse)


def build_position_lookup(metadata_path, npy_path):
    meta = pd.read_csv(metadata_path)

    if meta["sample_num"].duplicated().any():
        raise ValueError(
            f"{metadata_path} has duplicate sample_num values -- "
            "the position lookup assumes sample_num uniquely identifies a row."
        )

    array = np.load(npy_path, mmap_mode="r")

    if len(array) != len(meta):
        raise ValueError(
            f"Row-alignment check failed for {metadata_path} vs {npy_path}: "
            f"metadata has {len(meta)} rows but the .npy has {len(array)} "
            "entries. They must be row-aligned for this script's indexing "
            "to be correct -- stopping rather than guessing which sample "
            "corresponds to which row."
        )

    # position in the CSV (== position in the .npy, given row-alignment)
    # for every sample_num value
    position_lookup = pd.Series(meta.index.values, index=meta["sample_num"].values)

    return array, position_lookup


def build_coord_lookup(metadata_path):
    """
    point_id -> (center_lon, center_lat). A point_id can have multiple
    metadata rows (multiple InSAR pairs at the same location); coordinates
    are identical across them, so the first row per point_id is enough.
    """
    meta = pd.read_csv(metadata_path)
    coords = meta.groupby("point_id")[["center_lon", "center_lat"]].first()
    return coords


def select_positions(sample_num_lists, lookup, mode):
    """
    sample_num_lists: a pandas Series of lists of sample_num values
                       (one list per matched pair, on one side)
    mode: "all" -> use every sample_num in every list
          "one" -> use only the first (smallest) sample_num from each
                   list -- one crop per matched location, giving a
                   value/negative-balanced dataset
    """
    positions = []
    for sample_nums in sample_num_lists:
        chosen = sample_nums if mode == "all" else sample_nums[:1]
        for sn in chosen:
            if sn not in lookup.index:
                raise KeyError(
                    f"sample_num {sn} from matched_pairs.csv was not found in "
                    "the metadata CSV -- matched_pairs.csv and the metadata "
                    "CSV must come from the same processing run."
                )
            positions.append(int(lookup.loc[sn]))
    return positions


def build_side_metadata(
    matched,
    sample_num_col,
    point_id_col,
    partner_point_id_col,
    partner_col_name,
    label,
    coord_lookup,
    mode,
):
    """
    Build one metadata row per crop for a single side (value or negative),
    in the exact same order select_positions() uses -- so row i here lines
    up with row i of that side's .npy array.
    """
    rows = []
    for _, row in matched.iterrows():
        point_id = row[point_id_col]
        sample_nums = row[sample_num_col]
        chosen = sample_nums if mode == "all" else sample_nums[:1]
        lon, lat = coord_lookup.loc[point_id, ["center_lon", "center_lat"]]
        for sn in chosen:
            rows.append({
                "label": label,
                "point_id": point_id,
                "sample_num": sn,
                "center_lon": lon,
                "center_lat": lat,
                partner_col_name: row[partner_point_id_col],
                "lithology_code": row["lithology_code"],
                "distance_km": row["distance_km"],
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--matched-pairs", default="matched_pairs.csv")
    parser.add_argument(
        "--value-metadata", default="processed_inSAR_value_metadata_deduped_full.csv"
    )
    parser.add_argument(
        "--negative-metadata", default="processed_inSAR_negative_metadata_deduped.csv"
    )
    parser.add_argument("--value-npy", default="processed_inSAR_value_deduped_full.npy")
    parser.add_argument("--negative-npy", default="processed_inSAR_negative_deduped.npy")
    parser.add_argument(
        "--mode",
        choices=["one", "all"],
        default="one",
        help="'one' keeps exactly one crop per matched location (balanced "
        "value/negative counts, since negatives already have 1 crop each). "
        "'all' keeps every InSAR crop for every matched value location, "
        "which uses more data but skews the class balance since negatives "
        "still contribute only 1 crop each.",
    )
    parser.add_argument("--out-dir", default="matched_insar_dataset")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    matched = pd.read_csv(args.matched_pairs)
    matched["value_sample_nums"] = parse_list_col(matched["value_sample_nums"])
    matched["negative_sample_nums"] = parse_list_col(matched["negative_sample_nums"])

    print(f"Loaded {len(matched)} matched pairs from {args.matched_pairs}")

    print("\nBuilding position lookups (assumes each .npy is row-aligned with its metadata CSV)...")
    value_array, value_lookup = build_position_lookup(args.value_metadata, args.value_npy)
    negative_array, negative_lookup = build_position_lookup(args.negative_metadata, args.negative_npy)
    print(f"  value .npy   : {value_array.shape}")
    print(f"  negative .npy: {negative_array.shape}")

    value_coord_lookup = build_coord_lookup(args.value_metadata)
    negative_coord_lookup = build_coord_lookup(args.negative_metadata)

    value_positions = select_positions(matched["value_sample_nums"], value_lookup, args.mode)
    negative_positions = select_positions(matched["negative_sample_nums"], negative_lookup, args.mode)

    print(
        f"\nSelected {len(value_positions)} value crops and "
        f"{len(negative_positions)} negative crops (mode={args.mode})"
    )

    # Fancy-indexing a memmapped array with a list of positions materializes
    # exactly those rows without loading the full original array into RAM.
    matched_value_array = np.asarray(value_array[value_positions])
    matched_negative_array = np.asarray(negative_array[negative_positions])

    value_out_path = out_dir / "lithology_matched_value.npy"
    negative_out_path = out_dir / "lithology_matched_negative.npy"

    np.save(value_out_path, matched_value_array)
    np.save(negative_out_path, matched_negative_array)

    print(f"\nSaved {value_out_path}    shape={matched_value_array.shape}")
    print(f"Saved {negative_out_path} shape={matched_negative_array.shape}")
    print(f"TOTAL samples: {len(matched_value_array) + len(matched_negative_array)}")

    # -------------------------------------------------------------
    # Traceability metadata -- SEPARATE per side, each row order matching
    # its own .npy exactly, each including center_lon/center_lat.
    # -------------------------------------------------------------
    value_meta_df = build_side_metadata(
        matched,
        sample_num_col="value_sample_nums",
        point_id_col="value_point_id",
        partner_point_id_col="negative_point_id",
        partner_col_name="matched_negative_point_id",
        label=1,
        coord_lookup=value_coord_lookup,
        mode=args.mode,
    )
    negative_meta_df = build_side_metadata(
        matched,
        sample_num_col="negative_sample_nums",
        point_id_col="negative_point_id",
        partner_point_id_col="value_point_id",
        partner_col_name="matched_value_point_id",
        label=0,
        coord_lookup=negative_coord_lookup,
        mode=args.mode,
    )

    assert len(value_meta_df) == len(matched_value_array), (
        f"value metadata rows ({len(value_meta_df)}) != value .npy rows "
        f"({len(matched_value_array)}) -- ordering assumption broke."
    )
    assert len(negative_meta_df) == len(matched_negative_array), (
        f"negative metadata rows ({len(negative_meta_df)}) != negative .npy rows "
        f"({len(matched_negative_array)}) -- ordering assumption broke."
    )

    value_meta_out_path = out_dir / "lithology_matched_value_metadata.csv"
    negative_meta_out_path = out_dir / "lithology_matched_negative_metadata.csv"

    value_meta_df.to_csv(value_meta_out_path, index=False)
    negative_meta_df.to_csv(negative_meta_out_path, index=False)

    print(
        f"Saved {value_meta_out_path} ({len(value_meta_df)} rows, "
        "row order matches lithology_matched_value.npy)"
    )
    print(
        f"Saved {negative_meta_out_path} ({len(negative_meta_df)} rows, "
        "row order matches lithology_matched_negative.npy)"
    )

    print(
        "\nThese two .npy files are drop-in replacements for "
        "processed_inSAR_value.npy / processed_inSAR_negative.npy in "
        "dataset.py's build_inSAR_dataloaders (see train_inSAR.py). Point "
        "train_inSAR.py at these new paths -- it will create a fresh "
        "train/val/test split for this smaller, lithology-matched dataset "
        "since no split files exist for it yet."
    )


if __name__ == "__main__":
    main()
