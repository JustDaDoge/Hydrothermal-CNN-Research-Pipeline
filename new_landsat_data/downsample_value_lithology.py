"""
downsample_value_lithology.py

Complementary strategy to backfill_negative_lithology.py: instead of (or
in addition to) growing NEGATIVE to match VALUE's lithology composition,
this trims VALUE DOWN to match NEGATIVE's *current* composition -- useful
when some lithology bins (e.g. granite/plutonic terrain) are intrinsically
hard to find low-vegetation negative examples for, no matter how many
extra candidates you draw. Meeting in the middle is often more practical
than exhausting a candidate pool that was never going to close the gap.

WHAT IT DOES
------------
1. Joins your VALUE success CSV back to its GLiM lithology source to get
   each accepted VALUE sample's rock-type.
2. Joins your NEGATIVE success CSV back to its candidate pool the same way
   to get the CURRENT (target) negative lithology distribution.
3. For every lithology bin where VALUE has MORE samples than the target
   proportion allows (given a chosen final VALUE total), randomly selects
   which excess samples to drop.
4. By default this only REPORTS the plan (dry run). With --execute, excess
   .npy files are MOVED to a `removed_for_balance/` subfolder (never
   deleted) and a trimmed copy of your success CSV is written alongside
   the original -- nothing is destroyed, everything is reversible.

This never adds anything to VALUE or touches NEGATIVE at all -- it only
removes a controlled, randomly-selected subset of VALUE's over-represented
bins.

USAGE
-----
Dry run first (always):
    python downsample_value_lithology.py \
        --value-success value_success_nw.csv \
        --value-geo strong_positives_geo.csv \
        --value-npy-dir value_landsat_ndvi_strict \
        --negative-success negative_success_nwf.csv \
        --negative-candidates negative_points_new.csv

Then actually move the excess files:
    python downsample_value_lithology.py \
        --value-success value_success_nw.csv \
        --value-geo strong_positives_geo.csv \
        --value-npy-dir value_landsat_ndvi_strict \
        --negative-success negative_success_nwf.csv \
        --negative-candidates negative_points_new.csv \
        --execute
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_SEED = 42
COORD_ROUND = 5
MIN_ANCHOR_SHARE = 0.02  # bins below this target share are excluded from auto-sizing
                          # the final total, same rationale as backfill_negative_lithology.py:
                          # a 2-sample bin gives a wildly unstable ratio and shouldn't be
                          # allowed to single-handedly force the total down.


# ---------------------------------------------------------------------------
# Loading / joining helpers (same approach as backfill_negative_lithology.py)
# ---------------------------------------------------------------------------
def parse_wkt(wkt):
    m = re.match(r"POINT \(([-\d.]+) ([-\d.]+)\)", str(wkt).strip())
    if m is None:
        return np.nan, np.nan
    return float(m.group(1)), float(m.group(2))


def add_rounded_coords(df, lon_col, lat_col):
    df = df.copy()
    df["lon_r"] = df[lon_col].round(COORD_ROUND)
    df["lat_r"] = df[lat_col].round(COORD_ROUND)
    return df


def load_value_lithology(value_success_path, value_geo_path):
    success = pd.read_csv(value_success_path)
    geo = pd.read_csv(value_geo_path)

    lon, lat = zip(*geo["WKT"].map(parse_wkt))
    geo["lon"], geo["lat"] = lon, lat
    geo = add_rounded_coords(geo, "lon", "lat")
    geo = geo.drop_duplicates(subset=["lon_r", "lat_r"], keep="first")

    success = add_rounded_coords(success, "center_lon", "center_lat")
    merged = success.merge(geo[["lon_r", "lat_r", "xx"]], on=["lon_r", "lat_r"], how="left")

    n_unmatched = merged["xx"].isna().sum()
    if n_unmatched:
        print(f"WARNING: {n_unmatched}/{len(merged)} VALUE samples could not be "
              "matched to a lithology code.")
    return merged


def load_negative_lithology(negative_success_path, negative_candidates_path):
    success = pd.read_csv(negative_success_path)
    candidates = pd.read_csv(negative_candidates_path)

    lon, lat = zip(*candidates["WKT"].map(parse_wkt))
    candidates["lon"], candidates["lat"] = lon, lat
    candidates = add_rounded_coords(candidates, "lon", "lat")
    candidates = candidates.drop_duplicates(subset=["lon_r", "lat_r"], keep="first")

    success = add_rounded_coords(success, "center_lon", "center_lat")
    merged = success.merge(candidates[["lon_r", "lat_r", "layer"]], on=["lon_r", "lat_r"], how="left")

    n_unmatched = merged["layer"].isna().sum()
    if n_unmatched:
        print(f"WARNING: {n_unmatched}/{len(merged)} NEGATIVE samples could not be "
              "matched to the candidate pool.")
    return merged


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------
def compute_downsample_plan(val_merged, target_prop, final_total=None):
    """
    val_merged: VALUE rows joined to lithology ('xx' column)
    target_prop: Series of desired proportions, indexed by lithology code
                 (typically NEGATIVE's current distribution)
    final_total: desired final VALUE sample count. If None, defaults to
                 the largest total that requires NO bin to grow (i.e. the
                 current total, unless that would need some bin to exceed
                 its current count -- see note below).
    """
    val_counts = val_merged["xx"].value_counts()
    usable_bins = [b for b in target_prop.index if b in val_counts.index]
    dropped = set(target_prop.index) - set(usable_bins)
    if dropped:
        print(f"NOTE: {dropped} appear in the target distribution but VALUE has "
              "no samples in these bins at all -- ignoring them.")

    target_prop = target_prop[usable_bins] / target_prop[usable_bins].sum()
    current = val_counts.reindex(usable_bins, fill_value=0)

    if final_total is None:
        # Largest total achievable via pure removal: the bin that is most
        # "scarce" relative to its target share caps how large the final
        # set can be without inventing new samples for that bin. Restrict
        # the search to bins with a non-trivial target share so a 2-sample
        # lithology class can't single-handedly force the total down to
        # near-nothing (same guard as backfill_negative_lithology.py).
        major = target_prop[target_prop >= MIN_ANCHOR_SHARE].index
        if len(major) == 0:
            major = target_prop.index
        ratio = current[major] / target_prop[major]
        final_total = int(np.floor(ratio.min()))
        limiting_bin = ratio.idxmin()
        print(f"No --final-total given. Largest achievable total via pure "
              f"downsampling (major bins only, >= {MIN_ANCHOR_SHARE:.0%} target share): "
              f"{final_total} (limited by bin '{limiting_bin}', which has "
              f"{current[limiting_bin]} samples and a {target_prop[limiting_bin]:.4f} "
              f"target share).")

    keep_n = (target_prop * final_total).round().astype(int)
    keep_n = np.minimum(keep_n, current)  # never invent samples
    drop_n = (current - keep_n).clip(lower=0)

    plan = pd.DataFrame({
        "target_%": (target_prop * 100).round(2),
        "current_n": current,
        "keep_n": keep_n,
        "drop_n": drop_n,
    }).sort_values("drop_n", ascending=False)

    return plan, final_total


def select_files_to_drop(val_merged, plan, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    drop_frames = []
    for litho_bin, row in plan.iterrows():
        n_drop = int(row["drop_n"])
        if n_drop <= 0:
            continue
        pool = val_merged[val_merged["xx"] == litho_bin]
        chosen = pool.sample(n=n_drop, random_state=rng.integers(0, 2**32 - 1))
        drop_frames.append(chosen)

    if not drop_frames:
        return pd.DataFrame(columns=val_merged.columns)
    return pd.concat(drop_frames, axis=0)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--value-success", required=True)
    parser.add_argument("--value-geo", required=True)
    parser.add_argument("--value-npy-dir", required=True,
                         help="Folder containing VALUE's .npy files (the 'landsat_file' "
                              "column in value-success should point to filenames here).")
    parser.add_argument("--negative-success", required=True)
    parser.add_argument("--negative-candidates", required=True)
    parser.add_argument("--final-total", type=int, default=None,
                         help="Desired final VALUE sample count. If omitted, the largest "
                              "total achievable via pure removal is used automatically.")
    parser.add_argument("--execute", action="store_true",
                         help="Actually move excess files. Without this, only reports the plan.")
    parser.add_argument("--output-success", default=None,
                         help="Where to write the trimmed success CSV. Defaults to "
                              "<value-success>_balanced.csv")
    parser.add_argument("--manifest-out", default="downsample_manifest.csv")
    args = parser.parse_args()

    val_merged = load_value_lithology(args.value_success, args.value_geo)
    neg_merged = load_negative_lithology(args.negative_success, args.negative_candidates)

    target_prop = neg_merged["layer"].value_counts()
    target_prop = target_prop / target_prop.sum()

    print("=" * 60)
    print("CURRENT STATE")
    print("=" * 60)
    print(f"VALUE accepted: {len(val_merged)}")
    print(f"NEGATIVE accepted (target distribution source): {len(neg_merged)}")

    plan, final_total = compute_downsample_plan(val_merged, target_prop, args.final_total)

    print("\n" + "=" * 60)
    print(f"DOWNSAMPLE PLAN (target final VALUE total = {final_total})")
    print("=" * 60)
    print(plan.to_string())
    print(f"\nTotal samples to drop: {plan['drop_n'].sum()}")
    print(f"Final VALUE total after downsampling: {len(val_merged) - plan['drop_n'].sum()}")

    if not args.execute:
        print("\n[DRY RUN] No files were touched. Re-run with --execute to apply.")

    to_drop = select_files_to_drop(val_merged, plan)

    manifest_rows = []
    for _, row in val_merged.iterrows():
        is_dropped = row["filename" if "filename" in row else "landsat_file"] in \
            to_drop.get("landsat_file", to_drop.get("filename", pd.Series(dtype=str))).values
        manifest_rows.append({
            "landsat_file": row.get("landsat_file", row.get("filename")),
            "lithology": row["xx"],
            "action": "drop" if is_dropped else "keep",
        })
    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(args.manifest_out, index=False)
    print(f"\nManifest written to: {args.manifest_out}")

    if not args.execute:
        return

    value_npy_dir = Path(args.value_npy_dir)
    removed_dir = value_npy_dir / "removed_for_balance"
    removed_dir.mkdir(exist_ok=True)

    moved = 0
    missing = 0
    for _, row in to_drop.iterrows():
        fname = row.get("landsat_file", row.get("filename"))
        src = value_npy_dir / fname
        if not src.exists():
            missing += 1
            continue
        shutil.move(str(src), str(removed_dir / fname))
        moved += 1

    print(f"\nMoved {moved} files to: {removed_dir}")
    if missing:
        print(f"WARNING: {missing} files listed for removal were not found in "
              f"{value_npy_dir} -- check --value-npy-dir is correct.")

    output_success = args.output_success or (
        str(Path(args.value_success).with_name(Path(args.value_success).stem + "_balanced.csv"))
    )
    original_success = pd.read_csv(args.value_success)
    dropped_filenames = set(to_drop.get("landsat_file", to_drop.get("filename", pd.Series(dtype=str))))
    file_col = "landsat_file" if "landsat_file" in original_success.columns else "filename"
    trimmed = original_success[~original_success[file_col].isin(dropped_filenames)]
    trimmed.to_csv(output_success, index=False)
    print(f"Trimmed success CSV written to: {output_success} ({len(trimmed)} rows)")


if __name__ == "__main__":
    main()
