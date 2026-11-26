"""
lithology_channel_breakdown.py

The single most important open question from the analysis so far: is the
iron-oxide gap (and whatever remains of the clay/ferrous gaps) actually
driven by lithology composition, or does it persist even when comparing
VALUE and NEGATIVE samples that sit on the SAME rock type?

This script answers that directly. For every lithology bin present in
both classes with enough samples to test, it runs a Mann-Whitney U test
comparing VALUE vs NEGATIVE *within that bin only*, for each of the three
ratio channels. If a channel's gap disappears once you control for
lithology, it's a compositional artifact (like clay and ferrous turned
out to be). If it persists across most/all bins even with rock type held
constant, it's something else -- climate, scene selection, or a real
signal -- and lithology rebalancing alone won't fix it.

USAGE
-----
    python lithology_channel_breakdown.py \
        --value-success value_success_nw.csv \
        --value-geo strong_positives_geo.csv \
        --value-features value_per_sample_features.csv \
        --negative-success negative_success_nwf.csv \
        --negative-candidates negative_points_new.csv \
        --negative-features negative_per_sample_features.csv \
        --output-csv lithology_channel_breakdown.csv

Point --value-success/--negative-success at whatever success CSVs
correspond to your CURRENT dataset version (e.g. the downsampled VALUE
success CSV and the backfilled NEGATIVE success CSV) -- the lithology
source files (--value-geo, --negative-candidates) stay the same since
they're just the original candidate pools.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

COORD_ROUND = 5
MIN_BIN_N = 10  # minimum samples per class per bin to bother testing
CHANNEL_NAMES = {
    "ch0_mean": "B4/B2 (iron oxides)",
    "ch1_mean": "B6/B7 (clay minerals)",
    "ch2_mean": "B6/B5 (ferrous minerals)",
}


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


def load_value_lithology(value_success_path, value_geo_path, value_features_path):
    success = pd.read_csv(value_success_path)
    geo = pd.read_csv(value_geo_path)
    features = pd.read_csv(value_features_path)

    lon, lat = zip(*geo["WKT"].map(parse_wkt))
    geo["lon"], geo["lat"] = lon, lat
    geo = add_rounded_coords(geo, "lon", "lat")
    geo = geo.drop_duplicates(subset=["lon_r", "lat_r"], keep="first")

    success = add_rounded_coords(success, "center_lon", "center_lat")
    merged = success.merge(geo[["lon_r", "lat_r", "xx"]], on=["lon_r", "lat_r"], how="left")
    merged = merged.merge(
        features, left_on="landsat_file", right_on="filename", how="inner"
    )
    n_unmatched = merged["xx"].isna().sum()
    if n_unmatched:
        print(f"WARNING: {n_unmatched}/{len(merged)} VALUE samples had no lithology match.")
    return merged.rename(columns={"xx": "lithology"})


def load_negative_lithology(negative_success_path, negative_candidates_path, negative_features_path):
    success = pd.read_csv(negative_success_path)
    candidates = pd.read_csv(negative_candidates_path)
    features = pd.read_csv(negative_features_path)

    lon, lat = zip(*candidates["WKT"].map(parse_wkt))
    candidates["lon"], candidates["lat"] = lon, lat
    candidates = add_rounded_coords(candidates, "lon", "lat")
    candidates = candidates.drop_duplicates(subset=["lon_r", "lat_r"], keep="first")

    success = add_rounded_coords(success, "center_lon", "center_lat")
    merged = success.merge(candidates[["lon_r", "lat_r", "layer"]], on=["lon_r", "lat_r"], how="left")
    merged = merged.merge(
        features, left_on="landsat_file", right_on="filename", how="inner"
    )
    n_unmatched = merged["layer"].isna().sum()
    if n_unmatched:
        print(f"WARNING: {n_unmatched}/{len(merged)} NEGATIVE samples had no lithology match.")
    return merged.rename(columns={"layer": "lithology"})


def within_bin_tests(val_merged, neg_merged, min_bin_n=MIN_BIN_N):
    bins = sorted(
        set(val_merged["lithology"].dropna().unique()) &
        set(neg_merged["lithology"].dropna().unique())
    )

    rows = []
    for litho_bin in bins:
        v = val_merged[val_merged["lithology"] == litho_bin]
        n = neg_merged[neg_merged["lithology"] == litho_bin]

        if len(v) < min_bin_n or len(n) < min_bin_n:
            continue

        row = {"lithology": litho_bin, "value_n": len(v), "negative_n": len(n)}
        for col, label in CHANNEL_NAMES.items():
            vv, nn = v[col].dropna(), n[col].dropna()
            if len(vv) < min_bin_n or len(nn) < min_bin_n:
                row[f"{col}_p"] = np.nan
                row[f"{col}_effect"] = np.nan
                row[f"{col}_val_median"] = np.nan
                row[f"{col}_neg_median"] = np.nan
                continue
            u, p = mannwhitneyu(vv, nn)
            rbc = 1 - (2 * u) / (len(vv) * len(nn))
            row[f"{col}_p"] = p
            row[f"{col}_effect"] = rbc
            row[f"{col}_val_median"] = vv.median()
            row[f"{col}_neg_median"] = nn.median()
        rows.append(row)

    return pd.DataFrame(rows)


def overall_test(val_merged, neg_merged):
    print("\n" + "=" * 70)
    print("OVERALL (POOLED, IGNORING LITHOLOGY) -- for reference")
    print("=" * 70)
    for col, label in CHANNEL_NAMES.items():
        vv, nn = val_merged[col].dropna(), neg_merged[col].dropna()
        u, p = mannwhitneyu(vv, nn)
        rbc = 1 - (2 * u) / (len(vv) * len(nn))
        print(f"  {label:28s}: VALUE median={vv.median():.4f} NEG median={nn.median():.4f} "
              f"p={p:.2e} effect={rbc:+.4f}")


def summarize(breakdown):
    print("\n" + "=" * 70)
    print("PER-LITHOLOGY BREAKDOWN")
    print("=" * 70)
    for col, label in CHANNEL_NAMES.items():
        print(f"\n--- {label} ---")
        sub = breakdown[["lithology", "value_n", "negative_n",
                          f"{col}_val_median", f"{col}_neg_median",
                          f"{col}_p", f"{col}_effect"]].dropna()
        sub = sub.sort_values(f"{col}_effect", key=abs, ascending=False)
        print(sub.to_string(index=False))

        n_significant = (sub[f"{col}_p"] < 0.01).sum()
        n_total = len(sub)
        mean_abs_effect = sub[f"{col}_effect"].abs().mean()
        print(f"\n  -> Significant (p<0.01) in {n_significant}/{n_total} bins tested. "
              f"Mean |effect| across bins: {mean_abs_effect:.4f}")
        if n_significant >= max(1, n_total * 0.6):
            print("  -> Gap persists across MOST lithology bins: likely NOT purely "
                  "a composition artifact -- look elsewhere (climate, scene "
                  "selection, or a real signal).")
        elif n_significant == 0:
            print("  -> No significant gap in ANY bin: this channel's overall "
                  "difference is fully explained by lithology composition.")
        else:
            print("  -> Gap is significant in SOME bins only: partially "
                  "lithology-driven, partially something else. Check which "
                  "specific bins below.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--value-success", required=True)
    parser.add_argument("--value-geo", required=True)
    parser.add_argument("--value-features", required=True)
    parser.add_argument("--negative-success", required=True)
    parser.add_argument("--negative-candidates", required=True)
    parser.add_argument("--negative-features", required=True)
    parser.add_argument("--output-csv", default="lithology_channel_breakdown.csv")
    parser.add_argument("--min-bin-n", type=int, default=MIN_BIN_N)
    args = parser.parse_args()

    val_merged = load_value_lithology(args.value_success, args.value_geo, args.value_features)
    neg_merged = load_negative_lithology(args.negative_success, args.negative_candidates, args.negative_features)

    print(f"VALUE samples with matched lithology + features: {len(val_merged)}")
    print(f"NEGATIVE samples with matched lithology + features: {len(neg_merged)}")

    overall_test(val_merged, neg_merged)

    breakdown = within_bin_tests(val_merged, neg_merged, min_bin_n=args.min_bin_n)
    summarize(breakdown)

    breakdown.to_csv(args.output_csv, index=False)
    print(f"\nFull breakdown written to: {args.output_csv}")


if __name__ == "__main__":
    main()
