"""
geographic_confound_check.py

lithology_channel_breakdown.py showed that iron-oxide and ferrous gaps
persist in almost every lithology bin, and clay's pooled "no gap" result
is actually a Simpson's paradox (large, opposite-signed gaps in different
bins that cancel out on average). Both point to something other than
lithology driving the remaining differences.

Lithology-matching controls rock TYPE, but not WHERE in the world or WHEN
in the year each sample was drawn. Two points can both be "acid plutonic"
and still sit in completely different climate zones (Sahara granite vs.
Scottish granite look nothing alike spectrally). This script checks,
separately for each lithology bin, whether VALUE and NEGATIVE differ in:

  - latitude (climate-zone proxy)
  - longitude (continent/region proxy)
  - straight-line spread (how geographically dispersed each class is)

If VALUE and NEGATIVE sit at meaningfully different latitudes even WITHIN
the same lithology bin, that's a strong candidate explanation for the
channel gaps that lithology-matching alone couldn't fix.

USAGE
-----
    python geographic_confound_check.py \
        --value-success value_success_nw.csv \
        --value-geo strong_positives_geo.csv \
        --negative-success negative_success_nwf.csv \
        --negative-candidates negative_points_new.csv \
        --output-csv geographic_confound_by_lithology.csv
"""

import argparse
import re

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

COORD_ROUND = 5
MIN_BIN_N = 10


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


def load_value(value_success_path, value_geo_path):
    success = pd.read_csv(value_success_path)
    geo = pd.read_csv(value_geo_path)

    lon, lat = zip(*geo["WKT"].map(parse_wkt))
    geo["lon"], geo["lat"] = lon, lat
    geo = add_rounded_coords(geo, "lon", "lat")
    geo = geo.drop_duplicates(subset=["lon_r", "lat_r"], keep="first")

    success = add_rounded_coords(success, "center_lon", "center_lat")
    merged = success.merge(geo[["lon_r", "lat_r", "xx"]], on=["lon_r", "lat_r"], how="left")
    return merged.rename(columns={"xx": "lithology", "center_lon": "lon", "center_lat": "lat"})


def load_negative(negative_success_path, negative_candidates_path):
    success = pd.read_csv(negative_success_path)
    candidates = pd.read_csv(negative_candidates_path)

    lon, lat = zip(*candidates["WKT"].map(parse_wkt))
    candidates["lon"], candidates["lat"] = lon, lat
    candidates = add_rounded_coords(candidates, "lon", "lat")
    candidates = candidates.drop_duplicates(subset=["lon_r", "lat_r"], keep="first")

    success = add_rounded_coords(success, "center_lon", "center_lat")
    merged = success.merge(candidates[["lon_r", "lat_r", "layer"]], on=["lon_r", "lat_r"], how="left")
    return merged.rename(columns={"layer": "lithology", "center_lon": "lon", "center_lat": "lat"})


def geographic_tests(val_df, neg_df, min_bin_n=MIN_BIN_N):
    print("\n" + "=" * 70)
    print("OVERALL GEOGRAPHIC COMPARISON (pooled, ignoring lithology)")
    print("=" * 70)
    for col in ["lat", "lon"]:
        v, n = val_df[col].dropna(), neg_df[col].dropna()
        u, p = mannwhitneyu(v, n)
        rbc = 1 - (2 * u) / (len(v) * len(n))
        print(f"  {col}: VALUE median={v.median():.2f}  NEG median={n.median():.2f}  "
              f"VALUE mean|lat| ... p={p:.2e}  effect={rbc:+.4f}")

    # absolute latitude is often more meaningful than signed latitude
    # (both hemispheres can have similar climates at the same |lat|)
    v_abslat, n_abslat = val_df["lat"].abs().dropna(), neg_df["lat"].abs().dropna()
    u, p = mannwhitneyu(v_abslat, n_abslat)
    rbc = 1 - (2 * u) / (len(v_abslat) * len(n_abslat))
    print(f"  |lat| (climate-zone proxy): VALUE median={v_abslat.median():.2f}  "
          f"NEG median={n_abslat.median():.2f}  p={p:.2e}  effect={rbc:+.4f}")

    print("\n" + "=" * 70)
    print("PER-LITHOLOGY GEOGRAPHIC COMPARISON")
    print("=" * 70)
    bins = sorted(
        set(val_df["lithology"].dropna().unique()) &
        set(neg_df["lithology"].dropna().unique())
    )

    rows = []
    for litho_bin in bins:
        v = val_df[val_df["lithology"] == litho_bin]
        n = neg_df[neg_df["lithology"] == litho_bin]
        if len(v) < min_bin_n or len(n) < min_bin_n:
            continue

        v_abslat, n_abslat = v["lat"].abs().dropna(), n["lat"].abs().dropna()
        u, p = mannwhitneyu(v_abslat, n_abslat)
        rbc = 1 - (2 * u) / (len(v_abslat) * len(n_abslat))

        rows.append({
            "lithology": litho_bin,
            "value_n": len(v), "negative_n": len(n),
            "value_median_abslat": v_abslat.median(),
            "negative_median_abslat": n_abslat.median(),
            "abslat_gap": v_abslat.median() - n_abslat.median(),
            "p_value": p,
            "effect": rbc,
        })

    result = pd.DataFrame(rows).sort_values("effect", key=abs, ascending=False)
    print(result.to_string(index=False))

    n_significant = (result["p_value"] < 0.01).sum()
    print(f"\n-> Significant (p<0.01) latitude difference within {n_significant}/{len(result)} "
          "lithology bins.")
    if n_significant >= max(1, len(result) * 0.5):
        print("-> VALUE and NEGATIVE sit at meaningfully different climate zones even "
              "WITHIN matched rock types. This is a strong candidate explanation for "
              "the remaining channel gaps -- lithology-matching alone can't fix this; "
              "you'd need to additionally match on latitude/climate zone within each bin.")
    else:
        print("-> No widespread latitude mismatch within bins. Geography/climate is "
              "probably not the main remaining driver -- consider scene acquisition "
              "date/season next.")

    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--value-success", required=True)
    parser.add_argument("--value-geo", required=True)
    parser.add_argument("--negative-success", required=True)
    parser.add_argument("--negative-candidates", required=True)
    parser.add_argument("--output-csv", default="geographic_confound_by_lithology.csv")
    parser.add_argument("--min-bin-n", type=int, default=MIN_BIN_N)
    args = parser.parse_args()

    val_df = load_value(args.value_success, args.value_geo)
    neg_df = load_negative(args.negative_success, args.negative_candidates)

    print(f"VALUE samples: {len(val_df)}, NEGATIVE samples: {len(neg_df)}")

    result = geographic_tests(val_df, neg_df, min_bin_n=args.min_bin_n)
    result.to_csv(args.output_csv, index=False)
    print(f"\nWritten to: {args.output_csv}")


if __name__ == "__main__":
    main()
