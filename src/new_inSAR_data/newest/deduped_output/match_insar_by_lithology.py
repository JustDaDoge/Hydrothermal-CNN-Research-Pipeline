"""
match_insar_by_lithology.py  (corrected negative-side join)

Reforms the InSAR value/negative dataset to use the same constraint the
Landsat pipeline already used: each VALUE point is paired with a
NEGATIVE point that (a) shares the same GLiM lithology class and
(b) lies within a maximum distance (default 500 km).

INPUTS
------
value_metadata    : processed_inSAR_value_metadata_deduped_full.csv
                     (point_id, center_lon, center_lat, ..., sample_num)
negative_metadata : processed_inSAR_negative_metadata_deduped.csv
                     (point_id, center_lon, center_lat, ..., sample_num)
value_geo         : strong_positives_geo.csv
                     (dep_id, latitude, longitude, xx, Litho, ...)
negative_geo      : negative_points_new.csv
                     (WKT, layer)   <- the InSAR negative candidate pool.
                     NOTE: this file has no id column, so the join
                     against negative_metadata is done by COORDINATE
                     match (nearest point within --coord-tolerance-m),
                     not by any id/index. "layer" is the lithology code
                     and is renamed to "xx" internally so the rest of
                     the script is unchanged.

CHANGE FROM THE PREVIOUS VERSION
---------------------------------
The previous version joined negative_metadata to surrounding_negatives_geo_v2.csv
by an id/row-index column. That file turned out to be the LANDSAT negative
candidate pool, not InSAR's -- surrounding_negatives_geo_v2.csv should not
be used here at all. negative_points_new.csv is the correct InSAR negative
pool, but it carries no id, so load_negative_points() below now does a
nearest-coordinate spatial join instead of an id join, with a tolerance
(--coord-tolerance-m, default 250 m) to absorb minor floating-point/
reprojection drift between the two files. The join-rate AND the
nearest-match-distance distribution are both printed -- check that the
matched distances cluster near 0 m, not just that the match rate is high,
since a loose tolerance could otherwise silently pair each negative with
a merely-nearby (wrong) point instead of its true source point.

OUTPUT (written to --out-dir)
------------------------------
- matched_pairs.csv            : one row per matched (value, negative) point
- unmatched_value_points.csv   : value points with no eligible negative
- unmatched_negative_points.csv: negative points never used in a match
- printed summary of resulting dataset size, incl. comparison to
  --target-total

USAGE
-----
python match_insar_by_lithology.py \
    --value-metadata processed_inSAR_value_metadata_deduped_full.csv \
    --negative-metadata processed_inSAR_negative_metadata_deduped.csv \
    --value-geo strong_positives_geo.csv \
    --negative-geo negative_points_new.csv \
    --max-km 500 \
    --target-total 5000
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from sklearn.neighbors import BallTree
except ImportError as e:
    raise SystemExit(
        "This script needs scikit-learn (for BallTree radius search). "
        "Install with: pip install scikit-learn --break-system-packages"
    ) from e

try:
    import networkx as nx
except ImportError as e:
    raise SystemExit(
        "This script needs networkx (for maximum bipartite matching). "
        "Install with: pip install networkx --break-system-packages"
    ) from e

EARTH_RADIUS_KM = 6371.0088


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def parse_wkt_point(wkt):
    """'POINT (lon lat)' -> (lon, lat)."""
    s = str(wkt).strip()
    s = s.replace("POINT (", "").replace("POINT(", "").replace(")", "")
    lon, lat = map(float, s.split())
    return lon, lat


# ---------------------------------------------------------------------------
# Loading + joining lithology onto the InSAR point sets
# ---------------------------------------------------------------------------

def load_value_points(value_metadata_path, value_geo_path):
    meta = pd.read_csv(value_metadata_path)

    unique_points = (
        meta.groupby("point_id")
        .agg(
            center_lon=("center_lon", "first"),
            center_lat=("center_lat", "first"),
            sample_nums=("sample_num", lambda s: sorted(s.tolist())),
        )
        .reset_index()
    )

    geo = pd.read_csv(value_geo_path)
    geo = geo[["dep_id", "xx", "Litho"]].rename(columns={"dep_id": "point_id"})
    geo = geo.drop_duplicates(subset="point_id")

    merged = unique_points.merge(geo, on="point_id", how="left")

    n_total = len(merged)
    n_missing = merged["xx"].isna().sum()
    print(
        f"[value]    unique locations: {n_total}   "
        f"joined to lithology: {n_total - n_missing} "
        f"({100 * (n_total - n_missing) / n_total:.1f}%)"
    )

    return merged


def load_negative_points(negative_metadata_path, negative_geo_path, coord_tolerance_m=250.0):
    """
    negative_geo_path has no id column (WKT, layer) so it must be joined
    to negative_metadata by nearest coordinate, not by any key. We build a
    BallTree over the candidate pool's (lat, lon) and, for every unique
    negative_metadata location, take the nearest candidate point's
    lithology ("layer") IF it's within coord_tolerance_m -- otherwise
    that location is left without a lithology label (dropped later).
    """
    meta = pd.read_csv(negative_metadata_path)

    unique_points = (
        meta.groupby("point_id")
        .agg(
            center_lon=("center_lon", "first"),
            center_lat=("center_lat", "first"),
            sample_nums=("sample_num", lambda s: sorted(s.tolist())),
        )
        .reset_index()
    )

    geo = pd.read_csv(negative_geo_path)
    lon_lat = geo["WKT"].apply(parse_wkt_point)
    geo["lon"] = lon_lat.apply(lambda t: t[0])
    geo["lat"] = lon_lat.apply(lambda t: t[1])
    geo = geo.rename(columns={"layer": "xx"})

    geo_coords_rad = np.radians(geo[["lat", "lon"]].to_numpy())
    tree = BallTree(geo_coords_rad, metric="haversine")

    meta_coords_rad = np.radians(unique_points[["center_lat", "center_lon"]].to_numpy())
    dist_rad, idx = tree.query(meta_coords_rad, k=1)
    dist_km = dist_rad[:, 0] * EARTH_RADIUS_KM
    dist_m = dist_km * 1000.0
    nearest_idx = idx[:, 0]

    within_tolerance = dist_m <= coord_tolerance_m
    unique_points["xx"] = np.where(
        within_tolerance, geo["xx"].to_numpy()[nearest_idx], np.nan
    )

    n_total = len(unique_points)
    n_matched = within_tolerance.sum()
    print(
        f"[negative] unique locations: {n_total}   "
        f"coordinate-matched to lithology pool: {n_matched} "
        f"({100 * n_matched / n_total:.1f}%)  [tolerance={coord_tolerance_m:.0f} m]"
    )
    print(
        "    nearest-match distance (m) -- check this clusters near 0, "
        "not just that the match rate is high:"
    )
    print(
        f"    min={dist_m.min():.1f}  median={np.median(dist_m):.1f}  "
        f"p90={np.percentile(dist_m, 90):.1f}  max={dist_m.max():.1f}"
    )
    if n_matched < 0.9 * n_total:
        print(
            "    ^ match rate looks low -- try a larger --coord-tolerance-m, "
            "or double check negative_points_new.csv is really the source "
            "pool these negative crops were drawn from."
        )

    return unique_points


# ---------------------------------------------------------------------------
# Candidate generation + matching
# ---------------------------------------------------------------------------

def build_candidate_edges(value_df, negative_df, max_km, lithology_col="xx"):
    neg_coords_rad = np.radians(negative_df[["center_lat", "center_lon"]].to_numpy())
    tree = BallTree(neg_coords_rad, metric="haversine")

    max_rad = max_km / EARTH_RADIUS_KM
    val_coords_rad = np.radians(value_df[["center_lat", "center_lon"]].to_numpy())

    neighbor_idx_lists = tree.query_radius(val_coords_rad, r=max_rad)

    val_litho = value_df[lithology_col].to_numpy()
    neg_litho = negative_df[lithology_col].to_numpy()
    val_lat = value_df["center_lat"].to_numpy()
    val_lon = value_df["center_lon"].to_numpy()
    neg_lat = negative_df["center_lat"].to_numpy()
    neg_lon = negative_df["center_lon"].to_numpy()

    edges = []
    for v_i, neighbor_idxs in enumerate(neighbor_idx_lists):
        v_litho = val_litho[v_i]
        if pd.isna(v_litho) or len(neighbor_idxs) == 0:
            continue
        same_litho = neighbor_idxs[neg_litho[neighbor_idxs] == v_litho]
        if len(same_litho) == 0:
            continue
        dists = haversine_km(val_lat[v_i], val_lon[v_i], neg_lat[same_litho], neg_lon[same_litho])
        for n_i, d_km in zip(same_litho, dists):
            edges.append((v_i, int(n_i), float(d_km)))

    return edges


def maximum_cardinality_match(edges, n_value, n_negative):
    G = nx.Graph()
    G.add_nodes_from((f"v{i}" for i in range(n_value)), bipartite=0)
    G.add_nodes_from((f"n{i}" for i in range(n_negative)), bipartite=1)
    G.add_edges_from((f"v{v}", f"n{n}") for v, n, _ in edges)

    matching = nx.algorithms.bipartite.maximum_matching(
        G, top_nodes=[f"v{i}" for i in range(n_value)]
    )

    pairs = []
    for k, v in matching.items():
        if k.startswith("v"):
            pairs.append((int(k[1:]), int(v[1:])))
    return pairs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--value-metadata", default="processed_inSAR_value_metadata_deduped_full.csv")
    parser.add_argument("--negative-metadata", default="processed_inSAR_negative_metadata_deduped.csv")
    parser.add_argument("--value-geo", default="../../../new_landsat_data/strong_positives_geo.csv")
    parser.add_argument("--negative-geo", default="../../../new_landsat_data/negative_points_new.csv")
    parser.add_argument(
        "--coord-tolerance-m", type=float, default=250.0,
        help="Max distance (meters) between a negative_metadata location and its "
             "nearest point in negative_geo for the coordinate join to count as a match.",
    )
    parser.add_argument("--max-km", type=float, default=500.0)
    parser.add_argument(
        "--target-total", type=int, default=5000,
        help="If the natural (one-crop-per-point) match count exceeds this, "
             "randomly subsample matched pairs down to it.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="lithology_matched_output")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Loading and joining lithology data")
    print("=" * 60)
    value_df = load_value_points(args.value_metadata, args.value_geo)
    negative_df = load_negative_points(
        args.negative_metadata, args.negative_geo, args.coord_tolerance_m
    )

    value_df = value_df.dropna(subset=["xx"]).reset_index(drop=True)
    negative_df = negative_df.dropna(subset=["xx"]).reset_index(drop=True)

    print(f"\nUsable value locations (lithology known):    {len(value_df)}")
    print(f"Usable negative locations (lithology known): {len(negative_df)}")

    print("\n" + "=" * 60)
    print(f"Finding candidates: same lithology code, <= {args.max_km:.0f} km")
    print("=" * 60)
    edges = build_candidate_edges(value_df, negative_df, args.max_km)
    print(f"Candidate edges: {len(edges)}")

    n_value_with_candidate = len(set(e[0] for e in edges))
    print(
        f"Value locations with >= 1 eligible negative: "
        f"{n_value_with_candidate} / {len(value_df)} "
        f"({100 * n_value_with_candidate / max(len(value_df), 1):.1f}%)"
    )

    print("\n" + "=" * 60)
    print("Solving maximum-cardinality bipartite matching")
    print("=" * 60)
    pairs = maximum_cardinality_match(edges, len(value_df), len(negative_df))
    print(f"Matched pairs: {len(pairs)}")

    edge_lookup = {(v, n): d for v, n, d in edges}
    rows = []
    for v_i, n_i in pairs:
        rows.append({
            "value_point_id": value_df.iloc[v_i]["point_id"],
            "negative_point_id": negative_df.iloc[n_i]["point_id"],
            "lithology_code": value_df.iloc[v_i]["xx"],
            "distance_km": edge_lookup[(v_i, n_i)],
            "value_sample_nums": value_df.iloc[v_i]["sample_nums"],
            "negative_sample_nums": negative_df.iloc[n_i]["sample_nums"],
        })
    matched_df = pd.DataFrame(rows)

    value_samples_matched = sum(len(s) for s in matched_df["value_sample_nums"])
    negative_samples_matched = sum(len(s) for s in matched_df["negative_sample_nums"])
    one_per_point_total = 2 * len(matched_df)

    print("\n" + "=" * 60)
    print("Resulting dataset size")
    print("=" * 60)
    print(f"Matched value/negative location pairs        : {len(matched_df)}")
    print(f"InSAR crops if keeping ALL samples/point (value)   : {value_samples_matched}")
    print(f"InSAR crops if keeping ALL samples/point (negative): {negative_samples_matched}")
    print(f"  -> total keeping every crop per matched point    : {value_samples_matched + negative_samples_matched}")
    print(f"Total keeping exactly 1 crop per matched point (balanced): {one_per_point_total}")

    if one_per_point_total > args.target_total:
        target_pairs = args.target_total // 2
        matched_df = matched_df.sample(n=target_pairs, random_state=args.seed).reset_index(drop=True)
        print(
            f"\n-> Subsampled to {target_pairs} pairs "
            f"({2 * target_pairs} samples, one crop/point) to hit --target-total={args.target_total}."
        )
    elif one_per_point_total < args.target_total:
        print(
            f"\nWARNING: natural match count ({one_per_point_total} samples, one crop/point) "
            f"is BELOW your target of {args.target_total}.\n"
            "Options: relax --max-km, match on a coarser lithology grouping than the "
            "raw 'xx'/'layer' code, or accept the smaller, confound-controlled dataset."
        )
    else:
        print(f"\nNatural match count already equals --target-total={args.target_total}.")

    matched_df.to_csv(out_dir / "matched_pairs.csv", index=False)

    matched_value_ids = set(matched_df["value_point_id"])
    matched_negative_ids = set(matched_df["negative_point_id"])
    unmatched_value = value_df[~value_df["point_id"].isin(matched_value_ids)]
    unmatched_negative = negative_df[~negative_df["point_id"].isin(matched_negative_ids)]

    unmatched_value.to_csv(out_dir / "unmatched_value_points.csv", index=False)
    unmatched_negative.to_csv(out_dir / "unmatched_negative_points.csv", index=False)

    print(f"\nWrote {out_dir/'matched_pairs.csv'} ({len(matched_df)} rows)")
    print(f"Wrote {out_dir/'unmatched_value_points.csv'} ({len(unmatched_value)} rows)")
    print(f"Wrote {out_dir/'unmatched_negative_points.csv'} ({len(unmatched_negative)} rows)")


if __name__ == "__main__":
    main()
