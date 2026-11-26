"""
landsat_dataset_audit_and_retrieval.py

Symmetric Landsat 8 C2 L2 audit + retrieval pipeline for the mining project.

Purpose
-------
1. Audit the EXISTING VALUE/NEGATIVE per-sample CSVs and optional retrieval
   metadata against each other.
2. Audit candidate point metadata for geographic/lithology imbalance.
3. Query Earth Engine for the SAME Landsat retrieval procedure for both
   classes and record enough metadata to diagnose:
       - acquisition-date / seasonality confounds
       - cloud-cover / QA differences
       - valid-pixel differences
       - ratio-mask differences
       - extreme-ratio behavior
       - NDVI / water / cropland differences
       - scene-selection differences
       - geography / latitude / longitude differences
       - lithology imbalance when lithology columns are supplied
4. Optionally retrieve a NEW, strictly symmetric dataset for VALUE and
   NEGATIVE points.

IMPORTANT
---------
No script can make a scientific dataset "100% reliable." This script is
deliberately fail-closed: it refuses to save a sample when required
metadata are unavailable or the final quality rules fail.

The critical design choice is that VALUE and NEGATIVE use the EXACT SAME
retrieval/masking/ratio rules. There is no negative-only cropland, NDVI, or
water filter. Those variables are measured and reported for BOTH classes
so their confounding can be tested rather than baked into the labels.

Input point CSVs
----------------
A point CSV must contain either:
    WKT                  e.g. POINT (-71.1 38.2)
or:
    longitude, latitude
or:
    lon, lat

Any other columns are preserved in the point metadata output. In
particular, a lithology column such as "lithology" / "GLiM" / "geology"
can be carried through automatically.

Existing per-sample feature CSVs
---------------------------------
The files produced by analyze_landsat_dataset.py have:
    filename,height,width,valid_fraction,
    ch0_mean,ch0_std,ch0_min,ch0_max,ch0_valid_frac,...
They do NOT contain acquisition date, cloud cover, coordinates, or
lithology. Therefore they cannot by themselves prove retrieval symmetry.
Pass the original success CSVs / point metadata as well when available.

Recommended workflow
--------------------
AUDIT ONLY:
    python landsat_dataset_audit_and_retrieval.py audit --value-features ../test4/value_per_sample_features.csv --negative-features ../test4/negative_per_sample_features.csv --value-success ../value_success_nw.csv --negative-success ../negative_success_nwf.csv --value-points ../strong_positives_geo.csv --negative-points ../negative_points_new.csv --output audit

NEW RETRIEVAL:
python landsat_dataset_audit_and_retrieval.py retrieve \
    --value-points ../strong_positives_geo.csv \
    --negative-points ../surrounding_negatives_geo_v2.csv \
    --value-dir value_landsat_clean \
    --negative-dir negative_landsat_clean \
    --value-metadata value_landsat_clean_metadata.csv \
    --negative-metadata negative_landsat_clean_metadata.csv \
    --output audit_new \
    --start-date 2025-01-01 \
    --end-date 2026-01-01

Dependencies:
    earthengine-api, numpy, pandas

"""
import ee
import argparse
import hashlib
import math
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


# ======================================================================
# IMMUTABLE PIPELINE CONFIGURATION
# ======================================================================

COLLECTION_ID = "LANDSAT/LC08/C02/T1_L2"

CROP_SIZE_M = 4000
SCALE_M = 30

# Required final fraction of pixels for a sample to be saved.
MIN_FINAL_VALID_FRACTION = 0.80

# Scene candidates must satisfy this scene-level cloud-cover property.
MAX_SCENE_CLOUD_COVER = 15.0

# Number of candidate scenes inspected before selection.
MAX_CANDIDATE_SCENES = 20

# Ratio denominator floor.
REFLECTANCE_FLOOR = 0.01

# Ratios above this are discarded rather than allowed to dominate the
# sample statistics.
RATIO_MAX = 20.0

# The retrieval is deliberately symmetric: NO class-specific filters.
USE_CROPLAND_FILTER_FOR_LABELING = False
USE_NDVI_FILTER_FOR_LABELING = False
USE_WATER_FILTER_FOR_LABELING = False

# Diagnostic environmental measurements. These are measured for both
# classes but NEVER used to reject a point.
NDVI_WATER_WINDOW_DAYS = 30

# Same date window for both classes.
DEFAULT_START_DATE = "2025-01-01"
DEFAULT_END_DATE = "2026-01-01"

# For new retrieval, use a deterministic scene ranking:
# 1) smallest distance from target date
# 2) lowest scene cloud cover
#
# The target date is the midpoint of the common requested interval.
# This avoids the previous "lowest cloud anywhere in a year" behavior.
SCENE_SELECTION = "closest_date_then_cloud"

CHANNEL_NAMES = [
    "B4_B2_iron_oxides",
    "B6_B7_clay",
    "B6_B5_ferrous",
]


# ======================================================================
# GEOMETRY / POINT HELPERS
# ======================================================================

def get_bbox(center_lon, center_lat, crop_size_m=CROP_SIZE_M):
    """Return an approximately square geographic bounding box."""
    half_km = (crop_size_m / 1000.0) / 2.0
    lat_buffer = half_km / 111.0

    cos_lat = math.cos(math.radians(center_lat))
    if abs(cos_lat) < 1e-6:
        raise ValueError("Point is too close to a pole for longitude conversion.")

    lon_buffer = half_km / (111.0 * cos_lat)

    return (
        center_lon - lon_buffer,
        center_lat - lat_buffer,
        center_lon + lon_buffer,
        center_lat + lat_buffer,
    )


def parse_wkt_point(value):
    m = re.match(
        r"^\s*POINT\s*\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\)\s*$",
        str(value),
        flags=re.IGNORECASE,
    )
    if not m:
        raise ValueError(f"Could not parse WKT POINT: {value!r}")
    return float(m.group(1)), float(m.group(2))


def load_points(path):
    """
    Load points and preserve all source metadata.

    Supported coordinate columns:
        WKT
        longitude + latitude
        lon + lat
    """
    df = pd.read_csv(path)

    cols_lower = {c.lower(): c for c in df.columns}

    if "wkt" in cols_lower:
        lon_lat = df[cols_lower["wkt"]].apply(parse_wkt_point)
        df["_lon"] = [x[0] for x in lon_lat]
        df["_lat"] = [x[1] for x in lon_lat]
    else:
        lon_name = None
        lat_name = None

        for candidate in ["longitude", "lon", "x"]:
            if candidate in cols_lower:
                lon_name = cols_lower[candidate]
                break

        for candidate in ["latitude", "lat", "y"]:
            if candidate in cols_lower:
                lat_name = cols_lower[candidate]
                break

        if lon_name is None or lat_name is None:
            raise ValueError(
                f"{path}: need WKT or longitude/latitude or lon/lat columns. "
                f"Found columns: {list(df.columns)}"
            )

        df["_lon"] = pd.to_numeric(df[lon_name], errors="coerce")
        df["_lat"] = pd.to_numeric(df[lat_name], errors="coerce")

    if df[["_lon", "_lat"]].isna().any().any():
        raise ValueError(f"{path}: one or more points have invalid coordinates.")

    if ((df["_lon"] < -180) | (df["_lon"] > 180)).any():
        raise ValueError(f"{path}: longitude outside [-180, 180].")

    if ((df["_lat"] < -90) | (df["_lat"] > 90)).any():
        raise ValueError(f"{path}: latitude outside [-90, 90].")

    return df.reset_index(drop=True)


# ======================================================================
# EARTH ENGINE MASK / REFLECTANCE
# ======================================================================

def qa_mask(image):
    """
    Common mask used identically for VALUE and NEGATIVE.

    Landsat 8 QA_PIXEL:
        bit 0 fill
        bit 1 dilated cloud
        bit 2 cirrus
        bit 3 cloud
        bit 4 cloud shadow
        bit 5 snow

    QA_RADSAT:
        B2 bit 1
        B4 bit 3
        B5 bit 4
        B6 bit 5
        B7 bit 6
    """
    qa = image.select("QA_PIXEL")
    radsat = image.select("QA_RADSAT")

    qa_good = (
        qa.bitwiseAnd(1 << 0).eq(0)
        .And(qa.bitwiseAnd(1 << 1).eq(0))
        .And(qa.bitwiseAnd(1 << 2).eq(0))
        .And(qa.bitwiseAnd(1 << 3).eq(0))
        .And(qa.bitwiseAnd(1 << 4).eq(0))
        .And(qa.bitwiseAnd(1 << 5).eq(0))
    )

    sat_good = (
        radsat.bitwiseAnd(1 << 1).eq(0)
        .And(radsat.bitwiseAnd(1 << 3).eq(0))
        .And(radsat.bitwiseAnd(1 << 4).eq(0))
        .And(radsat.bitwiseAnd(1 << 5).eq(0))
        .And(radsat.bitwiseAnd(1 << 6).eq(0))
    )

    return qa_good.And(sat_good)


def reflectance(image, band):
    return image.select(band).multiply(0.0000275).add(-0.2)


def ratio_image(image):
    b2 = reflectance(image, "SR_B2")
    b4 = reflectance(image, "SR_B4")
    b5 = reflectance(image, "SR_B5")
    b6 = reflectance(image, "SR_B6")
    b7 = reflectance(image, "SR_B7")

    denominator_valid = (
        b2.gt(REFLECTANCE_FLOOR)
        .And(b4.gt(REFLECTANCE_FLOOR))
        .And(b5.gt(REFLECTANCE_FLOOR))
        .And(b6.gt(REFLECTANCE_FLOOR))
        .And(b7.gt(REFLECTANCE_FLOOR))
    )

    iron = b4.divide(b2)
    clay = b6.divide(b7)
    ferrous = b6.divide(b5)

    ratio_range_valid = (
        iron.lte(RATIO_MAX)
        .And(clay.lte(RATIO_MAX))
        .And(ferrous.lte(RATIO_MAX))
    )

    valid = qa_mask(image).And(denominator_valid).And(ratio_range_valid)

    return (
        ee.Image.cat([
            iron.rename(CHANNEL_NAMES[0]),
            clay.rename(CHANNEL_NAMES[1]),
            ferrous.rename(CHANNEL_NAMES[2]),
        ])
        .updateMask(valid)
    )


def raw_reflectance_stats(image, roi):
    """Get raw band statistics needed to detect retrieval/preprocessing bugs."""
    bands = ee.Image.cat([
        reflectance(image, "SR_B2").rename("B2"),
        reflectance(image, "SR_B4").rename("B4"),
        reflectance(image, "SR_B5").rename("B5"),
        reflectance(image, "SR_B6").rename("B6"),
        reflectance(image, "SR_B7").rename("B7"),
    ])

    stats = bands.reduceRegion(
        reducer=(
            ee.Reducer.mean()
            .combine(ee.Reducer.stdDev(), sharedInputs=True)
            .combine(ee.Reducer.minMax(), sharedInputs=True)
        ),
        geometry=roi,
        scale=SCALE_M,
        maxPixels=1e9,
        bestEffort=True,
    ).getInfo()

    return stats or {}


# ======================================================================
# ENVIRONMENTAL DIAGNOSTICS — NEVER CLASS-SPECIFIC
# ======================================================================

def environmental_stats(roi, start_date, end_date):
    """
    Measure NDVI, NDWI-water fraction, and WorldCover cropland fraction.

    These are diagnostics only. They are NOT used to define VALUE or
    NEGATIVE in the new dataset.
    """
    d1 = ee.Date(start_date).advance(-NDVI_WATER_WINDOW_DAYS, "day")
    d2 = ee.Date(end_date).advance(NDVI_WATER_WINDOW_DAYS, "day")

    collection = (
        ee.ImageCollection(COLLECTION_ID)
        .filterBounds(roi)
        .filterDate(d1, d2)
        .filter(ee.Filter.lt("CLOUD_COVER", 30))
        .map(lambda img: img.updateMask(qa_mask(img)))
    )

    def indices(img):
        b3 = reflectance(img, "SR_B3")
        b4 = reflectance(img, "SR_B4")
        b5 = reflectance(img, "SR_B5")

        ndvi_den = b5.add(b4)
        ndwi_den = b3.add(b5)

        valid = ndvi_den.abs().gt(0.01).And(ndwi_den.abs().gt(0.01))

        ndvi = b5.subtract(b4).divide(ndvi_den).rename("NDVI")
        ndwi = b3.subtract(b5).divide(ndwi_den).rename("NDWI")

        return ee.Image.cat([ndvi, ndwi]).updateMask(valid)

    composite = collection.map(indices).median()

    ndvi = composite.select("NDVI")
    ndwi = composite.select("NDWI")

    water = ndwi.gt(0.30).rename("water")

    idx_stats = ee.Image.cat([ndvi, water]).reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=roi,
        scale=SCALE_M,
        maxPixels=1e9,
        bestEffort=True,
    ).getInfo() or {}

    # WorldCover is static and therefore appropriate as a diagnostic.
    worldcover = ee.ImageCollection("ESA/WorldCover/v200").first()
    crop = worldcover.select("Map").eq(40)

    crop_fraction = crop.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=roi,
        scale=10,
        maxPixels=1e9,
        bestEffort=True,
    ).getInfo() or {}

    return {
        "ndvi_mean": idx_stats.get("NDVI"),
        "water_fraction": idx_stats.get("water"),
        "cropland_fraction": crop_fraction.get("Map"),
    }


# ======================================================================
# SCENE DISCOVERY / SELECTION
# ======================================================================

def _target_date(start_date, end_date):
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    return start + (end - start) / 2


def _date_distance_days(date_string, target):
    return abs((pd.Timestamp(date_string) - target).total_seconds()) / 86400.0


def discover_scenes(roi, start_date, end_date):
    """
    Return candidate scene metadata.

    Unlike the old pipeline, this does not silently choose the lowest
    cloud-cover scene anywhere in a year. All candidate metadata are
    returned so the choice is auditable.
    """
    collection = (
        ee.ImageCollection(COLLECTION_ID)
        .filterBounds(roi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUD_COVER", MAX_SCENE_CLOUD_COVER))
        .sort("CLOUD_COVER")
        .limit(MAX_CANDIDATE_SCENES)
    )

    info = collection.toList(MAX_CANDIDATE_SCENES).map(
        lambda img: ee.Image(img).toDictionary([
            "LANDSAT_PRODUCT_ID",
            "LANDSAT_SCENE_ID",
            "DATE_ACQUIRED",
            "CLOUD_COVER",
            "WRS_PATH",
            "WRS_ROW",
            "system:index",
        ])
    ).getInfo()

    return info or []


def scene_valid_fraction(image, roi):
    return image.updateMask(qa_mask(image)).mask().reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=roi,
        scale=SCALE_M,
        maxPixels=1e9,
        bestEffort=True,
    ).getInfo()


def select_scene(scenes, start_date, end_date):
    if not scenes:
        return None

    target = _target_date(start_date, end_date)

    clean = []
    for s in scenes:
        if not s.get("DATE_ACQUIRED"):
            continue
        try:
            date_dist = _date_distance_days(s["DATE_ACQUIRED"], target)
        except Exception:
            continue

        cloud = float(s.get("CLOUD_COVER", 999.0))
        clean.append((date_dist, cloud, s))

    if not clean:
        return None

    # Same ranking for both labels.
    clean.sort(key=lambda x: (x[0], x[1]))

    return clean[0][2]


# ======================================================================
# SAMPLE RETRIEVAL
# ======================================================================

def retrieve_one(point_row, label, start_date, end_date, threshold,
                  output_dir=None, sample_index=None):
    lon = float(point_row["_lon"])
    lat = float(point_row["_lat"])

    min_lon, min_lat, max_lon, max_lat = get_bbox(lon, lat)
    roi = ee.Geometry.Rectangle([min_lon, min_lat, max_lon, max_lat])

    scenes = discover_scenes(roi, start_date, end_date)

    if not scenes:
        return {
            "label": label,
            "status": "REJECT",
            "reject_reason": "no_candidate_scene",
            "center_lon": lon,
            "center_lat": lat,
            "sample_index": sample_index,
            "n_candidate_scenes": 0,
        }

    selected_meta = select_scene(scenes, start_date, end_date)

    if selected_meta is None:
        return {
            "label": label,
            "status": "REJECT",
            "reject_reason": "no_selectable_scene",
            "center_lon": lon,
            "center_lat": lat,
            "sample_index": sample_index,
            "n_candidate_scenes": len(scenes),
        }

    product_id = selected_meta.get("LANDSAT_PRODUCT_ID")
    scene_id = selected_meta.get("LANDSAT_SCENE_ID")

    # Re-fetch exact scene by product/scene identifier where possible.
    if product_id:
        selected = (
            ee.ImageCollection(COLLECTION_ID)
            .filter(ee.Filter.eq("LANDSAT_PRODUCT_ID", product_id))
            .first()
        )
    else:
        selected = (
            ee.ImageCollection(COLLECTION_ID)
            .filter(ee.Filter.eq("system:index", selected_meta["system:index"]))
            .first()
        )

    if selected is None:
        return {
            "label": label,
            "status": "REJECT",
            "reject_reason": "selected_scene_not_retrievable",
            "center_lon": lon,
            "center_lat": lat,
            "sample_index": sample_index,
        }

    # ------------------------------------------------------------------
    # Calculate the EXACT final mask used to save the three channels.
    # ------------------------------------------------------------------
    ratios = ratio_image(selected)
    final_mask = ratios.mask().reduce(ee.Reducer.min()).rename("final_valid")

    mask_info = final_mask.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=roi,
        scale=SCALE_M,
        maxPixels=1e9,
        bestEffort=True,
    ).getInfo() or {}

    final_valid_fraction = mask_info.get("final_valid")

    if final_valid_fraction is None:
        return {
            "label": label,
            "status": "REJECT",
            "reject_reason": "no_final_mask_pixels",
            "center_lon": lon,
            "center_lat": lat,
            "sample_index": sample_index,
            "scene_id": scene_id,
        }

    final_valid_fraction = float(final_valid_fraction)

    if final_valid_fraction < threshold:
        return {
            "label": label,
            "status": "REJECT",
            "reject_reason": "final_valid_fraction_below_threshold",
            "center_lon": lon,
            "center_lat": lat,
            "sample_index": sample_index,
            "scene_id": scene_id,
            "date_acquired": selected_meta.get("DATE_ACQUIRED"),
            "cloud_cover": selected_meta.get("CLOUD_COVER"),
            "final_valid_fraction": final_valid_fraction,
        }

    # QA-only fraction and raw reflectance diagnostics.
    qa_fraction_info = qa_mask(selected).reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=roi,
        scale=SCALE_M,
        maxPixels=1e9,
        bestEffort=True,
    ).getInfo() or {}

    qa_valid_fraction = qa_fraction_info.get("constant")

    if qa_valid_fraction is None:
        # Image mask bands sometimes come back under a generated name.
        qa_valid_fraction = next(iter(qa_fraction_info.values()), None)

    raw_stats = raw_reflectance_stats(selected, roi)

    env = environmental_stats(roi, start_date, end_date)

    # ------------------------------------------------------------------
    # Retrieve exact final array.
    # ------------------------------------------------------------------
    stacked = ratios.updateMask(final_mask).unmask(-9999)

    stacked_clipped = stacked.clip(roi)

    pixels = ee.data.computePixels({
        "expression": stacked_clipped,
        "fileFormat": "NUMPY_NDARRAY",
    })

    arr = np.stack([
        pixels[CHANNEL_NAMES[0]],
        pixels[CHANNEL_NAMES[1]],
        pixels[CHANNEL_NAMES[2]],
    ], axis=0).astype(np.float32)

    arr = np.where(arr == -9999, np.nan, arr)

    actual_valid = np.all(np.isfinite(arr), axis=0)
    actual_fraction = float(actual_valid.mean())

    # Fail closed if EE's regional fraction and actual downloaded array
    # disagree materially.
    if abs(actual_fraction - final_valid_fraction) > 0.02:
        return {
            "label": label,
            "status": "REJECT",
            "reject_reason": "mask_fraction_download_mismatch",
            "center_lon": lon,
            "center_lat": lat,
            "sample_index": sample_index,
            "scene_id": scene_id,
            "final_valid_fraction": final_valid_fraction,
            "download_valid_fraction": actual_fraction,
        }

    # Explicit post-download sanity checks.
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        raise RuntimeError("Downloaded sample contains no finite pixels.")

    if np.any(finite <= 0):
        raise RuntimeError("Non-positive ratio leaked through final mask.")

    if np.any(finite > RATIO_MAX + 1e-5):
        raise RuntimeError("Ratio above configured maximum leaked through mask.")

    # Sample-level summary values are recorded here so they can be
    # compared directly with analyze_landsat_dataset.py.
    row = {
        "label": label,
        "status": "ACCEPT",
        "reject_reason": "",
        "sample_index": sample_index,
        "center_lon": lon,
        "center_lat": lat,
        "roi_min_lon": min_lon,
        "roi_min_lat": min_lat,
        "roi_max_lon": max_lon,
        "roi_max_lat": max_lat,
        "roi_width_km": (max_lon - min_lon) * 111.0 * math.cos(math.radians(lat)),
        "roi_height_km": (max_lat - min_lat) * 111.0,
        "scene_id": scene_id,
        "product_id": product_id,
        "date_acquired": selected_meta.get("DATE_ACQUIRED"),
        "cloud_cover": selected_meta.get("CLOUD_COVER"),
        "wrs_path": selected_meta.get("WRS_PATH"),
        "wrs_row": selected_meta.get("WRS_ROW"),
        "n_candidate_scenes": len(scenes),
        "selection_rule": SCENE_SELECTION,
        "target_date": str(_target_date(start_date, end_date).date()),
        "qa_valid_fraction": qa_valid_fraction,
        "final_valid_fraction": final_valid_fraction,
        "download_valid_fraction": actual_fraction,
        "ndvi_mean": env["ndvi_mean"],
        "water_fraction": env["water_fraction"],
        "cropland_fraction": env["cropland_fraction"],
        "retrieval_collection": COLLECTION_ID,
        "scale_m": SCALE_M,
        "crop_size_m": CROP_SIZE_M,
        "reflectance_scale": 0.0000275,
        "reflectance_offset": -0.2,
        "reflectance_floor": REFLECTANCE_FLOOR,
        "ratio_max": RATIO_MAX,
        "pipeline_version": "symmetric_v1",
    }

    for c, name in enumerate(CHANNEL_NAMES):
        vals = arr[c][np.isfinite(arr[c])]
        row[f"{name}_mean"] = float(vals.mean())
        row[f"{name}_std"] = float(vals.std())
        row[f"{name}_min"] = float(vals.min())
        row[f"{name}_max"] = float(vals.max())
        row[f"{name}_valid_frac"] = float(np.isfinite(arr[c]).mean())
        row[f"{name}_extreme_gt10_count"] = int((vals > 10).sum())

    # Attach original point metadata with a prefix to avoid collisions.
    for col, value in point_row.items():
        if col not in {"_lon", "_lat"}:
            row[f"point_{col}"] = value

    if output_dir is not None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        fname = f"sample_{int(sample_index)}.npy"
        np.save(Path(output_dir) / fname, arr)

        row["landsat_file"] = fname

    return row


# ======================================================================
# EXISTING DATA AUDIT
# ======================================================================

def infer_sample_id(filename):
    if pd.isna(filename):
        return None
    m = re.search(r"sample_(\d+)\.npy", str(filename))
    return int(m.group(1)) if m else None


def load_features(path, label):
    df = pd.read_csv(path)
    df["label"] = label
    df["sample_id_inferred"] = df["filename"].apply(infer_sample_id)
    return df


def join_optional_metadata(features, metadata_path):
    if metadata_path is None:
        return features

    meta = pd.read_csv(metadata_path)

    # Normalize common sample-number names.
    possible = [
        "sample_num", "sample", "sample_index", "index"
    ]

    key = next((c for c in possible if c in meta.columns), None)

    if key is None:
        # Try filename.
        if "landsat_file" in meta.columns:
            meta["_join_filename"] = meta["landsat_file"].astype(str)
            features["_join_filename"] = features["filename"].astype(str)
            return features.merge(
                meta.drop_duplicates("_join_filename"),
                on="_join_filename",
                how="left",
                suffixes=("", "_meta"),
            ).drop(columns=["_join_filename"])
        return features

    meta = meta.copy()
    meta["_join_sample_id"] = pd.to_numeric(meta[key], errors="coerce")
    features["_join_sample_id"] = features["sample_id_inferred"]

    return (
        features.merge(
            meta.drop_duplicates("_join_sample_id"),
            on="_join_sample_id",
            how="left",
            suffixes=("", "_meta"),
        )
        .drop(columns=["_join_sample_id"])
    )


def statistical_audit(df):
    """
    Compute robust class comparisons from an audit table.

    This is intentionally descriptive. It does not claim that a
    statistically significant difference is geological signal.
    """
    from scipy.stats import mannwhitneyu

    value = df[df["label"] == "VALUE"]
    neg = df[df["label"] == "NEGATIVE"]

    candidates = [
        "center_lat",
        "center_lon",
        "cloud_cover",
        "qa_valid_fraction",
        "final_valid_fraction",
        "ndvi_mean",
        "water_fraction",
        "cropland_fraction",
        "B4_B2_iron_oxides_mean",
        "B6_B7_clay_mean",
        "B6_B5_ferrous_mean",
        "B4_B2_iron_oxides_std",
        "B6_B7_clay_std",
        "B6_B5_ferrous_std",
    ]

    rows = []

    for col in candidates:
        if col not in df.columns:
            continue

        x = pd.to_numeric(value[col], errors="coerce").dropna().to_numpy()
        y = pd.to_numeric(neg[col], errors="coerce").dropna().to_numpy()

        if len(x) < 3 or len(y) < 3:
            continue

        stat, p = mannwhitneyu(x, y, alternative="two-sided")

        pooled = np.concatenate([x, y])
        q1, q3 = np.percentile(pooled, [25, 75])
        pooled_iqr = q3 - q1
        effect = (
            (np.median(x) - np.median(y)) / pooled_iqr
            if pooled_iqr > 0 else np.nan
        )

        rows.append({
            "feature": col,
            "value_n": len(x),
            "negative_n": len(y),
            "value_median": np.median(x),
            "negative_median": np.median(y),
            "median_difference_value_minus_negative": np.median(x) - np.median(y),
            "mann_whitney_p": p,
            "robust_effect_iqr": effect,
        })

    return pd.DataFrame(rows)


def audit_existing(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    value = load_features(args.value_features, "VALUE")
    negative = load_features(args.negative_features, "NEGATIVE")

    value = join_optional_metadata(value, args.value_success)
    negative = join_optional_metadata(negative, args.negative_success)

    combined = pd.concat([value, negative], ignore_index=True)

    combined.to_csv(out / "existing_combined_features.csv", index=False)

    # Existing files have only image statistics unless success metadata
    # are supplied. Explicitly report missing audit dimensions.
    required_audit_columns = [
        "center_lon",
        "center_lat",
        "date_acquired",
        "cloud_cover",
        "qa_valid_fraction",
        "final_valid_fraction",
        "ndvi_mean",
        "water_fraction",
        "cropland_fraction",
    ]

    availability = []
    for c in required_audit_columns:
        availability.append({
            "field": c,
            "present": c in combined.columns,
            "value_nonnull": int(combined[c].notna().sum()) if c in combined else 0,
            "negative_nonnull": int(
                combined.loc[combined["label"] == "NEGATIVE", c].notna().sum()
            ) if c in combined else 0,
        })

    pd.DataFrame(availability).to_csv(
        out / "existing_audit_field_availability.csv", index=False
    )

    # Existing feature comparisons.
    stats = statistical_audit(combined)
    stats.to_csv(out / "existing_statistical_audit.csv", index=False)

    # Detect duplicate and cross-class filename/sample IDs.
    dup = combined["filename"].value_counts()
    duplicate_rows = combined[combined["filename"].isin(dup[dup > 1].index)]
    duplicate_rows.to_csv(out / "existing_duplicate_filenames.csv", index=False)

    value_names = set(value["filename"].astype(str))
    neg_names = set(negative["filename"].astype(str))
    cross_names = sorted(value_names & neg_names)

    pd.DataFrame({"cross_class_filename": cross_names}).to_csv(
        out / "existing_cross_class_filenames.csv", index=False
    )

    # Geographic overlap summary if coordinates exist.
    if "center_lat" in combined.columns and "center_lon" in combined.columns:
        combined["center_lat"] = pd.to_numeric(combined["center_lat"], errors="coerce")
        combined["center_lon"] = pd.to_numeric(combined["center_lon"], errors="coerce")

        geo_summary = (
            combined.groupby("label")[["center_lat", "center_lon"]]
            .agg(["count", "median", "mean", "std", "min", "max"])
        )
        geo_summary.to_csv(out / "existing_geographic_summary.csv")

    report = []
    report.append("=" * 80)
    report.append("EXISTING LANDSAT DATASET AUDIT")
    report.append("=" * 80)
    report.append(f"VALUE rows: {len(value)}")
    report.append(f"NEGATIVE rows: {len(negative)}")
    report.append("")
    report.append(
        "Important: the per-sample feature CSVs alone do not contain "
        "coordinates, acquisition dates, cloud cover, or source-scene IDs."
    )
    report.append(
        "Those fields must be recovered from the original success metadata "
        "or re-queried from Earth Engine."
    )
    report.append("")
    report.append("Field availability:")
    for r in availability:
        report.append(
            f"  {r['field']}: present={r['present']} "
            f"value_nonnull={r['value_nonnull']} "
            f"negative_nonnull={r['negative_nonnull']}"
        )
    report.append("")
    report.append(
        f"Cross-class identical filenames: {len(cross_names)}"
    )

    (out / "existing_audit_report.txt").write_text(
        "\n".join(report), encoding="utf-8"
    )

    print("\n".join(report))



# ======================================================================
# GEOGRAPHIC + LITHOLOGIC MATCHING
# ======================================================================

def normalize_lithology(value):
    """Convert detailed VALUE Litho codes / negative layer codes to 2-char groups."""
    if pd.isna(value):
        return None
    x = re.sub(r"[^a-z0-9]", "", str(value).strip().lower())
    return x[:2] if len(x) >= 2 else None


def attach_lithology(df, column):
    if column not in df.columns:
        raise ValueError(f"Missing lithology column {column!r}; columns={list(df.columns)}")
    out = df.copy()
    out["_lithology_group"] = out[column].map(normalize_lithology)
    return out


def deduplicate_points(df):
    out = df.copy()
    out["_dedup_lon"] = out["_lon"].round(5)
    out["_dedup_lat"] = out["_lat"].round(5)
    dup = out.duplicated(["_dedup_lon", "_dedup_lat"], keep="first")
    return out.loc[~dup].copy().reset_index(drop=True), out.loc[dup].copy()


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2-lat1)
    dl = np.radians(lon2-lon1)
    a = np.sin(dp/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    return 2*r*np.arcsin(np.sqrt(a))


def match_value_to_negative(value, negative, max_km):
    """One-to-one nearest-neighbor matching constrained to identical 2-char lithology."""
    value=value.copy(); negative=negative.copy()
    value["_source_index"]=value.index
    negative["_source_index"]=negative.index
    trees={}
    for lith,g in negative.groupby("_lithology_group"):
        if pd.isna(lith): continue
        trees[lith]=(cKDTree(np.radians(g[["_lat","_lon"]].to_numpy(float))), g.index.to_numpy())

    # Match VALUE points with fewest eligible candidates first.
    order=[]
    radius=max_km/6371.0088
    for vi,v in value.iterrows():
        lith=v["_lithology_group"]
        count=0; nearest=np.inf
        if lith in trees:
            tree,idxs=trees[lith]
            for pos in tree.query_ball_point(np.radians([v["_lat"],v["_lon"]]),radius):
                ni=int(idxs[pos]); n=negative.loc[ni]
                d=float(haversine_km(v["_lat"],v["_lon"],n["_lat"],n["_lon"]))
                if d<=max_km: count+=1; nearest=min(nearest,d)
        order.append((count,nearest,vi))
    order.sort(key=lambda x:(x[0],x[1],x[2]))

    used=set(); rows=[]
    for _,_,vi in order:
        v=value.loc[vi]; lith=v["_lithology_group"]
        if lith not in trees: continue
        tree,idxs=trees[lith]; cand=[]
        for pos in tree.query_ball_point(np.radians([v["_lat"],v["_lon"]]),radius):
            ni=int(idxs[pos])
            if ni in used: continue
            n=negative.loc[ni]
            d=float(haversine_km(v["_lat"],v["_lon"],n["_lat"],n["_lon"]))
            if d<=max_km: cand.append((d,ni))
        if cand:
            d,ni=min(cand,key=lambda x:(x[0],x[1])); used.add(ni)
            rows.append((vi,ni,lith,d))

    if not rows:
        raise RuntimeError(f"No VALUE->NEGATIVE matches within {max_km} km with matching lithology.")

    pairs=pd.DataFrame(rows,columns=["value_index","negative_index","lithology_group","match_distance_km"])
    pairs.insert(0,"pair_id",np.arange(len(pairs)))
    mv=value.loc[pairs.value_index].copy().reset_index(drop=True)
    mn=negative.loc[pairs.negative_index].copy().reset_index(drop=True)
    mv["pair_id"]=pairs.pair_id.to_numpy(); mn["pair_id"]=pairs.pair_id.to_numpy()
    mv["match_distance_km"]=pairs.match_distance_km.to_numpy(); mn["match_distance_km"]=pairs.match_distance_km.to_numpy()
    mv["matched_negative_source_index"]=pairs.negative_index.to_numpy()
    mn["matched_value_source_index"]=pairs.value_index.to_numpy()
    return mv,mn,pairs


def write_matching_audit(value_points, negative_points, output, max_km):
    output.mkdir(parents=True,exist_ok=True)
    v0,n0=len(value_points),len(negative_points)
    value,vdup=deduplicate_points(value_points); negative,ndup=deduplicate_points(negative_points)
    vdup.to_csv(output/"value_duplicate_points.csv",index=False)
    ndup.to_csv(output/"negative_duplicate_points.csv",index=False)
    pd.DataFrame([
        {"dataset":"VALUE","original":v0,"duplicates_removed":len(vdup),"unique":len(value)},
        {"dataset":"NEGATIVE","original":n0,"duplicates_removed":len(ndup),"unique":len(negative)},
    ]).to_csv(output/"point_deduplication_summary.csv",index=False)
    lith=pd.concat([
        value["_lithology_group"].value_counts().rename("value_count"),
        negative["_lithology_group"].value_counts().rename("negative_count")],axis=1).fillna(0).astype(int)
    lith["negative_minus_value"]=lith.negative_count-lith.value_count
    lith.to_csv(output/"lithology_balance_before_matching.csv")
    mv,mn,pairs=match_value_to_negative(value,negative,max_km)
    mv.to_csv(output/"matched_value_points.csv",index=False)
    mn.to_csv(output/"matched_negative_points.csv",index=False)
    pairs.to_csv(output/"value_negative_match_table.csv",index=False)
    pd.DataFrame({"value_unmatched_source_index":sorted(set(value.index)-set(pairs.value_index))}).to_csv(output/"unmatched_value_points.csv",index=False)
    pd.DataFrame({"negative_unused_source_index":sorted(set(negative.index)-set(pairs.negative_index))}).to_csv(output/"unused_negative_points.csv",index=False)
    checks=pd.DataFrame([
        {"check":"equal_counts","passed":len(mv)==len(mn),"value":len(mv),"negative":len(mn)},
        {"check":"same_lithology_counts","passed":mv._lithology_group.value_counts().sort_index().equals(mn._lithology_group.value_counts().sort_index()),"value":"matched","negative":"matched"},
        {"check":"max_distance","passed":float(pairs.match_distance_km.max())<=max_km,"value":float(pairs.match_distance_km.max()),"negative":max_km},
        {"check":"unique_negative","passed":mn._source_index.nunique()==len(mn),"value":mn._source_index.nunique(),"negative":len(mn)},
    ])
    checks.to_csv(output/"matching_verification.csv",index=False)
    (output/"matching_report.txt").write_text(
        f"Matched pairs: {len(pairs)}\n"
        f"Unmatched VALUE: {v0-len(vdup)-len(pairs)}\n"
        f"Unused NEGATIVE: {len(negative)-len(pairs)}\n"
        f"Median match distance km: {pairs.match_distance_km.median():.3f}\n"
        f"Max match distance km: {pairs.match_distance_km.max():.3f}\n"
        f"Lithology distributions identical: {checks.iloc[1].passed}\n"
        f"Final class counts equal: {checks.iloc[0].passed}\n",encoding="utf-8")
    return mv,mn,pairs

# ======================================================================
# NEW RETRIEVAL
# ======================================================================

def retrieve_new(args):
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    value=attach_lithology(load_points(args.value_points),args.value_lithology_column)
    negative=attach_lithology(load_points(args.negative_points),args.negative_lithology_column)

    # Build the balanced sampling frame BEFORE any Landsat retrieval.
    mv,mn,pairs=write_matching_audit(value,negative,out,args.max_match_km)

    value_dir=Path(args.value_dir); negative_dir=Path(args.negative_dir)
    value_dir.mkdir(parents=True,exist_ok=True); negative_dir.mkdir(parents=True,exist_ok=True)
    results=[]

    for i in range(len(pairs)):
        v=mv.iloc[i].copy(); n=mn.iloc[i].copy()
        if i%10==0: print(f"Retrieving matched pair {i+1}/{len(pairs)}")
        for label,row,folder in [("VALUE",v,value_dir),("NEGATIVE",n,negative_dir)]:
            try:
                result=retrieve_one(row,label,args.start_date,args.end_date,args.threshold,folder,i)
                result["pair_id"]=int(row["pair_id"])
                result["match_distance_km"]=float(row["match_distance_km"])
                result["lithology_group"]=row["_lithology_group"]
            except Exception as e:
                result={"label":label,"pair_id":int(row["pair_id"]),"status":"REJECT","reject_reason":f"exception:{type(e).__name__}:{e}","center_lon":row["_lon"],"center_lat":row["_lat"],"match_distance_km":float(row["match_distance_km"]),"lithology_group":row["_lithology_group"]}

            if result["status"] == "REJECT":
                print(f"  [REJECT] Pair {i+1} ({label}): {result.get('reject_reason')}")
            else:
                print(f"  [SAVED] Pair {i+1} ({label}) saved to disk.")
            results.append(result)

    df=pd.DataFrame(results)
    df.to_csv(out/"retrieval_all_results.csv",index=False)
    df[df.status=="ACCEPT"].to_csv(out/"retrieval_accepted_metadata.csv",index=False)
    df[df.status!="ACCEPT"].to_csv(out/"retrieval_rejected_metadata.csv",index=False)

    # A training pair survives only when BOTH members pass the identical
    # image-quality rules. This prevents class-dependent attrition.
    complete=[]
    for pid,g in df.groupby("pair_id"):
        if set(g.label)=={"VALUE","NEGATIVE"} and len(g[g.status=="ACCEPT"])==2:
            complete.append(pid)
    final=df[(df.status=="ACCEPT") & df.pair_id.isin(complete)].copy()
    final[final.label=="VALUE"].to_csv(out/"FINAL_value_metadata.csv",index=False)
    final[final.label=="NEGATIVE"].to_csv(out/"FINAL_negative_metadata.csv",index=False)

    checks=pd.DataFrame([
        {"check":"equal_final_count","passed":sum(final.label=="VALUE")==sum(final.label=="NEGATIVE"),"value":sum(final.label=="VALUE"),"negative":sum(final.label=="NEGATIVE")},
        {"check":"complete_pairs","passed":len(complete)*2==len(final),"value":len(complete),"negative":len(final)//2},
        {"check":"same_lithology_distribution","passed":final[final.label=="VALUE"].lithology_group.value_counts().sort_index().equals(final[final.label=="NEGATIVE"].lithology_group.value_counts().sort_index()),"value":"matched","negative":"matched"},
    ])
    checks.to_csv(out/"FINAL_DATASET_VERIFICATION.csv",index=False)
    pd.DataFrame({"complete_pair_id":complete}).to_csv(out/"complete_pairs.csv",index=False)

    ready=bool(len(final)>0 and checks.passed.all())
    pd.DataFrame([{"dataset_ready_for_training":ready,"final_pairs":len(complete),"final_value_samples":sum(final.label=="VALUE"),"final_negative_samples":sum(final.label=="NEGATIVE")}]).to_csv(out/"DATASET_READINESS.csv",index=False)
    (out/"FINAL_DATASET_REPORT.txt").write_text(
        "FINAL MATCHED LANDSAT DATASET\n"
        "=============================\n"
        f"Input VALUE points: {len(value)}\n"
        f"Input NEGATIVE points: {len(negative)}\n"
        f"Matched pairs: {len(pairs)}\n"
        f"Complete retrieved pairs: {len(complete)}\n"
        f"Final VALUE samples: {sum(final.label=='VALUE')}\n"
        f"Final NEGATIVE samples: {sum(final.label=='NEGATIVE')}\n"
        f"Maximum match distance: {args.max_match_km} km\n"
        f"Final dataset ready: {ready}\n\n"
        "Every final pair shares the same lithology group and is within the geographic distance limit.\n"
        "Both members use the same Landsat retrieval, masking, ratio, and quality rules.\n"
        "NDVI, water, and cropland are diagnostics only; they are not class-specific rejection filters.\n",
        encoding="utf-8")
    print((out/"FINAL_DATASET_REPORT.txt").read_text(encoding="utf-8"))


# ======================================================================
# CLI
# ======================================================================

def build_parser():
    parser = argparse.ArgumentParser(
        description="Audit and symmetrically retrieve the Landsat mining dataset."
    )

    sub = parser.add_subparsers(dest="command", required=True)

    a = sub.add_parser("audit", help="Audit existing feature/retrieval CSVs.")
    a.add_argument("--value-features", required=False)
    a.add_argument("--negative-features", required=False)
    a.add_argument("--value-success", default=None)
    a.add_argument("--negative-success", default=None)
    a.add_argument("--value-points", required=True)
    a.add_argument("--negative-points", required=True)
    a.add_argument("--value-lithology-column", default="xx")
    a.add_argument("--negative-lithology-column", default="xx")
    a.add_argument("--max-match-km", type=float, default=500.0)
    a.add_argument("--output", default="landsat_existing_audit")

    r = sub.add_parser("retrieve", help="Retrieve a new symmetric dataset.")
    r.add_argument("--value-points", required=True)
    r.add_argument("--negative-points", required=True)
    r.add_argument("--value-lithology-column", default="xx")
    r.add_argument("--negative-lithology-column", default="xx")
    r.add_argument("--max-match-km", type=float, default=500.0)
    r.add_argument("--value-dir", default="value_landsat_clean")
    r.add_argument("--negative-dir", default="negative_landsat_clean")
    r.add_argument("--output", default="landsat_new_audit")
    r.add_argument("--start-date", default=DEFAULT_START_DATE)
    r.add_argument("--end-date", default=DEFAULT_END_DATE)
    r.add_argument("--threshold", type=float, default=MIN_FINAL_VALID_FRACTION)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "audit":
        # Point/lithology audit is the default when feature CSVs are not supplied.
        if args.value_features and args.negative_features:
            audit_existing(args)
        else:
            value = attach_lithology(load_points(args.value_points), args.value_lithology_column)
            negative = attach_lithology(load_points(args.negative_points), args.negative_lithology_column)
            write_matching_audit(value, negative, Path(args.output), args.max_match_km)
        return

    # Authenticate only for EE operations.
    ee.Authenticate()
    project_ID = "minemodel-501523"
    ee.Initialize(project=project_ID)

    # Hard-coded safety assertions. If someone modifies the script to
    # introduce label-specific retrieval behavior, fail immediately.
    assert not USE_CROPLAND_FILTER_FOR_LABELING
    assert not USE_NDVI_FILTER_FOR_LABELING
    assert not USE_WATER_FILTER_FOR_LABELING

    retrieve_new(args)


if __name__ == "__main__":
    main()
