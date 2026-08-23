import json
import os
from pathlib import Path

import asf_search as asf
from shapely.geometry import Point, shape, box
from shapely.ops import transform
from pyproj import CRS, Transformer

# Configuration
INPUT_FILE = "filtered_data_points.json"

CHECKPOINT_FILE = "burst_search_checkpoint.json"
OUTPUT_FILE = "burst_candidates.json"

START_DATE = "2026-01-01T00:00:00Z"
END_DATE = "2026-07-01T23:59:59Z"

MAX_RESULTS = 50

# Your model uses a 4 km x 4 km crop.
CROP_SIZE_KM = 4.0
HALF_CROP_KM = CROP_SIZE_KM / 2.0

# Geometry helpers
def make_local_transformers(lon, lat):
    """
    Create a local azimuthal-equidistant projection(true distances instead of estimates) centered on the point.
    For checking whether a 4x4 km crop fits inside a footprint.
    """

    local_crs = CRS.from_proj4(
        f"+proj=aeqd +lat_0={lat} +lon_0={lon} "
        "+datum=WGS84 +units=m +no_defs"
    )

    to_local = Transformer.from_crs(
        "EPSG:4326",
        local_crs,
        always_xy=True,
    ).transform

    return to_local


def crop_fits_inside_footprint(
    footprint_geojson,
    center_lon,
    center_lat,
    crop_size_km=CROP_SIZE_KM,
):
    """
    Conservative PRE-check.

    Checks whether the entire 4x4 km square centered at the point
    is contained by the SAR burst footprint.

    process_data.py does the final & more accurate checks
    """

    try:
        footprint = shape(footprint_geojson)

        if footprint.is_empty:
            return False

        to_local = make_local_transformers(
            center_lon,
            center_lat,
        )

        local_footprint = transform(
            to_local,
            footprint,
        )

        half_size_m = crop_size_km * 1000.0 / 2.0

        crop = box(
            -half_size_m,
            -half_size_m,
            half_size_m,
            half_size_m,
        )

        return local_footprint.contains(crop)

    except Exception as e:
        print(
            f"Crop footprint check failed for "
            f"({center_lon}, {center_lat}): {e}"
        )
        return False


def get_burst_footprint(burst):
    """
    Extract the GeoJSON geometry from an ASF search result.

    Returns None if unavailable.
    """

    geometry = getattr(burst, "geometry", None)

    if geometry is None:
        return None

    # ASF result geometry should already be GeoJSON-like.
    if isinstance(geometry, dict):
        return geometry

    return None

# ASF search
def search_bursts_for_point(point):
    """
    Find Sentinel-1 SLC bursts covering a point.

    Returns burst records associated with this point.
    """

    center_lon = float(point["center_lon"])
    center_lat = float(point["center_lat"])

    point_wkt = (
        f"POINT ({center_lon} {center_lat})"
    )

    try:
        results = asf.geo_search(
            dataset="SLC-BURST",
            intersectsWith=point_wkt,
            start=START_DATE,
            end=END_DATE,
            maxResults=MAX_RESULTS,
        )

    except Exception as e:
        raise RuntimeError(
            f"ASF search failed for point "
            f"{point['id']}: {e}"
        )

    print(
        f"Point {point['id']}: "
        f"{len(results)} raw ASF results"
    )

    # making sure no duplicate SAR ids exist(very likely)
    bursts = []
    seen = set()

    for burst in results:

        try:
            properties = burst.properties

            full_burst_id = properties["burst"]["fullBurstID"]
            file_id = properties["fileID"]

        except (KeyError, TypeError) as e:
            print(
                f"Skipping ASF result: {e}"
            )
            continue

        if full_burst_id in seen:
            continue

        seen.add(full_burst_id)

        footprint = get_burst_footprint(burst)

        if footprint is None:
            print(
                f"WARNING: no footprint for "
                f"{full_burst_id}"
            )
            continue

        # Filter out bursts where the entire 4x4 km crop cannot fit inside the SAR footprint.
        if not crop_fits_inside_footprint(
            footprint,
            center_lon,
            center_lat,
        ):
            print(
                f"Point {point['id']} rejected for "
                f"burst {full_burst_id}: "
                f"4x4 km crop does not fit."
            )
            continue

        bursts.append(
            {
                "burst_id": full_burst_id,
                "file_id": file_id,
                "footprint": footprint,
            }
        )

    return bursts

# Main collection function
def collect_burst_ids(points):
    """
    Search ASF for every filtered MRDS point.

    Returns:
        point_records
        burst_to_points
    """

    # if there is a checkpoint we can continue off it
    checkpoint = []

    if os.path.exists(CHECKPOINT_FILE):

        with open(CHECKPOINT_FILE, "r") as f:
            checkpoint = json.load(f)

        print(
            f"Resuming from checkpoint: "
            f"{len(checkpoint)} points already processed."
        )

    completed_ids = {
        str(record["id"])
        for record in checkpoint
    }

    point_records = checkpoint.copy()

    # Process points
    for index, point in enumerate(points):

        point_id = str(point["id"])

        if point_id in completed_ids:
            print(
                f"[{index + 1}/{len(points)}] "
                f"Skipping {point_id}; already processed."
            )
            continue

        print(
            f"\n[{index + 1}/{len(points)}] "
            f"Processing point {point_id}"
        )

        try:

            bursts = search_bursts_for_point(point)

            record = {
                "id": point_id,
                "center_lon": float(point["center_lon"]),
                "center_lat": float(point["center_lat"]),
                "avg_ndvi": point.get("avg_ndvi"),
                "bursts": bursts,
            }

            point_records.append(record)

            print(
                f"Point {point_id}: "
                f"{len(bursts)} usable bursts"
            )

        except Exception as e:

            print(
                f"ERROR processing point "
                f"{point_id}: {e}"
            )

            # Do not mark failed points as successfully processed.
            # The script will retry them next time.
            continue

        # Save after every successful point.
        with open(CHECKPOINT_FILE, "w") as f:
            json.dump(
                point_records,
                f,
                indent=2,
            )

        completed_ids.add(point_id)

    # burst to point mapping(we only want to open a burst once to get all required points, instead of by each point)
    burst_to_points = {}

    for record in point_records:

        for burst in record.get("bursts", []):

            burst_id = burst["burst_id"]

            if burst_id not in burst_to_points:

                burst_to_points[burst_id] = {
                    "burst_id": burst_id,
                    "file_id": burst["file_id"],
                    "footprint": burst["footprint"],
                    "points": [],
                }

            burst_to_points[burst_id]["points"].append(
                record["id"]
            )

    output = {
        "points": point_records,
        "bursts": list(
            burst_to_points.values()
        ),
    }

    with open(OUTPUT_FILE, "w") as f:
        json.dump(
            output,
            f,
            indent=2,
        )

    print("\nFinished ASF burst search.")
    print(
        f"Points processed: {len(point_records)}"
    )
    print(
        f"Unique usable bursts: "
        f"{len(burst_to_points)}"
    )

    return output



# main
if __name__ == "__main__":

    with open(INPUT_FILE, "r") as f:
        points = json.load(f)

    collect_burst_ids(points)
