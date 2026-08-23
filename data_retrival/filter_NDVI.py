import json
from pathlib import Path

import ee
import numpy as np
import pandas as pd

INPUT_CSV = "data/strong_positives_wkt.csv"
OUTPUT_JSON = "filtered_data_points.json"

# goal is a 4x4 crop therefore 2km half span
NDVI_HALF_SPAN_KM = 2.0

# 3000 NDVI corresponds to 0.3 NDVI for GEE
MAX_NDVI_SCALED = 3000

MODIS_SCALE = 250



# Helpers
def parse_point_wkt(wkt):
    """
    Parse:
        POINT (lon lat)

    Returns:
        lon, lat
    """
    clean = (
        str(wkt)
        .strip()
        .replace("POINT (", "")
        .replace("POINT(", "")
        .replace(")", "")
    )

    lon, lat = map(float, clean.split())
    return lon, lat


def build_ndvi_feature(row, row_index):
    """
    Convert one CSV row into an Earth Engine feature.

    The geometry is the square used for NDVI calculation.
    The original point coordinates and ID are stored as properties.
    """
    lon, lat = parse_point_wkt(row["WKT"])

    lat_buffer = NDVI_HALF_SPAN_KM / 111.0

    # Avoid division problems at very high latitudes.
    cos_lat = max(abs(np.cos(np.radians(lat))), 1e-6)
    lon_buffer = NDVI_HALF_SPAN_KM / (111.0 * cos_lat)


    min_lon = lon - lon_buffer
    max_lon = lon + lon_buffer
    min_lat = lat - lat_buffer
    max_lat = lat + lat_buffer

    #creates the bounding box
    geometry = ee.Geometry.Rectangle(
        [min_lon, min_lat, max_lon, max_lat],
        proj="EPSG:4326",
        geodesic=False,
    )

    # Prefer the source ID when available.
    source_id = row["dep_id"] if "dep_id" in row.index else row_index

    return ee.Feature(
        geometry,
        {
            "id": str(source_id),
            "center_lon": lon,
            "center_lat": lat,
        },
    )


def add_avg_ndvi(mean_ndvi):
    """
    Used by FeatureCollection.map().
    """

    def wrap(feature):
        mean_value = mean_ndvi.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=feature.geometry(),
            scale=MODIS_SCALE,
            maxPixels=1_000_000,
        ).get("NDVI")

        return feature.set("avg_ndvi", mean_value)

    return wrap



# Main filtering function
def filterPointsByNDVI(data_points):
    """
    Filter MRDS points based on mean MODIS NDVI.

    Input:
        Pandas DataFrame containing at minimum:
            WKT
        and preferably:
            dep_id(or another type of id)

    Output:
        Earth Engine FeatureCollection containing only points
        passing the NDVI threshold.
    """

    ee_features = []

    for row_index, row in data_points.iterrows():
        ee_features.append(
            build_ndvi_feature(row, row_index)
        )

    if not ee_features:
        raise ValueError("No input points were found.")

    minerals_ee_collection = ee.FeatureCollection(ee_features)

    # Load the NDVI image collection once to save time and compute
    mean_ndvi = (
        ee.ImageCollection("MODIS/061/MOD13Q1")
        .select("NDVI")
        .filterDate("2024-01-01", "2026-01-01")
        .mean()
    )

    processed_collection = minerals_ee_collection.map(
        add_avg_ndvi(mean_ndvi)
    )

    # Keep points whose mean NDVI is <= 0.3.
    filtered_collection = processed_collection.filter(
        ee.Filter.lte("avg_ndvi", MAX_NDVI_SCALED)
    )

    total_count = minerals_ee_collection.size().getInfo()
    filtered_count = filtered_collection.size().getInfo()

    print(f"Original total spots: {total_count}")
    print(f"Points passing NDVI filter: {filtered_count}")
    print(
        f"Points filtered out due to vegetation: "
        f"{total_count - filtered_count}"
    )

    return filtered_collection


# Save results
def save_filtered_points(
    feature_collection,
    output_file,
    batch_size=2000,
):
    """
    Retrieve a large Earth Engine FeatureCollection in batches
    so that no single request exceeds the 5000-element limit.

    The final output is a normal local JSON file containing:
        id
        center_lon
        center_lat
        avg_ndvi
        WKT
    """

    # Get the number of filtered features.
    total = feature_collection.size().getInfo()

    print(
        f"Preparing to retrieve {total} filtered points "
        f"in batches of {batch_size}..."
    )

    all_points = []

    # Convert the collection to a server-side list.
    feature_list = feature_collection.toList(total)

    for start in range(0, total, batch_size):

        end = min(
            start + batch_size,
            total,
        )

        print(
            f"Retrieving points "
            f"{start + 1}-{end} of {total}..."
        )

        # Only request this batch from Earth Engine.
        batch = (
            ee.FeatureCollection(
                feature_list.slice(start, end)
            )
            .getInfo()
        )

        for feature in batch["features"]:

            props = feature["properties"]

            all_points.append(
                {
                    "id": props["id"],
                    "center_lon": float(
                        props["center_lon"]
                    ),
                    "center_lat": float(
                        props["center_lat"]
                    ),
                    "avg_ndvi": float(
                        props["avg_ndvi"]
                    ),
                    "WKT": (
                        f"POINT "
                        f"({props['center_lon']} "
                        f"{props['center_lat']})"
                    ),
                }
            )

    # Save locally.
    with open(output_file, "w") as f:

        json.dump(
            all_points,
            f,
            indent=2,
        )

    print(
        f"Successfully saved "
        f"{len(all_points)} filtered points "
        f"to {output_file}"
    )

# main
if __name__ == "__main__":

    ee.Authenticate()

    # Replace this with your actual GEE project.
    PROJECT_ID = "minemodel-501523"

    ee.Initialize(project=PROJECT_ID)

    data_points = pd.read_csv(INPUT_CSV)

    filtered_collection = filterPointsByNDVI(data_points)

    save_filtered_points(
        filtered_collection,
        OUTPUT_JSON,
    )
