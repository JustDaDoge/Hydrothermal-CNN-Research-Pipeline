"""
Remote InSAR data processing.

Summary:

1. Reads completed_products.json.
2. Reads point coordinates from the top-level "points"
   dictionary in burst_candidates_burst_centric.json.
3. Does NOT download HyP3 ZIP files to disk.
4. Uses GDAL /vsizip/vsicurl/ to read the remote
   GeoTIFFs directly.
5. Processes only the points associated with each
   completed product.
6. Creates:
       [unwrapped_phase,
        correlation,
        phase_gradient]
   samples of shape (3, 50, 50).
7. Saves the final .npy dataset and metadata CSV.

The remote ZIP/TIFF data is never stored locally.

The only persistent local files produced are:
    - final dataset
    - metadata
    - processing checkpoint
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from rasterio.env import Env
from rasterio.transform import rowcol
from rasterio.windows import Window
from rasterio.warp import transform
from rasterio.windows import bounds as window_bounds

# Configuration
COMPLETED_PRODUCTS_FILE = Path(
    "data_retrival"
) / "completed_products.json"

BURST_CENTRIC_FILE = Path(
    "data_retrival"
) / "burst_candidates_burst_centric.json"

OUTPUT_DIR = Path("new_inSAR_data") / "newest"

DATASET_NAME = (
    "processed_inSAR_negative.npy"
)

METADATA_NAME = (
    "processed_inSAR_negative_metadata.csv"
)

CHECKPOINT_FILE = (
    OUTPUT_DIR /
    "process_checkpoint_negative.json"
)

# InSAR crop
CROP_SIZE_METERS = 4000.0

PIXEL_SIZE_METERS = 80.0

CROP_PIXELS = 50

# Valid-data thresholds
UNW_VALID_THRESHOLD = 0.80

CORR_VALID_THRESHOLD = 0.80

# Checkpoint frequency
CHECKPOINT_INTERVAL = 10

# GDAL remote-read settings
GDAL_OPTIONS = {

    # Prevent GDAL from trying to enumerate the remote
    # directory.
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",

    # Only allow remote access for the file types we need.
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".zip,.tif",

    # Enable GDAL's VSI cache.
    "VSI_CACHE": "TRUE",

    # 32 MB cache.
    "VSI_CACHE_SIZE": "33554432",

    # Allow multiple HTTP range requests.
    "GDAL_HTTP_MULTIRANGE": "YES",

    # Retry transient HTTP failures.
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "2",
}

# JSON Helpers
def load_json(filename):

    with open(filename, "r", encoding="utf-8") as f:
        return json.load(f)

# Checkpointing
def load_checkpoint():

    if not CHECKPOINT_FILE.exists():

        return {
            "completed_jobs": [],
            "failed_jobs": [],
        }

    data = load_json(CHECKPOINT_FILE)

    data.setdefault(
        "completed_jobs",
        [],
    )

    data.setdefault(
        "failed_jobs",
        [],
    )

    return data


def save_checkpoint(completed_jobs, failed_jobs):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "completed_jobs": sorted(
            completed_jobs
        ),
        "failed_jobs": sorted(
            failed_jobs
        ),
    }

    temporary_file = (
        CHECKPOINT_FILE.with_suffix(
            ".tmp"
        )
    )

    with open(temporary_file, "w", encoding="utf-8") as f:

        json.dump(
            checkpoint,
            f,
            indent=2,
        )

    temporary_file.replace(
        CHECKPOINT_FILE
    )

# dataset checkpoints
def save_partial_dataset(sample_list, metadata_list):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if sample_list:

        partial_dataset = np.stack(sample_list, axis=0).astype(np.float32)

        tmp_path = (
            OUTPUT_DIR /
            f"{DATASET_NAME}.tmp"
        )

        with open(tmp_path, "wb") as f:
            np.save(f, partial_dataset)

        tmp_path.replace(OUTPUT_DIR / DATASET_NAME)

    if metadata_list:
        tmp_path = (
            OUTPUT_DIR /
            f"{METADATA_NAME}.tmp"
        )

        pd.DataFrame(metadata_list).to_csv(tmp_path, index=False)

        tmp_path.replace(OUTPUT_DIR / METADATA_NAME)


def load_partial_dataset():
    dataset_path = OUTPUT_DIR / DATASET_NAME
    metadata_path = OUTPUT_DIR / METADATA_NAME

    sample_list, metadata_list = [], []

    if dataset_path.exists() and metadata_path.exists():
        arr = np.load(dataset_path)
        sample_list = [arr[i] for i in range(arr.shape[0])]
        metadata_list = pd.read_csv(metadata_path).to_dict("records")
        print(f"Resumed {len(sample_list):,} samples from partial dataset.")

    elif (dataset_path.exists() or metadata_path.exists()):

            raise RuntimeError(
                "Dataset and metadata checkpoints "
                "are inconsistent. One exists but "
                "the other does not."
            )

    return sample_list, metadata_list

# Point Lookup
def load_point_lookup():

    data = load_json(
        BURST_CENTRIC_FILE
    )

    if "points" not in data:

        raise ValueError(
            f"{BURST_CENTRIC_FILE} does not "
            "contain the expected top-level "
            "'points' dictionary."
        )

    points = data["points"]

    if not isinstance(
        points,
        dict,
    ):

        raise ValueError(
            "The top-level 'points' object "
            "must be a dictionary."
        )

    print(
        f"Loaded "
        f"{len(points):,} "
        "point coordinates."
    )

    return points

# Product ID
def get_product_id(product):

    filename = product.get(
        "filename",
        "",
    )

    if not filename:

        raise ValueError(
            "Product is missing filename."
        )

    filename = (
        filename.split("?")[0]
    )

    if filename.lower().endswith(
        ".zip"
    ):

        filename = filename[:-4]

    return filename


# ============================================================
# GDAL VSI PATH
# ============================================================

def make_vsi_path(zip_url, product_id, suffix):
    """
    HyP3 ZIP structure:

        product.zip
        └── product/
            ├── product_unw_phase.tif
            ├── product_corr.tif
            └── ...

    The resulting path is:

        /vsizip/vsicurl/<URL>/
            product/
            product_suffix.tif
    """

    return (
        f"/vsizip/vsicurl/"
        f"{zip_url}/"
        f"{product_id}/"
        f"{product_id}_{suffix}.tif"
    )

# Point → Raster coordinates
def get_raster_xy(src, lon, lat):
    """
    Transform an EPSG:4326 point into the
    raster's CRS.
    """

    xs, ys = transform(
        "EPSG:4326",
        src.crs,
        [lon],
        [lat],
    )

    return (
        float(xs[0]),
        float(ys[0]),
    )

# Crop window
def get_crop_window(src, lon, lat):
    """
    Create the exact 50 x 50 pixel window
    centered on the point.

    50 pixels × 80 m = 4000 m.
    """

    x, y = get_raster_xy(
        src,
        lon,
        lat,
    )

    row, col = src.index(x, y)

    half_pixels = CROP_PIXELS // 2

    row_start = row - half_pixels

    col_start = col - half_pixels

    window = Window(
        col_start,
        row_start,
        CROP_PIXELS,
        CROP_PIXELS,
    )

    # Entire crop must fit inside the raster.
    if (
        window.col_off < 0
        or window.row_off < 0
        or
        window.col_off
        + window.width
        > src.width
        or
        window.row_off
        + window.height
        > src.height
    ):

        return None

    return window

# Valid data
def get_valid_fraction(array, nodata):
    """
    Calculate fraction of valid pixels.

    Invalid:
        NaN
        +/- infinity
        nodata
    """

    valid = np.isfinite(array)

    if nodata is not None:

        valid &= (
            array != nodata
        )

    return float(
        np.count_nonzero(valid)
        / array.size
    )

# Read window
def read_window(src, window):
    """
    Read only the requested window.
    """

    array = src.read(
        1,
        window=window,
        masked=False,
    )

    return array.astype(
        np.float32,
        copy=False,
    )

# Phase gradient
def calculate_phase_gradient(phase):
    """
    Calculate spatial phase-gradient magnitude.

        sqrt(
            dphase/dx² +
            dphase/dy²
        )

    Pixel spacing = 80 m.
    """

    valid = np.isfinite(phase)

    if not np.any(valid):

        return None

    # np.gradient propagates NaNs.
    #
    # Fill invalid pixels temporarily with the
    # median of valid phase values.
    valid_values = phase[valid]

    fill_value = float(
        np.median(valid_values)
    )

    filled = np.where(
        valid,
        phase,
        fill_value,
    )

    gy, gx = np.gradient(
        filled,
        PIXEL_SIZE_METERS,
        PIXEL_SIZE_METERS,
    )

    gradient = np.sqrt(
        gx * gx
        +
        gy * gy
    ).astype(
        np.float32
    )

    # Preserve invalid phase locations.
    gradient[~valid] = np.nan

    return gradient

# Crop bounds
def get_crop_bounds(src, window):
    """
    Return crop bounds in EPSG:4326.
    """

    bounds = window_bounds(
        window,
        src.transform,
    )

    left, bottom, right, top = (
        bounds
    )

    transformed = transform(
        src.crs,
        "EPSG:4326",
        [left, right],
        [bottom, top]
    )

    #projected x and y values
    xs, ys = transformed

    return {
        "lon_min": float(
            min(xs)
        ),
        "lat_min": float(
            min(ys)
        ),
        "lon_max": float(
            max(xs)
        ),
        "lat_max": float(
            max(ys)
        ),
    }

# Process single product
def process_product(product, point_lookup):
    """
    Process all points associated with one
    completed HyP3 product.

    IMPORTANT:
    The remote TIFFs are opened once and then
    reused for every point.
    """

    zip_url = product["url"]

    product_id = get_product_id(
        product
    )

    unw_path = make_vsi_path(
        zip_url,
        product_id,
        "unw_phase",
    )

    corr_path = make_vsi_path(
        zip_url,
        product_id,
        "corr",
    )

    product_points = product.get(
        "points",
        [],
    )

    samples = []

    metadata = []

    statistics = {
        "points": len(product_points),
        "missing_coordinates": 0,
        "outside_raster": 0,
        "unw_invalid": 0,
        "corr_invalid": 0,
        "successful": 0
    }

    # Open both remote TIFFs ONCE.
    with rasterio.open(unw_path) as unw_src:

        with rasterio.open(corr_path) as corr_src:

            # Validate raster compatibility.
            if unw_src.crs != corr_src.crs:

                raise ValueError(
                    "UNW/CORR CRS mismatch."
                )

            if (
                unw_src.transform
                != corr_src.transform
            ):

                raise ValueError(
                    "UNW/CORR transform mismatch."
                )

            if (
                unw_src.width
                != corr_src.width
                or
                unw_src.height
                != corr_src.height
            ):

                raise ValueError(
                    "UNW/CORR dimensions mismatch."
                )

            # Verify expected resolution.
            x_res = abs(unw_src.transform.a)

            y_res = abs(unw_src.transform.e)

            if not (
                np.isclose(
                    x_res,
                    PIXEL_SIZE_METERS,
                )
                and
                np.isclose(
                    y_res,
                    PIXEL_SIZE_METERS,
                )
            ):

                raise ValueError(
                    "Unexpected raster resolution: "
                    f"{x_res} x {y_res} m."
                )

            # Process points.
            for point_id in product_points:

                point_id = str(point_id)

                point = point_lookup.get(
                    point_id
                )

                if point is None:

                    statistics[
                        "missing_coordinates"
                    ] += 1

                    print(
                        f"    WARNING: point "
                        f"{point_id} missing "
                        "from point lookup."
                    )

                    continue

                center_lon = float(
                    point["center_lon"]
                )

                center_lat = float(
                    point["center_lat"]
                )

                # Get crop window.
                window = get_crop_window(
                    unw_src,
                    center_lon,
                    center_lat,
                )

                if window is None:

                    statistics[
                        "outside_raster"
                    ] += 1

                    continue

                # Read unwrapped phase.
                crop_unw = read_window(
                    unw_src,
                    window
                )

                if crop_unw.shape != (CROP_PIXELS, CROP_PIXELS):

                    statistics[
                        "outside_raster"
                    ] += 1

                    continue

                unw_valid = (
                    get_valid_fraction(
                        crop_unw,
                        unw_src.nodata,
                    )
                )

                if (unw_valid < UNW_VALID_THRESHOLD):

                    statistics[
                        "unw_invalid"
                    ] += 1

                    continue

                # Read correlation.
                # Optimization:
                # Use EXACTLY the same window.

                crop_corr = read_window(
                    corr_src,
                    window,
                )

                if crop_corr.shape != (CROP_PIXELS, CROP_PIXELS):

                    statistics[
                        "outside_raster"
                    ] += 1

                    continue

                corr_valid = (
                    get_valid_fraction(
                        crop_corr,
                        corr_src.nodata,
                    )
                )

                if (corr_valid < CORR_VALID_THRESHOLD):

                    statistics[
                        "corr_invalid"
                    ] += 1

                    continue

                # Convert nodata to NaN.
                if unw_src.nodata is not None:

                    crop_unw = crop_unw.copy()

                    crop_unw[
                        crop_unw
                        == unw_src.nodata
                    ] = np.nan

                if corr_src.nodata is not None:

                    crop_corr = crop_corr.copy()

                    crop_corr[
                        crop_corr
                        == corr_src.nodata
                    ] = np.nan

                # calculate phase gradient.
                phase_gradient = (
                    calculate_phase_gradient(
                        crop_unw
                    )
                )

                if phase_gradient is None:

                    statistics[
                        "unw_invalid"
                    ] += 1

                    continue

                # Final 3-channel sample.
                final_sample = np.stack(
                    [
                        crop_unw,
                        crop_corr,
                        phase_gradient,
                    ],
                    axis=0,
                ).astype(
                    np.float32
                )

                assert final_sample.shape == (
                    3,
                    CROP_PIXELS,
                    CROP_PIXELS,
                )

                samples.append(final_sample)

                # Metadata.
                crop_bounds = (
                    get_crop_bounds(
                        unw_src,
                        window,
                    )
                )

                metadata.append(
                    {
                        "point_id": point_id,

                        "center_lon": (
                            center_lon
                        ),

                        "center_lat": (
                            center_lat
                        ),

                        "avg_ndvi": point.get(
                            "avg_ndvi"
                        ),

                        "job_id": product.get(
                            "job_id"
                        ),

                        "inSAR_id": product_id,

                        "reference_scene": (
                            product.get(
                                "reference_scene"
                            )
                        ),

                        "second_scene": (
                            product.get(
                                "second_scene"
                            )
                        ),

                        "date1": (
                            product_id
                            .split("_")[3]
                        ),

                        "date2": (
                            product_id
                            .split("_")[4]
                        ),

                        "polarization": (
                            product.get(
                                "polarization"
                            )
                        ),

                        "days_apart": (
                            product.get(
                                "days_apart"
                            )
                        ),

                        "temporal_baseline": (
                            product.get(
                                "temporal_baseline"
                            )
                        ),

                        "perpendicular_baseline": (
                            product.get(
                                "perpendicular_baseline"
                            )
                        ),

                        "direction": (
                            product.get(
                                "direction"
                            )
                        ),

                        "unw_valid_fraction": (
                            unw_valid
                        ),

                        "corr_valid_fraction": (
                            corr_valid
                        ),

                        "lon_min": (
                            crop_bounds[
                                "lon_min"
                            ]
                        ),

                        "lat_min": (
                            crop_bounds[
                                "lat_min"
                            ]
                        ),

                        "lon_max": (
                            crop_bounds[
                                "lon_max"
                            ]
                        ),

                        "lat_max": (
                            crop_bounds[
                                "lat_max"
                            ]
                        ),

                        "crs": str(
                            unw_src.crs
                        ),
                    }
                )

                statistics[
                    "successful"
                ] += 1

    return (
        samples,
        metadata,
        statistics,
    )

# Main
def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Load files.
    completed_products = load_json(
        COMPLETED_PRODUCTS_FILE
    )

    point_lookup = (
        load_point_lookup()
    )

    if not isinstance(
        completed_products,
        list,
    ):

        raise ValueError(
            "completed_products.json "
            "must contain a list."
        )

    print(
        f"Loaded "
        f"{len(completed_products):,} "
        "completed products."
    )

    # Checkpoint.
    checkpoint = load_checkpoint()
    completed_jobs = set(checkpoint["completed_jobs"])
    failed_jobs = set(checkpoint["failed_jobs"])

    sample_list, metadata_list = load_partial_dataset()

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # Keep samples in RAM while processing.
    # This is appropriate if the resulting dataset
    # fits comfortably in memory.
    #
    # The final dataset is saved at the end.
    # --------------------------------------------------------

    total_successful = 0

    total_failed = 0

    # GDAL environment.
    with Env(**GDAL_OPTIONS):

        for index, product in enumerate(
            completed_products,
            start=1,
        ):

            job_id = product.get(
                "job_id"
            )

            if job_id is None:

                print(
                    f"[{index:,}/"
                    f"{len(completed_products):,}] "
                    "WARNING: product has no "
                    "job_id. Skipping."
                )

                continue

            # starting from checkpoint
            if job_id in completed_jobs:

                print(
                    f"[{index:,}/"
                    f"{len(completed_products):,}] "
                    f"SKIP {job_id} "
                    "(checkpoint)"
                )

                continue

            print(
                f"\n[{index:,}/"
                f"{len(completed_products):,}] "
                f"Processing {job_id}"
            )

            print(
                f"  Product: "
                f"{product.get('filename', '')}"
            )

            print(
                f"  Points: "
                f"{len(product.get('points', []))}"
            )

            try:

                samples, metadata, statistics = process_product(
                    product,
                    point_lookup,
                )

                # Assign sample numbers.
                starting_index = len(
                    sample_list
                )

                for offset, item in enumerate(metadata):

                    item["sample_num"] = (
                        starting_index
                        + offset
                    )

                sample_list.extend(
                    samples
                )

                metadata_list.extend(
                    metadata
                )

                completed_jobs.add(
                    job_id
                )

                total_successful += 1

                print(
                    f"  Successful samples: "
                    f"{statistics['successful']}"
                )

                print(
                    f"  Outside raster: "
                    f"{statistics['outside_raster']}"
                )

                print(
                    f"  UNW invalid: "
                    f"{statistics['unw_invalid']}"
                )

                print(
                    f"  CORR invalid: "
                    f"{statistics['corr_invalid']}"
                )

                print(
                    f"  Missing coordinates: "
                    f"{statistics['missing_coordinates']}"
                )

            except Exception as e:

                total_failed += 1

                failed_jobs.add(
                    job_id
                )

                print(
                    f"  ERROR: {type(e).__name__}: "
                    f"{e}"
                )

            # Checkpoint.
            if (index % CHECKPOINT_INTERVAL == 0):

                print("Saving checkpoint...")
                save_partial_dataset(sample_list, metadata_list)
                save_checkpoint(completed_jobs, failed_jobs)

                print(
                    f"  Samples currently held: "
                    f"{len(sample_list):,}"
                )

    # Final dataset
    print("\n==========================================")

    print("PROCESSING COMPLETE")

    print(
        f"Products in input: "
        f"{len(completed_products):,}"
    )

    print(
        f"Products successful: "
        f"{total_successful:,}"
    )

    print(
        f"Products failed: "
        f"{total_failed:,}"
    )

    print(
        f"Total samples: "
        f"{len(sample_list):,}"
    )

    print("==========================================")

    if not sample_list:

        print("WARNING: No samples were produced.")

        save_checkpoint(
            completed_jobs,
            failed_jobs,
        )

        return

    # Stack samples.
    final_dataset = np.stack(
        sample_list,
        axis=0,
    ).astype(
        np.float32
    )

    assert final_dataset.ndim == 4

    assert final_dataset.shape[1:] == (3, 50, 50)

    # Save dataset.
    dataset_path = (
        OUTPUT_DIR /
        DATASET_NAME
    )

    metadata_path = (
        OUTPUT_DIR /
        METADATA_NAME
    )

    np.save(
        dataset_path,
        final_dataset,
    )

    # Metadata.
    metadata_df = pd.DataFrame(
        metadata_list
    )

    metadata_df.to_csv(
        metadata_path,
        index=False,
    )

    # Final checkpoint.
    save_checkpoint(
        completed_jobs,
        failed_jobs,
    )

    print(
        f"\nDataset saved to:"
        f"\n  {dataset_path}"
    )

    print(
        f"Dataset shape:"
        f"\n  {final_dataset.shape}"
    )

    print(
        f"Metadata saved to:"
        f"\n  {metadata_path}"
    )

# main
if __name__ == "__main__":

    main()
