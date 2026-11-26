import rasterio
from rasterio.windows import Window
from rasterio.warp import transform
from rasterio.warp import transform_bounds
from pathlib import Path
import pandas as pd
import numpy as np

POINT_CRS = "EPSG:4326"

def get_valid_points(lon_min, lat_min, lon_max, lat_max, points):
    valid_points = []

    for point in points:
        point_lon = float(point[0])
        point_lat = float(point[1])

        if lon_min <= point_lon <= lon_max and lat_min <= point_lat <= lat_max:
            valid_points.append(point)

    return valid_points

#assumes raster is projected in meters, not degrees.
def crop_tif(src, center_lon, center_lat, crop_size=4000, getbounds=False, threshold=0.5):
    #converting points to raster CRS
    try:
        x, y = transform(
            POINT_CRS,
            src.crs,
            [center_lon],
            [center_lat]
        )
    except Exception as e:
        print(f"Skipping point ({center_lon}, {center_lat})")
        if getbounds:
            return None, None, None
        else:
            return None

    #print("transform:", src.transform)
    #print("width:", src.width)
    #print("height:", src.height)

    center_x = x[0]
    center_y = y[0]

    # Calculate crop bounds in map coordinates
    half_size = crop_size / 2

    crop_left = center_x - half_size
    crop_right = center_x + half_size
    crop_bottom = center_y - half_size
    crop_top = center_y + half_size

    if not (crop_left >= src.bounds.left and crop_right <= src.bounds.right and crop_bottom >= src.bounds.bottom and crop_top <= src.bounds.top):
        if getbounds:
            return None, None, None
        else:
            return None

    pixel_width = abs(src.transform.a)
    pixel_height = abs(src.transform.e)
    #print(f"pixel width {pixel_width}, pixel height: {pixel_height}")

    crop_width_pixels = int(crop_size / pixel_width)
    crop_height_pixels = int(crop_size / pixel_height)
    #print(f"width: {crop_width_pixels}, height: {crop_height_pixels}")

    # Convert map coordinates to pixel coordinates
    col_start = int(
        (crop_left - src.bounds.left) / pixel_width
    )

    col_end = int(
        (crop_right - src.bounds.left) / pixel_width
    )

    row_start = int(
        (src.bounds.top - crop_top) / pixel_height
    )

    row_end = int(
        (src.bounds.top - crop_bottom) / pixel_height
    )
    """
    print(
        f"col start: {col_start}, "
        f"row start: {row_start}, "
        f"col_end: {col_end}, "
        f"row_end: {row_end}"
    )
    """
    window = Window(
        col_start,
        row_start,
        col_end - col_start,
        row_end - row_start
    )

    #reading the crop
    cropped = src.read(1, window=window, masked=True)
    valid_fraction = 1.0 - np.mean(cropped.mask)

    print(f"valid_amount: {valid_fraction}")

    if valid_fraction < threshold:
        if getbounds:
            return None, None, None
        else:
            return None

    cropped = cropped.filled(np.nan).astype(np.float32)

    if getbounds:
        #get the bounds for each crop(for landsat)
        left, bottom, right, top = rasterio.windows.bounds(
            window,
            src.transform
        )

        #calculate the min/max longitude and latitude(Easy for GEE)
        lon_min, lat_min, lon_max, lat_max = transform_bounds(
            src.crs,
            "EPSG:4326",
            left, bottom, right, top
        )

        crop_bounds = {
            "lon_min": lon_min,
            "lon_max": lon_max,
            "lat_min": lat_min,
            "lat_max": lat_max
        }

        return cropped, crop_bounds, str(src.crs)

    return cropped

if __name__ == "__main__":

    POINT_PATH = Path("coordinate_data") / "mining_spots.csv"
    point_db = pd.read_csv(POINT_PATH)

    points = []
    for point_WKT in point_db["WKT"]:
        #turns each WKT into a 2 len array [center_lon, center_lat]
        point_lon_lat = point_WKT.replace("POINT (", "").replace(")", "").split(" ")

        points.append(point_lon_lat)

    base_dir = Path("inSAR_value_files")
    unw_dir = base_dir / "unwrapped_phase"
    corr_dir = base_dir / "correlation"

    #Assuming the correct files are present inside the folders
    unw_names = sorted(file.name for file in unw_dir.iterdir() if file.is_file())
    corr_names = sorted(file.name for file in corr_dir.iterdir() if file.is_file())
    amount_found = 0
    for i, (unw_file, corr_file) in enumerate(zip(unw_names, corr_names)):
        for point in points:
            lon = float(point[0])
            lat = float(point[1])
            #print(f"Checking point with lon: {lon} and lat: {lat}")
