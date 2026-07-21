import rasterio
import rasterio.windows
from rasterio.windows import Window
from rasterio.warp import transform_bounds
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
base_dir = Path("inSAR_value_files")
#assumes raster is projected in meters, not degrees.
def crop_tif(tif_path, crop_size=22000, getbounds=False):
    with rasterio.open(tif_path) as src:

        pixel_size = src.res[0]

        crop_pixels = int(crop_size / pixel_size)

        #double check nothing extends outside the image
        crop_pixels = min(
            crop_pixels,
            src.width,
            src.height
        )

        center_x = src.width // 2
        center_y = src.height // 2

        half_pixels = crop_pixels // 2

        window = Window(
            center_x - half_pixels,
            center_y - half_pixels,
            crop_pixels,
            crop_pixels
        )

        cropped = src.read(1, window=window)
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
    path_tif = Path("inSAR_files") / "unwrapped_phase" / "S1_000201_IW1_20260611_20260629_VV_INT80_AFF6_unw_phase.tif"
    cropped_img = crop_tif(tif_path=path_tif)
    print(f"shape: {cropped_img.shape}")
    plt.imshow(cropped_img, cmap='viridis')
    plt.axis('off')
    plt.show()
