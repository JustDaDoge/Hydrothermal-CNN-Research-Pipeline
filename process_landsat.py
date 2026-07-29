import ee
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pathlib import Path

def formatDate(date):
    year = date[0:4]
    month = date[4:6]
    day = date[6:]
    return f"{year}-{month}-{day}"

def fitToSize(size1, arr):
    tensor_v = torch.tensor(arr, dtype=torch.float32)

    #input shape is (C, H, W), need to be at least (1, C, H, W)
    tensor_v = F.interpolate(
        tensor_v.unsqueeze(0),
        size=(size1, size1),
        mode="bilinear",
        align_corners=False
    ).squeeze(0)

    return tensor_v.numpy()

def findLandsat(min_lon, min_lat, max_lon, max_lat, date1, date2):

    roi = ee.Geometry.Rectangle([min_lon, min_lat, max_lon, max_lat])

    #create date buffers
    buffer_date1 = ee.Date(date1).advance(-30, 'day')
    buffer_date2 = ee.Date(date2).advance(30, 'day')

    #filter by date, position, and cloud cover
    filtered_l8 = l8_sr.filterBounds(roi).filterDate(buffer_date1, buffer_date2).filter(ee.Filter.lt("CLOUD_COVER", 25))

    if filtered_l8.size().getInfo() == 0:
        return None

    #get the first .tif that meets critera
    selected = ee.Image(filtered_l8.sort("CLOUD_COVER").first())

    #clip the image
    final_output = selected.clipToBoundsAndScale(geometry=roi, scale=30)

    return final_output

def getLandsat(metadata_name, parent_folder, successcsv_name, failedcsv_name):
    #Retrieving inSAR metadata(mostly just need bounds for landsat data retrieval)
    inSAR_df = pd.read_csv(metadata_name, dtype={"date1": str, "date2": str})

    #defining the Path for landsat data
    folder = Path(parent_folder)
    folder.mkdir(exist_ok=True)

    #used to keep track of sucessful rows
    successful_rows = []
    failed_samples = []

    for row in inSAR_df.itertuples():
        try:
            #progress check
            if row.sample_num % 50 == 0:
                print(
                    f"Completed {len(successful_rows)} successful, "
                    f"{len(failed_samples)} failed"
                )
            #format dates
            date1 = formatDate(str(row.date1))
            date2 = formatDate(str(row.date2))

            #retrive cropped Landsat ee.Image object
            latter = findLandsat(row.lon_min, row.lat_min, row.lon_max, row.lat_max, date1, date2)

            if latter is None:
                failed_samples.append(row.sample_num)
                print(f"No Landsat found for sample {row.sample_num}")
                continue

            band_6 = latter.select("SR_B6")
            band_7 = latter.select("SR_B7")

            clay_minerals = latter.expression(
                "SWIR1 / max(SWIR2, 1)",
                {
                    'SWIR1': band_6,
                    'SWIR2': band_7
                }
            ).rename("clay_minerals")

            stacked_image = ee.Image.cat([
                band_6,
                band_7,
                clay_minerals
            ]).rename("band_6", "band_7", "clay_minerals")

            #get pixel data into a numpy format
            pixels = ee.data.computePixels({
                'expression': stacked_image,
                'fileFormat':'NUMPY_NDARRAY'
            })

            stacked_array = np.stack([
                pixels["band_6"],
                pixels["band_7"],
                pixels["clay_minerals"]
            ], axis=-1)

            stacked_array = np.transpose(
                stacked_array,
                (2, 0, 1)
            )
            stacked_array = fitToSize(224, stacked_array)

            #double check shape
            assert stacked_array.shape == (3, 224, 224), "size_mismatch"

            file_path = folder / f"sample_{row.sample_num}.npy"

            successful_rows.append({
                "sample_num": row.sample_num,
                "landsat_file": file_path.name
            })

            np.save(file_path, stacked_array)

        except Exception as e:
            print(f"Sample {row.sample_num} failed: {e}")
            failed_samples.append(row.sample_num)
            continue

    pd.DataFrame(successful_rows).to_csv(
        successcsv_name,
        index=False
    )

    pd.DataFrame({"sample_num": failed_samples}).to_csv(
        failedcsv_name,
        index=False
    )

if __name__ == "__main__":
    #Authentication and stuff
    ee.Authenticate()
    project_ID = "minemodel-501523"
    ee.Initialize(project=project_ID)

    #Load Landsat 8 dataset
    l8_sr = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')

    getLandsat("negative_inSAR_metadata.csv", "landsat_negative_processed", "negativesuccess.csv", "negativefail.csv")
