import ee
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

#Authentication and stuff
ee.Authenticate()
project_ID = "minemodel-501523"
ee.Initialize(project=project_ID)

#Retrieving inSAR metadata(mostly just need bounds for landsat data retrieval)
inSAR_df = pd.read_csv("inSAR_metadata.csv")

#Load Landsat 8 dataset
l8_sr = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
def formatDate(date):
    year = date[0:4]
    month = date[4:6]
    day = date[6:]
    return f"{year}-{month}-{day}"

def fitToSize(size1, arr):
    tensor_v = torch.tensor(arr, dtype=torch.float32)

    #input shape is (width, height), need to be at least (1, width, height)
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
    filtered_l8 = l8_sr.filterBounds(roi).filterDate(buffer_date1, buffer_date2).filter(ee.Filter.lt("CLOUD_COVER", 20))

    print(f"Amount filtered found: {filtered_l8.size().getInfo()}")
    print(f"Cloud cover in filtered: {filtered_l8.sort("CLOUD_COVER").first().get('CLOUD_COVER').getInfo()}")

    #get the first .tif that meets critera
    selected = ee.Image(filtered_l8.sort("CLOUD_COVER").first())

    #clip the image
    final_output = selected.clipToBoundsAndScale(geometry=roi, scale=30)

    return final_output

for row in inSAR_df.head(10).itertuples():
    #format dates
    date1 = formatDate(str(row.date1))
    date2 = formatDate(str(row.date2))

    #retrive cropped Landsat ee.Image object
    latter = findLandsat(row.lon_min, row.lat_min, row.lon_max, row.lat_max, date1, date2)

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

    stacked_array = stacked_array.swapaxes(0, 2)
    stacked_array = fitToSize(224, stacked_array)

    print(f"Orginal size: {stacked_array.shape}")
