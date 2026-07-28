import ee
import numpy as np
import pandas as pd
import json

# Function to filter by NDVI index(Note: Wrapped because I use ee.map() later)
def add_avg_ndvi(mean_ndvi):
    def wrap(feature):
        local_vegetation = mean_ndvi.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=feature.geometry(),
            scale=250
        ).get('NDVI')

        # Return the feature with the new 'avg_ndvi' column appended
        return feature.set('avg_ndvi', local_vegetation)

def filterPointsByNDVI(data_points):
    # Convert the Pandas rows into Google Earth Engine Feature Collection
    ee_features_list = []
    half_span_km = 11
    for idx, row in data_points.iterrows():
        # Extract coordinates from the "POINT (lon lat)" string
        clean_text = row['WKT'].replace('POINT (', '').replace(')', '')

        lon, lat = map(float, clean_text.split())

        #Calculate the latitude buffer
        lat_buffer = half_span_km / 111.0

        # 1 degree of longitude narrows as you travel closer to the poles
        lon_buffer = half_span_km / (111.0 * np.cos(np.radians(lat)))

        # Calculate the bounding box edges
        min_lon = lon - lon_buffer
        max_lon = lon + lon_buffer
        min_lat = lat - lat_buffer
        max_lat = lat + lat_buffer

        # Create an ee.Geometry.Rectangle
        geom = ee.Geometry.Rectangle([min_lon, min_lat, max_lon, max_lat], proj="EPSG:4326", geodesic=False)
        feature = ee.Feature(geom, {"center_lon": lon, "center_lat": lat, "id": idx})

        # Wrap it into an ee.Feature and save to list
        ee_features_list.append(feature)

    # Convert the Python list to a native Earth Engine FeatureCollection
    minerals_ee_collection = ee.FeatureCollection(ee_features_list)

    #load ndvi collection once to reduce load
    mean_ndvi = (ee.ImageCollection("MODIS/061/MOD13Q1")
                    .select('NDVI')
                    .filterDate('2024-01-01', '2026-01-01')
                    .mean()
                )
    # Map the function over the features
    processed_collection = minerals_ee_collection.map(add_avg_ndvi(mean_ndvi))

    # Apply the filter (MODIS NDVI of 0.3 = 3000 inside the raw dataset)
    arid_targets_only = processed_collection.filter(ee.Filter.lte('avg_ndvi', 3000))

    # Get results of how much features passed the NDVI filter
    total_count = minerals_ee_collection.size().getInfo()
    filtered_count = arid_targets_only.size().getInfo()

    print(f"Original total spots: {total_count}")
    print(f"Amount of arid points left: {filtered_count}")
    print(f"Points filtered out due to heavy vegetation: {total_count - filtered_count}")

    return arid_targets_only

if __name__ == "__main__":

    ee.Authenticate()

    project_ID = "exampleprojectID"
    ee.Initialize(project=project_ID)

    #get EPSG:4326 point file which is in degrees, NOT meters
    data_points = pd.read_csv("exampleEPSG.csv")

    arid_targets = filterPointsByNDVI(data_points)

    #save the info of arid_targets, includes WKT, avg_ndvi, center lon/lat, id for each datapoint
    with open("arid_targets.json", 'w') as file:
      json.dump(arid_targets.getInfo(), file, indent=4)
