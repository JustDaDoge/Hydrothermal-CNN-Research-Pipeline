#need hyp3_sdk and asf_search to retrieve SAR data
from hyp3_sdk import HyP3
import asf_search as asf

from shapely.geometry import shape
from shapely.wkt import dumps
import json
import os


def getIds(WKT_info):
# checkpoint file to ensure we don't lose anything
    CHECKPOINT_FILE = 'negative_id_checkpoint.json'

    # Load progress if a checkpoint exists, otherwise start from begenning
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, 'r') as file:
            burst_IDS_all = json.load(file)
        print(f"Resuming from checkpoint. Loaded {len(burst_IDS_all)} completed records.")
    else:
        burst_IDS_all = []
        print("No checkpoint found. Starting from scratch.")

    # getting all completed indices from past(if there is any)
    completed_indices = {item["index"] for item in burst_IDS_all}

    # loop through everything
    for i, WKT in enumerate(WKT_info):
        # if we already completed it just skip it
        if i in completed_indices:
            print(f"skipping indice {i}, already done")
            continue
        print(f"Processing index {i}/{len(WKT_info)}...")

        # For sentinel 1, unique ID's correlate to unique geographical position
        seen_burst_footprints = set()
        current_iteration_files = []

        try:
            burst_results = asf.geo_search(
                dataset="SLC-BURST",
                intersectsWith=WKT,
                start='2026-01-01T00:00:00Z',
                end='2026-07-01T23:59:59Z',
                # bumped slightly to ensure that we have enough unique footprints. Can change depending on project.
                maxResults=15
            )
        except Exception as e:
            print(f"API call failed at index {i}: {e}")
            print("Progress saved to checkpoint. Run the script again to resume.")
            raise e

        print(f"Amount of raw API results: {len(burst_results)}")

        for burst in burst_results:
            b_id = burst.properties['burst']['fullBurstID']

            # If we haven't seen this geographic area yet, keep it
            if b_id not in seen_burst_footprints:
                seen_burst_footprints.add(b_id)

                # Extract fileID/filename for HyP3 compatibility
                file_name = burst.properties['fileID']
                current_iteration_files.append(file_name)

            # Stop immediately once we have collected 4 geographically distinct images(changable)
            if len(current_iteration_files) == 4:
                break
        if len(current_iteration_files) > 0:
            burst_IDS_all.append({
                "burst_ids": current_iteration_files,
                "WKT": WKT,
                "index": i
            })
        else:
            print(f"WARNING: no files found for index {i}")
        print(f"Collected {len(current_iteration_files)} distinct geographic files for this WKT.")

        # 4. Save to the checkpoint file after EVERY successful iteration
        with open(CHECKPOINT_FILE, 'w') as file:
            json.dump(burst_IDS_all, file)

    print(f"\nTotal ids collected: {len(burst_IDS_all)}")
    print(burst_IDS_all)

    # 5. Clean up or copy to final file
    with open('negative_ids.json', 'w') as file:
        json.dump(burst_IDS_all, file, indent=2)

if __name__ == "__main__":
    #loading checkpoint
    with open("filtered_data_points", "r") as file:
      arid_targets = json.load(file)

    samples = []
    for feature in arid_targets["features"]:

      polygon = shape(feature["geometry"])

      samples.append({
          "WKT": dumps(polygon),
          "id": feature["properties"]["id"],
          "avg_ndvi": feature["properties"]["avg_ndvi"],
          "center_lat": feature["properties"]["center_lat"],
          "center_lon": feature["properties"]["center_lon"]
      })

    WKT_info = [sample["WKT"] for sample in samples]

    getIds(WKT_info)
