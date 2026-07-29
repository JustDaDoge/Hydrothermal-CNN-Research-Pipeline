#This will crop, normalize, and stack(unw_phase, corr, and phase gradient) data
import numpy as np
from crop import crop_tif
from pathlib import Path
import pandas as pd
import rasterio

def normalize(arr):

    median = np.nanmedian(arr)

    if np.isnan(median):
        median = 0

    arr = np.nan_to_num(arr, nan=median)

    arr = arr.astype(np.float32)

    arr -= arr.min()

    if arr.max() > 0:
        arr /= arr.max()

    return arr

def get_inSAR_samples(base, datasetName, metadataName):
    base_dir = Path(base)
    unw_dir = base_dir / "unwrapped_phase"
    corr_dir = base_dir / "correlation"

    #Assuming the correct files are present inside the folders
    unw_names = sorted(file.name for file in unw_dir.iterdir() if file.is_file())
    corr_names = sorted(file.name for file in corr_dir.iterdir() if file.is_file())

    inSAR_metadata = []
    sample_list = []

    assert len(unw_names) == len(corr_names), (
        f"{len(unw_names)} unw files but "
        f"{len(corr_names)} corr files"
    )

    for i, (unw_file, corr_file) in enumerate(zip(unw_names, corr_names)):
        #verify to make sure unw_file and corr_file is matching
        corr_id = corr_file.replace("_corr.tif", "")
        unw_id = unw_file.replace("_unw_phase.tif", "")

        assert (corr_id == unw_id), "corr and unw IDS do not match"

        #Crop the unwrapped phase and corr files to a 22x22 km region. Also get the crop bounds
        crop_unw, crop_bounds, crs = crop_tif(tif_path=(unw_dir / unw_file), getbounds=True)

        crop_corr = crop_tif(tif_path=(corr_dir / corr_file))

        #calculate the phase gradient
        gy, gx = np.gradient(crop_unw)

        phase_gradient = np.sqrt(gx**2 + gy**2)

        #Normalize all data
        crop_unw = normalize(crop_unw)
        crop_corr = normalize(crop_corr)
        phase_gradient = normalize(phase_gradient)

        #create final sample, which is a 3 channel product, and append to sample_list.
        assert crop_unw.shape == crop_corr.shape #making sure shape matches
        final_sample = np.stack([crop_unw, crop_corr, phase_gradient], axis=0)
        sample_list.append(final_sample)

        #get and assemble metadata of each inSAR file
        inSAR_id = unw_file.replace("_unw_phase.tif", "")
        parts = inSAR_id.split("_")
        date1 = parts[3]
        date2 = parts[4]

        metadata = {
            "sample_num": i,
            "inSAR_id": inSAR_id,
            "date1": date1,
            "date2": date2,
            "lon_min":crop_bounds["lon_min"],
            "lat_min":crop_bounds["lat_min"],
            "lon_max":crop_bounds["lon_max"],
            "lat_max":crop_bounds["lat_max"],
            "crs": crs
        }

        inSAR_metadata.append(metadata)

    #save the .npy file with processed inSAR data
    final_dataset = np.stack(sample_list, axis=0)
    np.save(datasetName, final_dataset)

    #save metadata as csv, which is in the same order as inSAR image data above
    df_metadata = pd.DataFrame(inSAR_metadata)
    df_metadata.to_csv(metadataName, index=False)

if __name__ == "__main__":
    get_inSAR_samples("inSAR_negative_files", "processed_inSAR_negatives.npy", "negative_inSAR_metadata.csv")
