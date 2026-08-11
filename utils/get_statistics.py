import sys
from pathlib import Path
import rasterio
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

parent_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(parent_dir))

from crop import crop_tif


def get_statistics(data_path, type="inSAR"):

    if type == "inSAR":
        data = np.load(data_path)

        unw_phase = data[:, 0, :, :]
        corr = data[:, 1, :, :]
        gradient = data[:, 2, :, :]

        print(f"phase mean: {np.mean(unw_phase)}")
        print(f"phase std: {np.std(unw_phase)}")
        print(f"phase range, {np.min(unw_phase)} - {np.max(unw_phase)}")
        print(f"phase 5th percentile: {np.percentile(unw_phase, 5)}")
        print(f"phase 95th percentile: {np.percentile(unw_phase, 95)}")

        print(f"corr mean: {np.mean(corr)}")
        print(f"corr std: {np.std(corr)}")
        print(f"corr range, {np.min(corr)} - {np.max(corr)}")

        print(f"gradient mean: {np.mean(gradient)}")
        print(f"gradient std: {np.std(gradient)}")
        print(f"gradient range, {np.min(gradient)} - {np.max(gradient)}")
        print(f"gradient 5th percentile: {np.percentile(gradient, 5)}")
        print(f"gradient 95th percentile: {np.percentile(gradient, 95)}")

def crop_statistics(data_path):

    data = np.load(data_path)
    print(f"Data shape: {data.shape}")

    phase = data[:, 0]
    corr = data[:, 1]
    gradient = data[:, 2]

    for name, channel in [
        ("phase", phase),
        ("corr", corr),
        ("gradient", gradient)
    ]:

        median = np.nanmedian(channel)

        if np.isnan(median):
            median = 0

        channel = np.nan_to_num(channel, nan=median)

        channel = channel.astype(np.float32)

        crop_mean = np.mean(channel, axis=(1, 2))
        crop_std = np.std(channel, axis=(1, 2))
        crop_min = np.min(channel, axis=(1, 2))
        crop_max = np.max(channel, axis=(1, 2))
        zero_std = np.sum(crop_std == 0)

        print(f"\n{name}")
        print("mean of crop means:", np.mean(crop_mean))
        print("std of crop means:", np.std(crop_mean))
        print("mean crop std:", np.mean(crop_std))
        print("min crop std:", np.min(crop_std))
        print("max crop std:", np.max(crop_std))
        print("mean crop range:", np.mean(crop_max - crop_min))
        print("min crop range:", np.min(crop_max - crop_min))
        print("max crop range:", np.max(crop_max - crop_min))


        print(f"Zero-variance crops for {name}:", zero_std)
        print("Percentage:", zero_std / len(crop_std) * 100)

def inspect_zero_variance_crops(data_path, metadata_df, folder_name):
    data = np.load(data_path)

    phase = data[:, 0]
    corr = data[:, 1]
    gradient = data[:, 2]

    for name, channel in [
        ("phase", phase),
        ("corr", corr),
        ("gradient", gradient)
    ]:
        crop_std = np.std(channel, axis=(1, 2))
        zero_indices = np.where(crop_std == 0)[0]
        print(zero_indices)
        print(f"\n{name}")
        print(f"Zero-variance crops: {len(zero_indices)}")

        if len(zero_indices) > 0:
            values = channel[zero_indices]

            # Since each crop is constant, just inspect
            # the first pixel from each crop.
            constant_values = values[:, 0, 0]

            unique_values, counts = np.unique(
                constant_values,
                return_counts=True
            )

            print("Constant values:")
            for value, count in zip(unique_values[:20], counts[:20]):
                print(f"  {value}: {count}")

            if len(unique_values) > 20:
                print(f"... {len(unique_values) - 20} more unique values")

    idx = zero_indices[0]

    plt.imshow(phase[idx], cmap="viridis")
    plt.colorbar()
    plt.title(f"Zero-variance phase crop #{idx}")
    plt.show()

    inSAR_id = str(metadata_df.iloc[idx.item()]["inSAR_id"])
    lon_min = metadata_df.iloc[idx.item()]["lon_min"]
    lat_min = metadata_df.iloc[idx.item()]["lat_min"]
    lon_max = metadata_df.iloc[idx.item()]["lon_max"]
    lat_max = metadata_df.iloc[idx.item()]["lat_max"]

    unw_path = parent_dir / folder_name / "unwrapped_phase" / (inSAR_id + "_unw_phase.tif")

    with rasterio.open(unw_path) as src:
        cropped = crop_tif(src, ((lon_min+lon_max) / 2), ((lat_min+lat_max) / 2), crop_size=8000)
        plt.imshow(cropped, cmap="viridis")
        plt.colorbar()
        plt.title(f"Original image #{idx}")
        plt.show()
if __name__ == "__main__":
    print("Value statistics")

    meta_data_df = pd.read_csv(parent_dir / "new_inSAR_data" / "processed_inSAR_value_metadata_sc.csv")

    crop_statistics(
        parent_dir / "new_inSAR_data" / "processed_inSAR_value_sc.npy",
    )

    meta_data_df = pd.read_csv(parent_dir / "new_inSAR_data" / "processed_inSAR_negative_metadata_sc.csv")

    print("\nNegative statistics")
    crop_statistics(
        parent_dir / "new_inSAR_data" / "processed_inSAR_negative_sc.npy",
    )
