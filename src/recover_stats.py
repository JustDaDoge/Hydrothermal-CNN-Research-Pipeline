from pathlib import Path

from dataset import build_inSAR_dataloaders, build_landsat_dataloaders

DATA_DIR = Path("/content/drive/MyDrive/mining_project/data")
SPLIT_DIR = DATA_DIR / "dataset_splits"


def main():

    print("Recovering inSAR minmax normalization stats...")
    build_inSAR_dataloaders(
        DATA_DIR / "processed_inSAR_value_deduped_balanced.npy",
        DATA_DIR / "processed_inSAR_negative_deduped.npy",
        normalization="minmax",
        split_dir=SPLIT_DIR,
    )

    print("\nRecovering Landsat minmax normalization stats...")
    build_landsat_dataloaders(
        DATA_DIR / "value_landsat_nw",
        DATA_DIR / "negative_landsat_nwf",
        normalization="minmax",
        split_dir=SPLIT_DIR,
    )

    print("\nDone. Check for inSAR_minmax_stats.json / landsat_minmax_stats.json")
    print(f"in {SPLIT_DIR}")


if __name__ == "__main__":
    main()
