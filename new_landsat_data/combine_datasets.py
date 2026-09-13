import shutil
from pathlib import Path
import pandas as pd


def combine_multi_csv_datasets(
    folder1: str,
    csv_list1: list[str],
    folder2: str,
    csv_list2: list[str],
    out_folder: str,
    out_csv_names: list[str],
    sample_col: str = "sample_num",
):
    path1, path2, out_p = Path(folder1), Path(folder2), Path(out_folder)
    out_p.mkdir(parents=True, exist_ok=True)

    # 1. Process Dataset 1 (Keep original sample numbers)
    dfs1 = [pd.read_csv(f) for f in csv_list1]

    # Copy files for Dataset 1
    for df in dfs1:
        for s_num in df[sample_col].unique():
            src_file = path1 / f"sample_{int(s_num)}.npy"
            dst_file = out_p / f"sample_{int(s_num)}.npy"
            if src_file.exists():
                shutil.copy2(src_file, dst_file)

    # Calculate offset based on the max sample_num across all CSVs in Dataset 1
    max_sample_1 = max(df[sample_col].max() for df in dfs1)
    offset = max_sample_1 + 1

    # 2. Process Dataset 2 (Shift sample numbers by offset)
    dfs2_updated = []
    for csv_file in csv_list2:
        df = pd.read_csv(csv_file)

        # Mapping old numbers to new numbers so each file is copied only once
        num_map = {orig: orig + offset for orig in df[sample_col].unique()}

        for orig_num, new_num in num_map.items():
            src_file = path2 / f"sample_{int(orig_num)}.npy"
            dst_file = out_p / f"sample_{int(new_num)}.npy"
            if src_file.exists():
                shutil.copy2(src_file, dst_file)

        # Update sample_num in the dataframe
        df[sample_col] = df[sample_col].map(lambda x: x + offset)
        dfs2_updated.append(df)

    # 3. Merge corresponding CSV pairs and export
    for idx in range(len(csv_list1)):
        combined_df = pd.concat([dfs1[idx], dfs2_updated[idx]], ignore_index=True)
        combined_df.to_csv(out_csv_names[idx], index=False)
        print(f"Saved {out_csv_names[idx]} with {len(combined_df)} records.")


if __name__ == "__main__":
    # Example usage:
    combine_multi_csv_datasets(
        folder1='negative_landsat_backfill',
        csv_list1=['negative_fail_backfill.csv', 'negative_success_backfill.csv'],
        folder2='negative_landsat_nwf',
        csv_list2=['negative_fail_nwf.csv', 'negative_success_nwf.csv'],
        out_folder='negative_landsat_adjusted',
        out_csv_names=['negative_fail_ff_adjusted.csv', 'negative_success_ff_adjusted.csv']
    )
