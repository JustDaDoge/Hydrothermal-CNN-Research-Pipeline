import os

folder_path = "new_negative_landsat_ff_combined"

# Counts all files and subfolders in the top-level directory
total_items = len(os.listdir(folder_path))
print(f"Total items: {total_items}")
