import csv
import os
import shutil

# Configuration
SOURCE_FOLDER = "value_landsat_nw"  # Folder containing sample_x files
TARGET_FOLDER = "value_landsat_ndvi_strict"  # Folder to save files with value < 0.3
SOURCE_CSV = "value_success_nw.csv"           # Original CSV file
TARGET_CSV = "value_ndvi_strict.csv"  # New filtered CSV file

FILENAME_COL = "landsat_file"  # Name of the column containing filenames
VALUE_COL = "ndvi_mean"        # Name of the column containing numerical values

# Create target folder if it doesn't exist
os.makedirs(TARGET_FOLDER, exist_ok=True)

filtered_rows = []

# Read original CSV and process files
with open(SOURCE_CSV, mode="r", newline="", encoding="utf-8") as infile:
    reader = csv.DictReader(infile)
    fieldnames = reader.fieldnames

    for row in reader:
        try:
            filename = row[FILENAME_COL]
            val = float(row[VALUE_COL])

            if val < 0.3:
                src_path = os.path.join(SOURCE_FOLDER, filename)
                dst_path = os.path.join(TARGET_FOLDER, filename)

                # Copy file if it exists in the source folder
                if os.path.exists(src_path):
                    shutil.copy2(src_path, dst_path)
                    filtered_rows.append(row)
                else:
                    print(f"Warning: {filename} listed in CSV but not found in {SOURCE_FOLDER}")

        except (ValueError, KeyError) as e:
            print(f"Skipping row due to error: {e}")

# Write filtered rows to new CSV
with open(TARGET_CSV, mode="w", newline="", encoding="utf-8") as outfile:
    writer = csv.DictWriter(outfile, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(filtered_rows)

print(f"Done! Copied {len(filtered_rows)} files to '{TARGET_FOLDER}' and created '{TARGET_CSV}'.")
