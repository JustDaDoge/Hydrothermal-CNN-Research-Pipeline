import pandas as pd

# Configuration
CSV_FILE = "negative_success_nwf.csv"
TARGET_COL = "ndvi_mean"  # Replace with your column name

# Read CSV and drop any missing/non-numeric values in the target column
df = pd.read_csv(CSV_FILE)
series = pd.to_numeric(df[TARGET_COL], errors="coerce").dropna()

# Calculate counts
less_than_005 = (series < 0.05).sum()
greater_than_03 = (series > 0.3).sum()
between_range = ((series >= 0.05) & (series <= 0.3)).sum()

# Calculate average
column_mean = series.mean()

# Display results
print(f"--- Analysis for '{TARGET_COL}' ---")
print(f"Total Rows Analyzed : {len(series)}")
print(f"Average Value       : {column_mean:.4f}")
print(f"Values < 0.05       : {less_than_005}")
print(f"Values 0.05 - 0.3   : {between_range}")
print(f"Values > 0.3        : {greater_than_03}")
