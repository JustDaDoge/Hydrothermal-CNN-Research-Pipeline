import pandas as pd

def extract_center_coords(df, wkt_col='WKT'):
    """Extracts center_lon and center_lat from WKT POINT strings using regex."""
    # Matches patterns like "POINT (15 20)" or "POINT(15.5 -20.3)"
    extracted = df[wkt_col].astype(str).str.extract(r'POINT\s*\(\s*([-\d.]+)\s+([-\d.]+)\s*\)')
    df['center_lon'] = pd.to_numeric(extracted[0], errors='coerce')
    df['center_lat'] = pd.to_numeric(extracted[1], errors='coerce')
    return df

# 1. Load main metadata CSV
metadata_df = pd.read_csv('lithology_matched_metadata.csv')

# 2. Load geo CSVs and extract coordinates
pos_geo = pd.read_csv('../../../../../new_landsat_data/strong_positives_geo.csv')
pos_geo = extract_center_coords(pos_geo, 'WKT')

neg_geo = pd.read_csv('../../../../../new_landsat_data/negative_points_new.csv')
neg_geo = extract_center_coords(neg_geo, 'WKT')

# 3. Create lookup mappings for coordinates
pos_coords = pos_geo.set_index('dep_id')[['center_lon', 'center_lat']]
neg_coords = neg_geo.set_index('id')[['center_lon', 'center_lat']]

# Combine lookup maps
geo_lookup = pos_coords.combine_first(neg_coords)

# 4. Merge coordinates into metadata DataFrame
metadata_df = metadata_df.merge(geo_lookup, left_on='point_id', right_index=True, how='left')

# 5. Split by label and drop 'label' and 'side' columns
value_dataset = metadata_df[metadata_df['label'] == 1].drop(columns=['label', 'side'])
negative_dataset = metadata_df[metadata_df['label'] != 1].drop(columns=['label', 'side'])

# 6. Save the output CSV files
value_dataset.to_csv('value_dataset.csv', index=False)
negative_dataset.to_csv('negative_dataset.csv', index=False)

print("Processing complete!")
print(f"Value dataset saved with {len(value_dataset)} rows.")
print(f"Negative dataset saved with {len(negative_dataset)} rows.")
