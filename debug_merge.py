import pandas as pd
import os

# Load data
acoustic_df = pd.read_csv("acoustic_features.csv")
meta_df = pd.read_csv("pc_gita_metadata_index.csv")[["file_path", "condition"]]

# Extract base file names for matching
meta_df["file_name"] = meta_df["file_path"].apply(lambda x: os.path.basename(x))
acoustic_df["file_name"] = acoustic_df["file_name"].apply(lambda x: os.path.basename(x))

# Print sample of both before merge
print("\n>> Acoustic Features Columns:")
print(acoustic_df.columns)
print(acoustic_df.head(2))

print("\n>> Metadata Columns:")
print(meta_df.columns)
print(meta_df.head(2))

# Attempt merge
df = pd.merge(acoustic_df, meta_df, on="file_name", how="inner")
print("\n>> After Merge:")
print(df.columns)
print(df.head(2))

# Check if 'condition' exists
if 'condition' not in df.columns:
    print("\n❌ 'condition' not found in merged dataframe.")
else:
    print("\n✅ 'condition' found. Proceed to rename it to 'label'.")
