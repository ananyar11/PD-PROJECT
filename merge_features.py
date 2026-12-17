import pandas as pd

# Load both feature files
wav2vec_df = pd.read_csv("wav2vec2_features.csv")
acoustic_df = pd.read_csv("acoustic_features.csv")

# Rename 'condition' to 'label' in acoustic features to match
acoustic_df = acoustic_df.rename(columns={"condition": "label"})

# Merge on file name and label
merged_df = pd.merge(wav2vec_df, acoustic_df, on=["file_name", "label"], how="inner")

# Save merged features
merged_df.to_csv("fused_features.csv", index=False)
print("Saved fused feature file to: fused_features.csv")
print(f"Final shape: {merged_df.shape}")
