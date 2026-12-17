import os
import librosa
import soundfile as sf
from tqdm import tqdm
import pandas as pd

# Load metadata
metadata_path = r"D:\Speech Analytics\PD  PROJECT\PD_Project_Analysis\pc_gita_metadata_index.csv"
df = pd.read_csv(metadata_path)

# Output directory
output_root = r"D:\Speech Analytics\PD  PROJECT\PD_Project_Analysis\preprocessed_audio"
os.makedirs(output_root, exist_ok=True)

for idx, row in tqdm(df.iterrows(), total=len(df)):
    in_path = row["file_path"]
    task = row["task"]
    subtask = row["subtask"]
    condition = row["condition"]

    try:
        # Load audio
        y, sr = librosa.load(in_path, sr=16000, mono=True)

        # Create target folder
        out_dir = os.path.join(output_root, task, subtask, condition)
        os.makedirs(out_dir, exist_ok=True)

        # Output file path
        file_name = os.path.basename(in_path)
        out_path = os.path.join(out_dir, file_name)

        # Save resampled file
        sf.write(out_path, y, 16000)

    except Exception as e:
        print(f"Error processing {in_path}: {e}")
