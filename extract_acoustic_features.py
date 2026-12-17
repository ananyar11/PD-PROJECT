import os
import pandas as pd
import parselmouth
from parselmouth.praat import call
from tqdm import tqdm

AUDIO_ROOT = r"D:\Speech Analytics\PD  PROJECT\PD_Project_Analysis\preprocessed_audio"
OUTPUT_CSV = r"D:\Speech Analytics\PD  PROJECT\PD_Project_Analysis\acoustic_features.csv"

data = []

for root, dirs, files in os.walk(AUDIO_ROOT):
    for file in files:
        if file.endswith(".wav"):
            full_path = os.path.join(root, file)
            condition = "PD" if "\\PD\\" in full_path.upper() else "HC"
            try:
                snd = parselmouth.Sound(full_path)

                pitch = snd.to_pitch()
                point_process = call(snd, "To PointProcess (periodic, cc)", 75, 500)

                # Acoustic features
                jitter_local = call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
                shimmer_local = call([snd, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
                hnr = call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
                mean_hnr = call(hnr, "Get mean", 0, 0)

                f0_mean = call(pitch, "Get mean", 0, 0, "Hertz")

                data.append({
                    "file_name": file,
                    "condition": condition,
                    "jitter": jitter_local,
                    "shimmer": shimmer_local,
                    "hnr": mean_hnr,
                    "f0": f0_mean
                })

            except Exception as e:
                print(f"Error in {file}: {e}")

# Save to CSV
df = pd.DataFrame(data)
df.to_csv(OUTPUT_CSV, index=False)
print(f"Saved acoustic features to: {OUTPUT_CSV}")
