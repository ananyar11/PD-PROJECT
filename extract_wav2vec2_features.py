import os
import torch
import librosa
import pandas as pd
from tqdm import tqdm
from transformers import Wav2Vec2Processor, Wav2Vec2Model

# Set paths
AUDIO_ROOT = r"D:\Speech Analytics\PD  PROJECT\PD_Project_Analysis\preprocessed_audio"
OUTPUT_CSV = r"D:\Speech Analytics\PD  PROJECT\PD_Project_Analysis\wav2vec2_features.csv"

# Load model and processor
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h")
model.eval()
device = torch.device("cpu")
model.to(device)

# Gather all audio files
file_records = []
for root, dirs, files in os.walk(AUDIO_ROOT):
    for file in files:
        if file.endswith(".wav"):
            full_path = os.path.join(root, file)
            condition = "PD" if "\\PD\\" in full_path.upper() else "HC"
            file_records.append((full_path, file, condition))

# Extract features
records = []

for path, filename, label in tqdm(file_records):
    try:
        y, sr = librosa.load(path, sr=16000)
        inputs = processor(y, sampling_rate=16000, return_tensors="pt", padding=True)
        with torch.no_grad():
            outputs = model(**inputs)
            hidden_states = outputs.last_hidden_state
        vector = torch.mean(hidden_states, dim=1).squeeze().cpu().numpy()
        record = {"file_name": filename, "label": label}
        record.update({f"feat_{i}": v for i, v in enumerate(vector)})
        records.append(record)

    except Exception as e:
        print(f"Error processing {path}: {e}")

# Save as CSV
df = pd.DataFrame(records)
df.to_csv(OUTPUT_CSV, index=False)
print(f"Saved updated Wav2Vec2 features to: {OUTPUT_CSV}")
