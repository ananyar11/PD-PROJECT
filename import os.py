import os
import pandas as pd

#  Set your actual extracted folder path (not the ZIP!)
DATASET_PATH = r"D:\Speech Analytics\PD  PROJECT\PC-GITA_per_task_44100Hz"



data = []

# Traverse each main task folder (e.g., DDK analysis, vowels, etc.)
for task in os.listdir(DATASET_PATH):
    task_path = os.path.join(DATASET_PATH, task)
    if not os.path.isdir(task_path):
        continue
    
    for subtask in os.listdir(task_path):  # e.g., ka-ka-ka, a, i, etc.
        subtask_path = os.path.join(task_path, subtask)
        norm_path = os.path.join(subtask_path, "sin normalizar")
        if not os.path.isdir(norm_path):
            continue
        
        for condition in ["hc", "pd"]:
            cond_path = os.path.join(norm_path, condition)
            if not os.path.isdir(cond_path):
                continue
            
            for file in os.listdir(cond_path):
                if file.endswith(".wav"):
                    data.append({
                        "task": task,
                        "subtask": subtask,
                        "condition": condition.upper(),  # HC or PD
                        "file_path": os.path.join(cond_path, file)
                    })

# Create DataFrame and save
df = pd.DataFrame(data)
print(df.head())
print(f"\nTotal audio files indexed: {len(df)}")

#  Save metadata with a valid file name
output_path = r"D:\Speech Analytics\PD  PROJECT\PD_Project_Analysis\pc_gita_metadata_index.csv"

df.to_csv(output_path, index=False)
print(f"\nMetadata saved to: {output_path}")
