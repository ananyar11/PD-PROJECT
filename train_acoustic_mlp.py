import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Load acoustic features
acoustic_df = pd.read_csv("acoustic_features.csv")
meta_df = pd.read_csv("pc_gita_metadata_index.csv")[["file_path", "condition"]]

# Normalize file names
meta_df["file_name"] = meta_df["file_path"].apply(lambda x: os.path.basename(x))
acoustic_df["file_name"] = acoustic_df["file_name"].apply(lambda x: os.path.basename(x))

# Merge
df = pd.merge(acoustic_df, meta_df, on="file_name", how="inner")
df = df.drop(columns=["condition_x", "file_path"])
df = df.rename(columns={"condition_y": "label"})

# Extract features and labels
X = df.drop(columns=["file_name", "label"]).values
y = df["label"].map({"HC": 0, "PD": 1}).values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save scaler
joblib.dump(scaler, "models/scaler_acoustic_mlp.pkl")

# Define and train MLP
mlp = MLPClassifier(hidden_layer_sizes=(128, 64), activation='relu', max_iter=500, random_state=42)
print("Training MLP (Acoustic)...")
mlp.fit(X_train_scaled, y_train)

# Evaluate
y_pred = mlp.predict(X_test_scaled)
print(classification_report(y_test, y_pred, target_names=["HC", "PD"]))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(4, 3))
sns.heatmap(cm, annot=True, fmt='d', cmap='BuGn', xticklabels=["HC", "PD"], yticklabels=["HC", "PD"])
plt.title("MLP - Confusion Matrix (Acoustic)")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.show()

# Save model
joblib.dump(mlp, "models/mlp_acoustic.pkl")
print("Saved MLP model to models/mlp_acoustic.pkl")
