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

# Load fused features
df = pd.read_csv("fused_features.csv")

# Features & labels
X = df.drop(columns=["file_name", "label"]).values
y = df["label"].map({"HC": 0, "PD": 1}).values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save scaler
joblib.dump(scaler, "models/scaler_fused_mlp.pkl")

# Define MLP
mlp = MLPClassifier(hidden_layer_sizes=(128, 64), activation='relu', max_iter=500, random_state=42)

# Train
print("Training MLP (Fused)...")
mlp.fit(X_train_scaled, y_train)

# Evaluate
y_pred = mlp.predict(X_test_scaled)
print(classification_report(y_test, y_pred, target_names=["HC", "PD"]))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(4, 3))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=["HC", "PD"], yticklabels=["HC", "PD"])
plt.title("MLP - Confusion Matrix (Fused)")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.show()

# Save model
joblib.dump(mlp, "models/mlp_fused.pkl")
print("Saved MLP model to models/mlp_fused.pkl")
