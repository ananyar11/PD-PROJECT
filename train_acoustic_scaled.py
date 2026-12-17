import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Load acoustic features
acoustic_df = pd.read_csv("acoustic_features.csv")
meta_df = pd.read_csv("pc_gita_metadata_index.csv")[["file_path", "condition"]]

# Normalize file names for join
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

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save scaler
joblib.dump(scaler, "models/scaler_acoustic.pkl")

# Classifiers
models = {
    "Logistic Regression (Scaled)": LogisticRegression(max_iter=1000),
    "Random Forest (Scaled)": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM (Scaled)": SVC(kernel='rbf', probability=True)
}

# Train & evaluate
for name, model in models.items():
    print(f"\n===== {name} =====")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    print(classification_report(y_test, y_pred, target_names=["HC", "PD"]))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlGnBu', xticklabels=["HC", "PD"], yticklabels=["HC", "PD"])
    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.show()

    # Save model
    model_filename = f"models/{name.replace(' ', '_').replace('(', '').replace(')', '').lower()}.pkl"
    joblib.dump(model, model_filename)
    print(f"Saved model: {model_filename}")
