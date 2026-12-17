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

# Load fused features
df = pd.read_csv("fused_features.csv")

# Split features and labels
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
joblib.dump(scaler, "models/scaler_fused.pkl")

# Classifier dictionary
models = {
    "Logistic Regression (Fused)": LogisticRegression(max_iter=1000),
    "Random Forest (Fused)": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM (Fused)": SVC(kernel='rbf', probability=True)
}

# Train and evaluate
for name, model in models.items():
    print(f"\n===== {name} =====")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    print(classification_report(y_test, y_pred, target_names=["HC", "PD"]))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', xticklabels=["HC", "PD"], yticklabels=["HC", "PD"])
    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.show()

    # Save model
    model_filename = f"models/{name.replace(' ', '_').replace('(', '').replace(')', '').lower()}.pkl"
    joblib.dump(model, model_filename)
    print(f"Saved model: {model_filename}")
