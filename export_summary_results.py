import pandas as pd

# Manually enter results (update these if needed)
results = [
    {"Model": "Logistic Regression", "Feature Type": "Acoustic", "Accuracy (%)": 58.0},
    {"Model": "Random Forest",       "Feature Type": "Acoustic", "Accuracy (%)": 68.0},
    {"Model": "SVM",                 "Feature Type": "Acoustic", "Accuracy (%)": 64.0},

    {"Model": "Logistic Regression", "Feature Type": "Wav2Vec2", "Accuracy (%)": 70.0},
    {"Model": "Random Forest",       "Feature Type": "Wav2Vec2", "Accuracy (%)": 61.0},
    {"Model": "SVM",                 "Feature Type": "Wav2Vec2", "Accuracy (%)": 64.0},

    {"Model": "Logistic Regression", "Feature Type": "Fused",    "Accuracy (%)": 70.0},
    {"Model": "Random Forest",       "Feature Type": "Fused",    "Accuracy (%)": 61.0},
    {"Model": "SVM",                 "Feature Type": "Fused",    "Accuracy (%)": 64.0},
]

# Convert to DataFrame
df = pd.DataFrame(results)

# Save to CSV
df.to_csv("summary_results.csv", index=False)
print(" Saved summary to summary_results.csv")
