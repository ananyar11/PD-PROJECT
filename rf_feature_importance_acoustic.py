import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load acoustic features (only to get column names)
df = pd.read_csv("acoustic_features.csv")

# Drop non-feature columns to get feature names
feature_names = df.drop(columns=["file_name", "condition"]).columns.tolist()

# Load trained RF model
rf_model = joblib.load("models/random_forest_acoustic.pkl")

# Extract feature importances
importances = rf_model.feature_importances_

# Build dataframe
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

# Plot top N features
TOP_N = len(feature_names)  # show all since acoustic set is small
plt.figure(figsize=(8, 4))
sns.barplot(data=importance_df.head(TOP_N), x="Importance", y="Feature", palette="Greens_d")
plt.title("Feature Importance (Random Forest - Acoustic)")
plt.xlabel("Feature Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

# Save to CSV
importance_df.to_csv("acoustic_rf_feature_importance.csv", index=False)
