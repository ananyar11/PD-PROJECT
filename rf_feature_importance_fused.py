import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load fused feature names (excluding non-feature columns)
df = pd.read_csv("fused_features.csv")
feature_names = df.drop(columns=["file_name", "label"]).columns.tolist()

# Load trained RF model (from earlier step)
rf_model = joblib.load("models/random_forest_fused.pkl")

# Extract feature importances
importances = rf_model.feature_importances_

# Create DataFrame for sorting and plotting
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

# Plot top N important features (optional: change N)
TOP_N = 20
plt.figure(figsize=(10, 6))
sns.barplot(data=importance_df.head(TOP_N), x="Importance", y="Feature", palette="Blues_d")
plt.title(f"Top {TOP_N} Most Important Features (Random Forest - Fused)")
plt.xlabel("Feature Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

# Optional: Save as CSV
importance_df.to_csv("fused_rf_feature_importance.csv", index=False)
