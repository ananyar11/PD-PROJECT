import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load Wav2Vec2 features
df = pd.read_csv("wav2vec2_features.csv")

# Extract feature names (excluding metadata)
feature_names = df.drop(columns=["file_name", "label"]).columns.tolist()

# Load trained RF model
rf_model = joblib.load("models/random_forest_wav2vec2.pkl")


# Get feature importances
importances = rf_model.feature_importances_

# Create dataframe for plotting
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

# Plot top N features
TOP_N = 20
plt.figure(figsize=(10, 6))
sns.barplot(data=importance_df.head(TOP_N), x="Importance", y="Feature", palette="Purples_d")
plt.title(f"Top {TOP_N} Features (Random Forest - Wav2Vec2)")
plt.xlabel("Feature Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

# Save to CSV
importance_df.to_csv("wav2vec2_rf_feature_importance.csv", index=False)
