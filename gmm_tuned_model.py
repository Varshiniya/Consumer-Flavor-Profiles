import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

print("=" * 50)
print("TRAINING TUNED GMM MODEL")
print("=" * 50)

# Load dataset
data = pd.read_csv("dataset/Consumer_Flavor_Profiles.csv")

# Keep Consumer ID separately
consumer_ids = data["Consumer_ID"]

# Remove Consumer ID from features
X = data.drop(columns=["Consumer_ID"])

# Standardize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Data preprocessing completed.")

# Create tuned GMM model
gmm = GaussianMixture(
    n_components=5,
    covariance_type="spherical",
    random_state=42,
    n_init=3
)

# Train model
gmm.fit(X_scaled)

# Predict segments
labels = gmm.predict(X_scaled)

print("Tuned GMM model trained successfully.")

# Save tuned model
joblib.dump(gmm, "models/gmm_tuned_model.pkl")

# Save scaler
joblib.dump(scaler, "models/gmm_tuned_scaler.pkl")

# Save segmented consumers
segmented_data = data.copy()
segmented_data["Segment"] = labels

segmented_data.to_csv(
    "outputs/gmm_tuned_segmented_consumers.csv",
    index=False
)

print("\nTuned model saved successfully!")
print("Model: models/gmm_tuned_model.pkl")
print("Scaler: models/gmm_tuned_scaler.pkl")
print("Segments: outputs/gmm_tuned_segmented_consumers.csv")

print("\nSegment distribution:")
print(segmented_data["Segment"].value_counts().sort_index())

print("\nTUNED MODEL IMPLEMENTATION COMPLETED!")