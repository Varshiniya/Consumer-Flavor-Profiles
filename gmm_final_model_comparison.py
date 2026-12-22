import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

print("=" * 50)
print("ORIGINAL VS TUNED GMM COMPARISON")
print("=" * 50)

# Load dataset
data = pd.read_csv("dataset/Consumer_Flavor_Profiles.csv")

# Remove Consumer ID
X = data.drop(columns=["Consumer_ID"])

# Standardize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Load original model
original_gmm = joblib.load("models/gmm_model.pkl")

# Load tuned model
tuned_gmm = joblib.load("models/gmm_tuned_model.pkl")

# Predict segments
original_labels = original_gmm.predict(X_scaled)
tuned_labels = tuned_gmm.predict(X_scaled)

# Calculate silhouette scores using same sample
original_score = silhouette_score(
    X_scaled,
    original_labels,
    sample_size=5000,
    random_state=42
)

tuned_score = silhouette_score(
    X_scaled,
    tuned_labels,
    sample_size=5000,
    random_state=42
)

# Create comparison
comparison = pd.DataFrame({
    "Model": ["Original GMM (K=2)", "Tuned GMM (K=5)"],
    "Number_of_Clusters": [2, 5],
    "Covariance_Type": [
        original_gmm.covariance_type,
        tuned_gmm.covariance_type
    ],
    "Silhouette_Score": [
        original_score,
        tuned_score
    ]
})

print("\nMODEL COMPARISON RESULTS:\n")
print(comparison)

# Save comparison
comparison.to_csv(
    "outputs/gmm_final_model_comparison.csv",
    index=False
)

print("\nComparison saved successfully!")
print("File: outputs/gmm_final_model_comparison.csv")