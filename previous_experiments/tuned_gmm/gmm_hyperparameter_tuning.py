
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

print("=" * 50)
print("GMM HYPERPARAMETER TUNING")
print("=" * 50)

# Load dataset
data = pd.read_csv("dataset/Consumer_Flavor_Profiles.csv")

# Remove Consumer ID
X = data.drop(columns=["Consumer_ID"])

# Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Dataset loaded successfully.")
print("Standardization completed.")

# Hyperparameters to test
cluster_values = [2, 3, 4, 5, 6]
covariance_types = ["full", "tied", "diag", "spherical"]

results = []

print("\nTesting hyperparameter combinations...\n")

for k in cluster_values:

    for covariance in covariance_types:

        gmm = GaussianMixture(
            n_components=k,
            covariance_type=covariance,
            random_state=42,
            n_init=3
        )

        labels = gmm.fit_predict(X_scaled)

        score = silhouette_score(
            X_scaled,
            labels,
            sample_size=5000,
            random_state=42
        )

        results.append({
            "Number_of_Clusters": k,
            "Covariance_Type": covariance,
            "Silhouette_Score": score,
            "BIC": gmm.bic(X_scaled),
            "AIC": gmm.aic(X_scaled)
        })

        print(
            f"K = {k}, Covariance = {covariance}, "
            f"Silhouette Score = {score:.4f}"
        )

# Create results DataFrame
results_df = pd.DataFrame(results)

# Sort by Silhouette Score
results_df = results_df.sort_values(
    by="Silhouette_Score",
    ascending=False
)

# Save results
results_df.to_csv(
    "outputs/gmm_hyperparameter_tuning_results.csv",
    index=False
)

# Display best combination
best_result = results_df.iloc[0]

print("\n" + "=" * 50)
print("BEST HYPERPARAMETERS")
print("=" * 50)

print("Number of Clusters:", best_result["Number_of_Clusters"])
print("Covariance Type:", best_result["Covariance_Type"])
print("Best Silhouette Score:", best_result["Silhouette_Score"])
print("Best BIC:", best_result["BIC"])
print("Best AIC:", best_result["AIC"])

print("\nResults saved successfully!")
print("File: outputs/gmm_hyperparameter_tuning_results.csv")
