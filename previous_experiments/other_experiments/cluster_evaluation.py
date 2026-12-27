
# ==========================================
# CLUSTER EVALUATION AND MODEL IMPROVEMENT
# ==========================================

import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score

# Project location
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_DIR / "dataset" / "Consumer_Flavor_Profiles.csv"

# Load dataset
df = pd.read_csv(DATASET_PATH)

# Separate consumer ID
features = df.drop(columns=["Consumer_ID"])

# Standardize features
scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

# Test different numbers of clusters
k_values = [2, 3, 4, 5, 6]

results = []

print("\n===================================")
print("CLUSTER MODEL EVALUATION")
print("===================================")

# Use the same sample for fair comparison
sample_size = min(5000, len(scaled_features))

rng = np.random.RandomState(42)
sample_indices = rng.choice(
    len(scaled_features),
    size=sample_size,
    replace=False
)

sample_data = scaled_features[sample_indices]

for k in k_values:

    print(f"\nTesting K = {k} ...")

    model = MiniBatchKMeans(
        n_clusters=k,
        random_state=42,
        batch_size=1024,
        n_init=10
    )

    labels = model.fit_predict(scaled_features)

    score = silhouette_score(
        sample_data,
        labels[sample_indices]
    )

    results.append({
        "Number_of_Clusters": k,
        "Silhouette_Score": round(score, 4)
    })

# Display comparison
results_df = pd.DataFrame(results)

print("\n===================================")
print("CLUSTER EVALUATION RESULTS")
print("===================================")

print(results_df.to_string(index=False))

# Best score among tested values
best_result = results_df.loc[
    results_df["Silhouette_Score"].idxmax()
]

print("\nBEST RESULT:")
print("Number of clusters:", best_result["Number_of_Clusters"])
print("Silhouette score:", best_result["Silhouette_Score"])

# Save evaluation results
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

results_df.to_csv(
    OUTPUT_DIR / "cluster_evaluation_results.csv",
    index=False
)

print("\nEvaluation results saved successfully!")
