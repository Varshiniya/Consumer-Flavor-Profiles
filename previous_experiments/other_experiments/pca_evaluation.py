
# ==========================================
# PCA-BASED CLUSTERING EVALUATION
# ==========================================

import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score

# Project location
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_DIR / "dataset" / "Consumer_Flavor_Profiles.csv"

# Load dataset
df = pd.read_csv(DATASET_PATH)

# Remove Consumer ID
features = df.drop(columns=["Consumer_ID"])

# Standardize features
scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

# Create PCA model
pca = PCA(n_components=0.95, random_state=42)

pca_features = pca.fit_transform(scaled_features)

print("\n===================================")
print("PCA ANALYSIS")
print("===================================")

print("\nORIGINAL NUMBER OF FEATURES:")
print(scaled_features.shape[1])

print("\nNUMBER OF PCA COMPONENTS:")
print(pca_features.shape[1])

print("\nVARIANCE RETAINED:")
print(round(pca.explained_variance_ratio_.sum() * 100, 2), "%")

# Use same sample for fair comparison
sample_size = min(5000, len(scaled_features))

rng = np.random.RandomState(42)
sample_indices = rng.choice(
    len(scaled_features),
    size=sample_size,
    replace=False
)

# Test different cluster counts
results = []

for k in [2, 3, 4, 5, 6]:

    print(f"\nTesting PCA clustering K = {k} ...")

    model = MiniBatchKMeans(
        n_clusters=k,
        random_state=42,
        batch_size=1024,
        n_init=10
    )

    labels = model.fit_predict(pca_features)

    score = silhouette_score(
        pca_features[sample_indices],
        labels[sample_indices]
    )

    results.append({
        "Number_of_Clusters": k,
        "Silhouette_Score": round(score, 4)
    })

# Display results
results_df = pd.DataFrame(results)

print("\n===================================")
print("PCA CLUSTERING RESULTS")
print("===================================")

print(results_df.to_string(index=False))

# Best result
best_result = results_df.loc[
    results_df["Silhouette_Score"].idxmax()
]

print("\nBEST PCA RESULT:")
print("Number of clusters:", best_result["Number_of_Clusters"])
print("Silhouette score:", best_result["Silhouette_Score"])

# Save results
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

results_df.to_csv(
    OUTPUT_DIR / "pca_evaluation_results.csv",
    index=False
)

print("\nPCA RESULTS SAVED SUCCESSFULLY!")
print("\nPCA EVALUATION COMPLETED!")
