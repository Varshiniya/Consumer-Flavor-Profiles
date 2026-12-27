
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "Consumer_Flavor_Profiles.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

print("Loading dataset...")

# Load dataset
df = pd.read_csv(DATA_PATH)
features = df.drop(columns=["Consumer_ID"])

# Standardize all features
scaler = StandardScaler()
X = scaler.fit_transform(features)

# Select the same 10,000 records for both models
rng = np.random.RandomState(42)
sample_size = min(10000, len(X))
indices = rng.choice(len(X), size=sample_size, replace=False)
X_sample = X[indices]

results = []

print("\nComparing MiniBatchKMeans and GMM...")

for k in [2, 3, 4, 5, 6]:

    print(f"\nTesting {k} clusters...")

    # MiniBatchKMeans
    kmeans = MiniBatchKMeans(
        n_clusters=k,
        random_state=42,
        batch_size=1024,
        n_init=10
    )

    kmeans_labels = kmeans.fit_predict(X_sample)

    kmeans_score = silhouette_score(
        X_sample,
        kmeans_labels,
        sample_size=min(5000, sample_size),
        random_state=42
    )

    # Gaussian Mixture Model
    gmm = GaussianMixture(
        n_components=k,
        covariance_type="diag",
        random_state=42,
        max_iter=100,
        n_init=1,
        reg_covar=1e-5
    )

    gmm_labels = gmm.fit_predict(X_sample)

    gmm_score = silhouette_score(
        X_sample,
        gmm_labels,
        sample_size=min(5000, sample_size),
        random_state=42
    )

    results.append({
        "Clusters": k,
        "MiniBatchKMeans_Score": kmeans_score,
        "GMM_Score": gmm_score,
        "GMM_Converged": gmm.converged_
    })

    print("MiniBatchKMeans:", round(kmeans_score, 4))
    print("GMM:", round(gmm_score, 4))

# Save comparison
results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "model_comparison_results.csv",
    index=False
)

print("\nFINAL MODEL COMPARISON")
print(results_df.to_string(index=False))

print("\nMODEL COMPARISON COMPLETED!")
