
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

# Project folders
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "Consumer_Flavor_Profiles.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

print("Loading dataset...")

# Load dataset
df = pd.read_csv(DATA_PATH)

# Remove Consumer_ID from clustering features
features = df.drop(columns=["Consumer_ID"])

# Standardize features
scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

# Select a random sample for faster GMM evaluation
rng = np.random.RandomState(42)
sample_size = min(10000, len(scaled_features))
sample_indices = rng.choice(
    len(scaled_features),
    size=sample_size,
    replace=False
)
X_sample = scaled_features[sample_indices]

print("Sample size:", sample_size)
print("\nStarting GMM evaluation...")

results = []

# Test different numbers of clusters
for k in [2, 3, 4, 5, 6]:

    print(f"\nTesting GMM with {k} components...")

    gmm = GaussianMixture(
        n_components=k,
        covariance_type="diag",
        random_state=42,
        max_iter=100,
        n_init=1,
        reg_covar=1e-5
    )

    labels = gmm.fit_predict(X_sample)

    # Calculate silhouette score
    if len(np.unique(labels)) > 1:
        score = silhouette_score(
            X_sample,
            labels,
            sample_size=min(5000, sample_size),
            random_state=42
        )
    else:
        score = -1

    results.append({
        "Number_of_Clusters": k,
        "Silhouette_Score": score,
        "Converged": gmm.converged_,
        "Iterations": gmm.n_iter_
    })

    print("Silhouette Score:", round(score, 4))
    print("Converged:", gmm.converged_)

# Save results
results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "gmm_evaluation_results.csv",
    index=False
)

print("\nGMM EVALUATION RESULTS")
print(results_df.to_string(index=False))

print("\nResults saved successfully!")
