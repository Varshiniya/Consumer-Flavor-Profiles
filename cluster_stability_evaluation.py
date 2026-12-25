
# ============================================================
# CLUSTER STABILITY EVALUATION - 20 REPEATED RUNS
# Project: Segmenting Consumer Flavor Profiles
# ============================================================

import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score

from itertools import combinations
from pathlib import Path

# ============================================================
# 1. FILE PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "dataset" / "Consumer_Flavor_Profiles.csv"

ENGINEERED_DATASET_PATH = (
    BASE_DIR / "outputs" / "feature_engineered_experiment.csv"
)

OUTPUT_PATH = (
    BASE_DIR / "outputs" / "cluster_stability_results_20_runs.csv"
)

# ============================================================
# 2. SETTINGS
# ============================================================

ANCHOR_SIZE = 2000
TRAINING_SAMPLE_SIZE = 8000

REPEATS = 20

N_CLUSTERS = 5
COVARIANCE_TYPE = "spherical"

MODEL_RANDOM_STATE = 42
N_INIT = 3

# ============================================================
# 3. LOAD DATASETS
# ============================================================

print("=" * 60)
print("CLUSTER STABILITY EVALUATION")
print("=" * 60)

print("\nLoading datasets...")

original_df = pd.read_csv(DATASET_PATH)

engineered_df = pd.read_csv(ENGINEERED_DATASET_PATH)

# Remove Consumer_ID from model features
original_features = original_df.drop(columns=["Consumer_ID"])

engineered_features = engineered_df.drop(columns=["Consumer_ID"])

print("\nOriginal dataset shape:", original_features.shape)

print("Engineered dataset shape:", engineered_features.shape)

# ============================================================
# 4. CREATE FIXED ANCHOR DATA
# ============================================================

print("\nPreparing fixed evaluation consumers...")

# Use the same anchor consumers for all repeated runs
anchor_indices = original_df.sample(
    n=ANCHOR_SIZE,
    random_state=42
).index

# Anchor consumers are excluded from training data
remaining_indices = original_df.index.difference(anchor_indices)

print("Fixed evaluation consumers:", ANCHOR_SIZE)

print("Training pool size:", len(remaining_indices))

print("Training sample size:", TRAINING_SAMPLE_SIZE)

print("Number of repeated runs:", REPEATS)

# ============================================================
# 5. FUNCTION TO EVALUATE MODEL STABILITY
# ============================================================

def evaluate_stability(features, model_name):

    print("\n" + "=" * 60)
    print("Evaluating:", model_name)
    print("=" * 60)

    anchor_data = features.loc[anchor_indices].to_numpy()

    predictions_list = []

    for run in range(REPEATS):

        print(f"Run {run + 1}/{REPEATS}")

        # Different training sample for every run
        training_indices = pd.Series(remaining_indices).sample(
            n=TRAINING_SAMPLE_SIZE,
            random_state=100 + run
        ).to_numpy()

        training_data = features.loc[training_indices].to_numpy()

        # Standardize features
        scaler = StandardScaler()

        training_scaled = scaler.fit_transform(training_data)

        anchor_scaled = scaler.transform(anchor_data)

        # Create and train GMM
        gmm = GaussianMixture(
            n_components=N_CLUSTERS,
            covariance_type=COVARIANCE_TYPE,
            random_state=MODEL_RANDOM_STATE,
            n_init=N_INIT
        )

        gmm.fit(training_scaled)

        # Predict the same anchor consumers
        predictions = gmm.predict(anchor_scaled)

        predictions_list.append(predictions)

    # ========================================================
    # 6. CALCULATE PAIRWISE ARI
    # ========================================================

    print("\nCalculating pairwise Adjusted Rand Index...")

    ari_scores = []

    for i, j in combinations(range(REPEATS), 2):

        ari = adjusted_rand_score(
            predictions_list[i],
            predictions_list[j]
        )

        ari_scores.append(ari)

    average_ari = np.mean(ari_scores)

    minimum_ari = np.min(ari_scores)

    maximum_ari = np.max(ari_scores)

    std_ari = np.std(ari_scores)

    # ========================================================
    # 7. DISPLAY RESULTS
    # ========================================================

    print("\n" + "-" * 50)

    print("STABILITY RESULTS:", model_name)

    print("-" * 50)

    print("Number of runs:", REPEATS)

    print("Number of pairwise comparisons:", len(ari_scores))

    print(f"Average ARI: {average_ari:.6f}")

    print(f"Minimum ARI: {minimum_ari:.6f}")

    print(f"Maximum ARI: {maximum_ari:.6f}")

    print(f"Standard Deviation: {std_ari:.6f}")

    return {
        "Model": model_name,
        "Number_of_Runs": REPEATS,
        "Pairwise_Comparisons": len(ari_scores),
        "Average_ARI": average_ari,
        "Minimum_ARI": minimum_ari,
        "Maximum_ARI": maximum_ari,
        "Standard_Deviation": std_ari
    }

# ============================================================
# 8. EVALUATE ORIGINAL GMM
# ============================================================

original_result = evaluate_stability(
    original_features,
    "Original GMM"
)

# ============================================================
# 9. EVALUATE ENGINEERED GMM
# ============================================================

engineered_result = evaluate_stability(
    engineered_features,
    "Engineered GMM"
)

# ============================================================
# 10. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame([
    original_result,
    engineered_result
])

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)

# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)

print("FINAL CLUSTER STABILITY RESULTS")

print("=" * 60)

print(results_df.to_string(index=False))

print("\nResults saved successfully!")

print("Output file:", OUTPUT_PATH)

print("\n20-run cluster stability evaluation completed.")
