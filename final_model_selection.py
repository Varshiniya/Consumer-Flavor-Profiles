import os
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, adjusted_rand_score

# ============================================================
# FINAL MODEL SELECTION: K-MEANS vs GMM (K=4 and K=5)
# ============================================================

DATA_PATH = "outputs/feature_engineered_experiment.csv"
OUTPUT_PATH = "outputs/final_model_selection_results.csv"

TRAIN_SAMPLE_SIZE = 5000
EVALUATION_SAMPLE_SIZE = 2000
STABILITY_TRAIN_SIZE = 8000
NUMBER_OF_RUNS = 20
SILHOUETTE_SAMPLE_SIZE = 3000

RANDOM_STATE = 42

print("=" * 60)
print("FINAL MODEL SELECTION: K-MEANS vs GMM")
print("=" * 60)

# Load dataset
print("\nLoading feature-engineered dataset...")
df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

# Separate ID and numeric features
if "Consumer_ID" in df.columns:
    features = df.drop(columns=["Consumer_ID"])
else:
    features = df.copy()

features = features.select_dtypes(include=[np.number])
features = features.replace([np.inf, -np.inf], np.nan)
features = features.fillna(features.median())

print("Number of features:", features.shape[1])

# Select common training sample
sample_size = min(TRAIN_SAMPLE_SIZE, len(features))
training_sample = features.sample(
    n=sample_size,
    random_state=RANDOM_STATE
)

scaler = StandardScaler()
X_train = scaler.fit_transform(training_sample)

# Shared silhouette evaluation subset
silhouette_size = min(SILHOUETTE_SAMPLE_SIZE, len(X_train))

rng = np.random.RandomState(RANDOM_STATE)
silhouette_indices = rng.choice(
    len(X_train),
    size=silhouette_size,
    replace=False
)

X_silhouette = X_train[silhouette_indices]

results = []

# ------------------------------------------------------------
# 1. Silhouette Score and Segment Balance
# ------------------------------------------------------------

models_to_test = [
    ("K-Means", 4),
    ("K-Means", 5),
    ("GMM", 4),
    ("GMM", 5),
]

print("\n" + "=" * 60)
print("SILHOUETTE SCORE AND SEGMENT BALANCE")
print("=" * 60)

for algorithm, k in models_to_test:

    print(f"\nEvaluating {algorithm} with K={k}...")

    if algorithm == "K-Means":

        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=RANDOM_STATE
        )

        model.fit(X_train)

        labels = model.predict(X_silhouette)
        full_sample_labels = model.labels_

    else:

        model = GaussianMixture(
            n_components=k,
            covariance_type="spherical",
            n_init=3,
            random_state=RANDOM_STATE
        )

        model.fit(X_train)

        labels = model.predict(X_silhouette)
        full_sample_labels = model.predict(X_train)

    score = silhouette_score(X_silhouette, labels)

    segment_counts = pd.Series(
        full_sample_labels
    ).value_counts()

    segment_percentages = (
        segment_counts / len(full_sample_labels) * 100
    )

    smallest_segment = segment_percentages.min()
    largest_segment = segment_percentages.max()

    print(f"Silhouette Score: {score:.6f}")
    print(f"Smallest Segment: {smallest_segment:.2f}%")
    print(f"Largest Segment: {largest_segment:.2f}%")

    results.append({
        "Algorithm": algorithm,
        "Number_of_Clusters": k,
        "Silhouette_Score": score,
        "Smallest_Segment_Percentage": smallest_segment,
        "Largest_Segment_Percentage": largest_segment,
        "Average_ARI": np.nan,
        "Minimum_ARI": np.nan,
        "Maximum_ARI": np.nan,
        "ARI_Standard_Deviation": np.nan
    })

# ------------------------------------------------------------
# 2. Cluster Stability Evaluation
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("CLUSTER STABILITY EVALUATION")
print("=" * 60)

anchor_size = min(
    EVALUATION_SAMPLE_SIZE,
    len(features)
)

anchor = features.sample(
    n=anchor_size,
    random_state=RANDOM_STATE
)

remaining = features.drop(index=anchor.index)

train_size = min(
    STABILITY_TRAIN_SIZE,
    len(remaining)
)

for algorithm, k in models_to_test:

    print(f"\nEvaluating stability for {algorithm}, K={k}...")

    all_anchor_predictions = []

    for run in range(NUMBER_OF_RUNS):

        print(f"Run {run + 1}/{NUMBER_OF_RUNS}")

        run_sample = remaining.sample(
            n=train_size,
            random_state=1000 + run
        )

        run_scaler = StandardScaler()

        X_run = run_scaler.fit_transform(run_sample)
        X_anchor = run_scaler.transform(anchor)

        if algorithm == "K-Means":

            stability_model = KMeans(
                n_clusters=k,
                n_init=10,
                random_state=42 + run
            )

            stability_model.fit(X_run)

            anchor_labels = stability_model.predict(
                X_anchor
            )

        else:

            stability_model = GaussianMixture(
                n_components=k,
                covariance_type="spherical",
                n_init=3,
                random_state=42 + run
            )

            stability_model.fit(X_run)

            anchor_labels = stability_model.predict(
                X_anchor
            )

        all_anchor_predictions.append(
            anchor_labels
        )

    # Pairwise ARI comparisons
    ari_scores = []

    for i in range(len(all_anchor_predictions)):

        for j in range(i + 1, len(all_anchor_predictions)):

            ari = adjusted_rand_score(
                all_anchor_predictions[i],
                all_anchor_predictions[j]
            )

            ari_scores.append(ari)

    average_ari = np.mean(ari_scores)
    minimum_ari = np.min(ari_scores)
    maximum_ari = np.max(ari_scores)
    ari_std = np.std(ari_scores)

    print(f"Average ARI: {average_ari:.6f}")
    print(f"Minimum ARI: {minimum_ari:.6f}")
    print(f"Maximum ARI: {maximum_ari:.6f}")
    print(f"ARI Standard Deviation: {ari_std:.6f}")

    # Update results
    for result in results:

        if (
            result["Algorithm"] == algorithm
            and result["Number_of_Clusters"] == k
        ):

            result["Average_ARI"] = average_ari
            result["Minimum_ARI"] = minimum_ari
            result["Maximum_ARI"] = maximum_ari
            result["ARI_Standard_Deviation"] = ari_std

# ------------------------------------------------------------
# 3. Save Final Comparison
# ------------------------------------------------------------

results_df = pd.DataFrame(results)

os.makedirs("outputs", exist_ok=True)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n" + "=" * 60)
print("FINAL MODEL SELECTION RESULTS")
print("=" * 60)

print(
    results_df.sort_values(
        by=["Silhouette_Score", "Average_ARI"],
        ascending=False
    ).to_string(index=False)
)

print("\nResults saved to:")
print(OUTPUT_PATH)

print("\nExperiment completed successfully!")