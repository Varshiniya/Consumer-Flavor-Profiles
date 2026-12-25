
# feature_engineering_experiment.py

from pathlib import Path
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

# Set project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "Consumer_Flavor_Profiles.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# Load the original dataset
df = pd.read_csv(DATA_PATH)

print("Original Dataset Shape:", df.shape)

# Define flavor feature groups
groups = {
    "Sweetness": [f"Sweetness_Affinity_{i}" for i in range(1, 6)],
    "Saltiness": [f"Saltiness_Affinity_{i}" for i in range(1, 6)],
    "Spiciness": [f"Spiciness_Tolerance_{i}" for i in range(1, 6)],
    "Umami": [f"Umami_Preference_{i}" for i in range(1, 6)]
}

# Check whether all required columns exist
missing_columns = [
    column
    for columns in groups.values()
    for column in columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

# Create a separate experimental dataset
engineered = pd.DataFrame(index=df.index)

# Create mean and variation features for each flavor group
for group_name, columns in groups.items():

    engineered[f"{group_name}_Mean"] = df[columns].mean(axis=1)

    engineered[f"{group_name}_Variation"] = df[columns].std(
        axis=1,
        ddof=0
    )

# Identify original flavor columns
group_columns = [
    column
    for columns in groups.values()
    for column in columns
]

# Retain all remaining numerical features
other_features = [
    column
    for column in df.columns
    if column != "Consumer_ID"
    and column not in group_columns
]

engineered[other_features] = df[other_features]

# Retain Consumer_ID for identification only
engineered.insert(0, "Consumer_ID", df["Consumer_ID"])

# Save the experimental dataset
output_path = OUTPUT_DIR / "feature_engineered_experiment.csv"

engineered.to_csv(output_path, index=False)

print("\nEngineered Dataset Shape:", engineered.shape)

# Select model features
feature_columns = [
    column
    for column in engineered.columns
    if column != "Consumer_ID"
]

X = engineered[feature_columns]

print("\nNumber of Model Features:", len(feature_columns))

print("\nEngineered Feature Names:")
for name in feature_columns:
    print(name)

print("\nExperimental dataset saved at:")
print(output_path)

# Take a reproducible sample of 10,000 consumers
sample_size = min(10000, len(X))

sample = X.sample(
    n=sample_size,
    random_state=42
)

# Scale the features
scaler = StandardScaler()

X_scaled = scaler.fit_transform(sample)

# Apply GMM with 5 segments
gmm = GaussianMixture(
    n_components=5,
    covariance_type="spherical",
    random_state=42,
    n_init=3
)

# Generate cluster labels
labels = gmm.fit_predict(X_scaled)

# Calculate Silhouette Score
score = silhouette_score(
    X_scaled,
    labels
)

print("\n====================================")
print("FEATURE ENGINEERING EXPERIMENT")
print("====================================")

print("\nExperimental GMM Silhouette Score:")
print(round(score, 6))

print("\nSample Segment Sizes:")

segment_sizes = pd.Series(labels).value_counts().sort_index()

print(segment_sizes)

print("\nExperiment completed successfully.")

print("\nIMPORTANT:")
print("This is an experimental model.")
print("The existing tuned GMM model is not modified.")

