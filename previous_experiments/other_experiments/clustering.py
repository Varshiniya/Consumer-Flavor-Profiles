
# ==========================================
# CONSUMER FLAVOR PROFILE SEGMENTATION
# STEP 1: MINI BATCH K-MEANS CLUSTERING
# ==========================================

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score
import joblib

# Project folders
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_DIR / "dataset" / "Consumer_Flavor_Profiles.csv"
MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATASET_PATH)

# Separate consumer ID and preference features
consumer_ids = df["Consumer_ID"]
features = df.drop(columns=["Consumer_ID"])

# Standardize features
scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

# Apply MiniBatch K-Means
kmeans = MiniBatchKMeans(
    n_clusters=2,
    random_state=42,
    batch_size=1024,
    n_init=10
)

clusters = kmeans.fit_predict(scaled_features)

# Add cluster labels
df["Segment"] = clusters

# Evaluate clustering using a sample
sample_size = min(5000, len(scaled_features))
rng = np.random.RandomState(42)
sample_indices = rng.choice(
    len(scaled_features),
    size=sample_size,
    replace=False
)

silhouette = silhouette_score(
    scaled_features[sample_indices],
    clusters[sample_indices]
)

# Display results
print("\n===================================")
print("CONSUMER SEGMENTATION RESULTS")
print("===================================")

print("\nNUMBER OF CONSUMERS:")
print(len(df))

print("\nNUMBER OF SEGMENTS:")
print(df["Segment"].nunique())

print("\nSEGMENT DISTRIBUTION:")
print(df["Segment"].value_counts().sort_index())

print("\nSEGMENT PERCENTAGES:")
print(
    (df["Segment"].value_counts(normalize=True).sort_index() * 100)
    .round(2)
)

print("\nSILHOUETTE SCORE:")
print(round(silhouette, 4))

# Save segmented dataset
segmented_path = OUTPUT_DIR / "segmented_consumers.csv"
df.to_csv(segmented_path, index=False)

# Save trained model and scaler
joblib.dump(kmeans, MODEL_DIR / "kmeans_model.pkl")
joblib.dump(scaler, MODEL_DIR / "scaler.pkl")

print("\nSEGMENTED DATA SAVED TO:")
print(segmented_path)

print("\nMODEL AND SCALER SAVED SUCCESSFULLY!")
print("\nCONSUMER SEGMENTATION COMPLETED!")
