
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "Consumer_Flavor_Profiles.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

print("Loading dataset...")

# Load dataset
df = pd.read_csv(DATA_PATH)

# Separate consumer IDs and preference features
consumer_ids = df["Consumer_ID"]
features = df.drop(columns=["Consumer_ID"])

print("Dataset shape:", df.shape)
print("Standardizing consumer preferences...")

# Standardize features
scaler = StandardScaler()
X = scaler.fit_transform(features)

print("Training GMM with 2 clusters...")

# Train final GMM model
gmm = GaussianMixture(
    n_components=2,
    covariance_type="diag",
    random_state=42,
    max_iter=100,
    n_init=1,
    reg_covar=1e-5
)

segments = gmm.fit_predict(X)

# Add segment labels
segmented_df = df.copy()
segmented_df["Segment"] = segments

# Display segment sizes
print("\nCONSUMER SEGMENT SIZES")

segment_counts = segmented_df["Segment"].value_counts().sort_index()

for segment, count in segment_counts.items():
    percentage = count / len(segmented_df) * 100
    print(
        f"Segment {segment}: {count:,} consumers "
        f"({percentage:.2f}%)"
    )

# Save segmented consumers
segmented_df.to_csv(
    OUTPUT_DIR / "gmm_segmented_consumers.csv",
    index=False
)

# Save trained model and scaler
joblib.dump(gmm, MODEL_DIR / "gmm_model.pkl")
joblib.dump(scaler, MODEL_DIR / "gmm_scaler.pkl")

print("\nGMM SEGMENTATION COMPLETED!")
print("Segmented dataset saved successfully.")
print("GMM model saved successfully.")
print("Scaler saved successfully.")
