
from pathlib import Path

import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = (
    BASE_DIR / "outputs" / "feature_engineered_experiment.csv"
)

MODEL_PATH = (
    BASE_DIR / "models" / "final_gmm_k5_model.pkl"
)

SCALER_PATH = (
    BASE_DIR / "models" / "final_gmm_k5_scaler.pkl"
)


# ==========================================
# LOAD FEATURE-ENGINEERED DATASET
# ==========================================

print("Loading feature-engineered dataset...")

df = pd.read_csv(DATASET_PATH)

print("Dataset shape:", df.shape)


# ==========================================
# SELECT FEATURES
# ==========================================

if "Consumer_ID" in df.columns:
    X = df.drop(columns=["Consumer_ID"])
else:
    X = df.copy()

X = X.apply(pd.to_numeric, errors="raise")

print("Number of features:", X.shape[1])


# ==========================================
# STANDARDIZATION
# ==========================================

print("\nStandardizing features...")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# ==========================================
# TRAIN FINAL GMM MODEL
# ==========================================

print("\nTraining final GMM K=5 model...")

gmm = GaussianMixture(
    n_components=5,
    covariance_type="spherical",
    n_init=3,
    random_state=42
)

gmm.fit(X_scaled)

print("Model training completed.")


# ==========================================
# SAVE MODEL AND SCALER
# ==========================================

print("\nSaving final model and scaler...")

joblib.dump(gmm, MODEL_PATH)

joblib.dump(scaler, SCALER_PATH)

print("\nFinal model saved successfully!")

print("Model path:", MODEL_PATH)

print("Scaler path:", SCALER_PATH)


# ==========================================
# DISPLAY MODEL DETAILS
# ==========================================

print("\nFINAL MODEL DETAILS")
print("-------------------")

print("Algorithm: Gaussian Mixture Model")

print("Number of clusters: 5")

print("Covariance type: spherical")

print("Number of features:", X.shape[1])

print("Converged:", gmm.converged_)
