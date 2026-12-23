
import joblib
import pandas as pd

# Load the saved GMM model and scaler
model = joblib.load("models/gmm_tuned_model.pkl")
scaler = joblib.load("models/gmm_tuned_scaler.pkl")

# Load the dataset
df = pd.read_csv("dataset/Consumer_Flavor_Profiles.csv")

print("\n========== MODEL INFORMATION ==========")
print("Model type:", type(model).__name__)
print("Number of model features:", model.n_features_in_)

print("\n========== SCALER INFORMATION ==========")
print("Scaler type:", type(scaler).__name__)
print("Number of scaler features:", scaler.n_features_in_)

print("\n========== DATASET INFORMATION ==========")
print("Dataset shape:", df.shape)
print("\nDataset column names:")
print(df.columns.tolist())

print("\n========== FEATURE NAMES ==========")
if hasattr(scaler, "feature_names_in_"):
    print(scaler.feature_names_in_.tolist())
else:
    print("Feature names are not stored in the scaler.")
