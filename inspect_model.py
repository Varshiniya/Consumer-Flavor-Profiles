
import joblib

MODEL_PATH = "models/final_gmm_k5_model.pkl"
SCALER_PATH = "models/final_gmm_k5_scaler.pkl"

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

print("\nFINAL MODEL DETAILS")
print("------------------")
print(f"Model Type: {type(model).__name__}")
print(f"Number of Clusters (K): {model.n_components}")
print(f"Covariance Type: {model.covariance_type}")
print(f"Number of Features: {model.n_features_in_}")

print("\nSCALER DETAILS")
print("--------------")
print(f"Scaler Type: {type(scaler).__name__}")
print(f"Number of Scaler Features: {scaler.n_features_in_}")

print("\nFinal GMM K=5 model and scaler loaded successfully.")
