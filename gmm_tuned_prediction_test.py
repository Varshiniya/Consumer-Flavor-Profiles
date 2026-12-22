import pandas as pd
import joblib

print("=" * 50)
print("TUNED GMM PREDICTION TEST")
print("=" * 50)

# Load saved model and scaler
gmm = joblib.load("models/gmm_tuned_model.pkl")
scaler = joblib.load("models/gmm_tuned_scaler.pkl")

# Load dataset
data = pd.read_csv("dataset/Consumer_Flavor_Profiles.csv")

# Select five records
test_data = data.drop(columns=["Consumer_ID"]).head(5)

# Standardize using saved scaler
test_scaled = scaler.transform(test_data)

# Predict segments
predictions = gmm.predict(test_scaled)

print("\nPredicted Consumer Segments:")

for i, segment in enumerate(predictions):
    print(f"Consumer {i + 1}: Segment {segment}")

print("\nPrediction test completed successfully!")