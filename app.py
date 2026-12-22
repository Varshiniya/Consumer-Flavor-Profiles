
import pandas as pd
import joblib
from pathlib import Path

# ==========================================
# CONSUMER FLAVOR PROFILE ML APPLICATION
# ==========================================

print("=" * 55)
print(" CONSUMER FLAVOR PROFILE ML APPLICATION")
print("=" * 55)

# Project paths
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "Consumer_Flavor_Profiles.csv"
MODEL_PATH = BASE_DIR / "models" / "gmm_tuned_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "gmm_tuned_scaler.pkl"

PROFILE_PATH = BASE_DIR / "outputs" / "gmm_tuned_segment_profiles.csv"
RECOMMENDATION_PATH = BASE_DIR / "outputs" / "gmm_tuned_food_product_recommendations.csv"

# ==========================================
# LOAD DATA AND SAVED MODEL
# ==========================================

try:
    data = pd.read_csv(DATA_PATH)

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    segment_profiles = pd.read_csv(PROFILE_PATH, index_col="Segment")
    recommendations = pd.read_csv(RECOMMENDATION_PATH)

    print("\nDataset loaded successfully.")
    print("Saved GMM model loaded successfully.")
    print("Saved scaler loaded successfully.")

except FileNotFoundError as error:
    print("\nERROR: Required file not found.")
    print(error)
    raise SystemExit


# ==========================================
# PREPARE CONSUMER DATA
# ==========================================

if "Consumer_ID" not in data.columns:
    print("ERROR: Consumer_ID column not found.")
    raise SystemExit

features = data.drop(columns=["Consumer_ID"])

print("\nNumber of consumers:", len(data))
print("Number of flavor preference features:", len(features.columns))


# ==========================================
# CONSUMER INPUT
# ==========================================

consumer_id = input(
    "\nEnter a Consumer ID from the dataset: "
).strip()

consumer_rows = data[
    data["Consumer_ID"].astype(str) == consumer_id
]

if consumer_rows.empty:
    print("\nConsumer ID not found in the dataset.")
    raise SystemExit

# Get consumer preference features
consumer_features = consumer_rows.drop(columns=["Consumer_ID"])

# ==========================================
# PREDICT CONSUMER SEGMENT
# ==========================================

scaled_features = scaler.transform(consumer_features)

predicted_segment = model.predict(scaled_features)[0]

print("\n" + "=" * 55)
print(" CONSUMER PREDICTION RESULT")
print("=" * 55)

print("\nConsumer ID:", consumer_id)
print("Predicted Consumer Segment:", predicted_segment)


# ==========================================
# DISPLAY CONSUMER FLAVOR PROFILE
# ==========================================

if predicted_segment in segment_profiles.index:

    profile = segment_profiles.loc[predicted_segment]

    print("\nAverage Flavor Profile of Predicted Segment:")

    top_features = profile.sort_values(
        ascending=False
    ).head(5)

    for feature, value in top_features.items():
        print(f"{feature}: {value:.2f}")

else:
    print("\nSegment profile not available.")


# ==========================================
# FOOD PRODUCT RECOMMENDATIONS
# ==========================================

recommendation_row = recommendations[
    recommendations["Segment"] == predicted_segment
]

if not recommendation_row.empty:

    recommended_products = recommendation_row[
        "Recommended_Food_Products"
    ].iloc[0]

    print("\nRecommended Food Products:")
    print(recommended_products)

else:
    recommended_products = "No recommendations available."
    print("\nNo recommendations available for this segment.")


# ==========================================
# SAVE APPLICATION RESULT
# ==========================================

result = pd.DataFrame({
    "Consumer_ID": [consumer_id],
    "Predicted_Segment": [predicted_segment],
    "Recommended_Food_Products": [recommended_products]
})

output_path = BASE_DIR / "outputs" / "app_prediction_result.csv"

result.to_csv(output_path, index=False)

print("\nPrediction result saved successfully.")
print("File:", output_path)

print("\n" + "=" * 55)
print(" ML APPLICATION EXECUTION COMPLETED!")
print("=" * 55)
