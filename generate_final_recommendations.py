
import pandas as pd
import numpy as np
import joblib

print("=" * 60)
print("IMPROVED FOOD RECOMMENDATIONS - FINAL GMM K=5")
print("=" * 60)

# Step 1: Load dataset
print("\nLoading feature-engineered dataset...")

DATASET_PATH = "outputs/feature_engineered_experiment.csv"
MODEL_PATH = "models/final_gmm_k5_model.pkl"
SCALER_PATH = "models/final_gmm_k5_scaler.pkl"

df = pd.read_csv(DATASET_PATH)

if "Consumer_ID" in df.columns:
    features = df.drop(columns=["Consumer_ID"])
else:
    features = df.copy()

print("Dataset shape:", df.shape)

# Step 2: Load final model and scaler
print("\nLoading final GMM model...")

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# Step 3: Standardize data
print("\nStandardizing features...")

scaled_features = scaler.transform(features)

# Step 4: Predict segments
print("\nPredicting consumer segments...")

df["Segment"] = model.predict(scaled_features)

print("\nSegment sizes:")
print(df["Segment"].value_counts().sort_index())

# Step 5: Calculate segment profiles
print("\nCalculating segment profiles...")

profiles = df.groupby("Segment")[features.columns].mean()

# Step 6: Generate distinct recommendations
recommendations = []

for segment_id, profile in profiles.iterrows():

    products = []

    # Sweetness
    if profile["Sweetness_Mean"] >= 5.5:
        products.append("Sweet flavored snacks")
    else:
        products.append("Mild sweetness snacks")

    # Spiciness
    if profile["Spiciness_Mean"] >= 5.5:
        products.append("Spicy food products")
    else:
        products.append("Mildly spiced food products")

    # Umami
    if profile["Umami_Mean"] >= 5.5:
        products.append("Umami-rich savory products")
    else:
        products.append("Light savory products")

    # Vegan
    if profile["Vegan_Propensity_Score"] >= 0.6:
        products.append("Vegan-friendly products")

    # Organic
    if profile["Organic_Purchase_Ratio"] >= 0.6:
        products.append("Organic food products")

    # Gluten-free
    if profile["Gluten_Free_Preference"] >= 0.6:
        products.append("Gluten-free food products")

    # Texture
    if (
        profile["Texture_Crunchy_Affinity"]
        > profile["Texture_Smooth_Affinity"]
    ):
        products.append("Crunchy texture products")
    else:
        products.append("Smooth texture products")

    # Novel flavors
    if profile["Novel_Flavor_Adoption_Rate"] >= 5.5:
        products.append("Innovative new flavor products")

    recommendations.append({
        "Segment": int(segment_id),
        "Recommended_Food_Products": ", ".join(products)
    })

# Step 7: Save recommendations
recommendations_df = pd.DataFrame(recommendations)

OUTPUT_PATH = (
    "outputs/gmm_final_k5_food_product_recommendations.csv"
)

recommendations_df.to_csv(OUTPUT_PATH, index=False)

# Step 8: Display final recommendations
print("\n" + "=" * 60)
print("IMPROVED FINAL GMM K=5 FOOD PRODUCT RECOMMENDATIONS")
print("=" * 60)

print(recommendations_df.to_string(index=False))

print("\nRecommendations saved successfully!")
print("Output file:", OUTPUT_PATH)

print("\nExperiment completed successfully!")
