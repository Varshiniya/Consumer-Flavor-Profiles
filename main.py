
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import os

# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Consumer Flavor Profile Segmentation API",
    description=(
        "An ML backend application that segments consumers "
        "based on flavor preferences and provides food product recommendations."
    ),
    version="1.0.0"
)

# ==========================================
# FILE PATHS
# ==========================================

MODEL_PATH = "models/final_gmm_k5_model.pkl"
SCALER_PATH = "models/final_gmm_k5_scaler.pkl"

DATASET_PATH = "outputs/feature_engineered_experiment.csv"

RECOMMENDATIONS_PATH = (
    "outputs/gmm_final_k5_food_product_recommendations.csv"
)



# ==========================================
# LOAD MODEL AND SCALER
# ==========================================

try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    print("Final GMM K=5 model loaded successfully.")
    print("Scaler loaded successfully.")

except Exception as e:
    raise RuntimeError(f"Error loading model or scaler: {e}")

# ==========================================
# LOAD DATASET
# ==========================================

try:
    dataset = pd.read_csv(DATASET_PATH)

    # Remove Consumer_ID before selecting model features
    if "Consumer_ID" in dataset.columns:
        feature_data = dataset.drop(columns=["Consumer_ID"])
    else:
        feature_data = dataset.copy()

    feature_names = list(feature_data.columns)

    print("Feature-engineered dataset loaded successfully.")
    print("Dataset shape:", dataset.shape)
    print("Number of features:", len(feature_names))

except Exception as e:
    raise RuntimeError(f"Error loading dataset: {e}")

# ==========================================
# INPUT DATA MODEL
# ==========================================

class ConsumerInput(BaseModel):
    Sweetness_Mean: float
    Sweetness_Variation: float

    Saltiness_Mean: float
    Saltiness_Variation: float

    Spiciness_Mean: float
    Spiciness_Variation: float

    Umami_Mean: float
    Umami_Variation: float

    Organic_Purchase_Ratio: float
    Vegan_Propensity_Score: float
    Calorie_Consciousness_Index: float
    Gluten_Free_Preference: float

    Texture_Crunchy_Affinity: float
    Texture_Smooth_Affinity: float

    Beverage_Pairing_Pref_1: float
    Beverage_Pairing_Pref_2: float
    Beverage_Pairing_Pref_3: float
    Beverage_Pairing_Pref_4: float

    Novel_Flavor_Adoption_Rate: float

# ==========================================
# ROOT ENDPOINT
# ==========================================

@app.get("/")
def home():
    return {
        "message": "Welcome to Consumer Flavor Profile Segmentation API",
        "project": "Segmenting Consumer Flavor Profiles to Guide New Product Development",
        "model": "Gaussian Mixture Model (GMM)",
        "number_of_segments": 5,
        "documentation": "/docs"
    }

# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": True,
        "scaler_loaded": True,
        "model_type": "GMM",
        "number_of_segments": 5
    }

# ==========================================
# FEATURE INFORMATION
# ==========================================

@app.get("/features")
def get_features():
    return {
        "total_features": len(feature_names),
        "features": feature_names
    }

# ==========================================
# SAMPLE INPUT
# ==========================================

@app.get("/sample-input")
def get_sample_input():
    sample = feature_data.iloc[0].to_dict()

    return {
        "message": "Sample consumer input for prediction",
        "sample_input": sample
    }

# ==========================================
# CONSUMER SEGMENT PREDICTION
# ==========================================

@app.post("/predict")
def predict_segment(consumer: ConsumerInput):

    try:
        input_data = pd.DataFrame(
            [consumer.model_dump()],
            columns=feature_names
        )

        # Standardize input features
        scaled_input = scaler.transform(input_data)

        # Predict consumer segment
        predicted_segment = int(model.predict(scaled_input)[0])

        # Calculate probabilities
        probabilities = model.predict_proba(scaled_input)[0]

        probability_result = {
            f"segment_{i}": round(float(probabilities[i]), 4)
            for i in range(len(probabilities))
        }

        return {
            "predicted_segment": predicted_segment,
            "model": "Final GMM K=5",
            "segment_probabilities": probability_result,
            "message": (
                f"The consumer belongs to Segment {predicted_segment}"
            )
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )

# ==========================================
# FOOD PRODUCT RECOMMENDATIONS
# ==========================================

@app.get("/recommendations")
def get_recommendations():

    try:
        if not os.path.exists(RECOMMENDATIONS_PATH):
            raise HTTPException(
                status_code=404,
                detail="Final recommendations file not found."
            )

        recommendations = pd.read_csv(RECOMMENDATIONS_PATH)

        return {
            "message": "Food product recommendations based on Final GMM K=5",
            "model": "Final GMM K=5",
            "total_segments": len(recommendations),
            "recommendations": recommendations.to_dict(orient="records")
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Recommendation error: {str(e)}"
        )
