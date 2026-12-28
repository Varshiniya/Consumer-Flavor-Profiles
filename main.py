
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException

from database import Base, engine
import db_models

from schemas import ConsumerInput

from routers.auth import router as auth_router
from routers.profile import router as profile_router


# ==========================================
# DATABASE SETUP
# ==========================================

Base.metadata.create_all(bind=engine)


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Consumer Flavor Profiles API",
    description="""
    Backend application for the project:

    **Segmenting Consumer Flavor Profiles to Guide New Product Development**

    This API provides user authentication, profile management,
    consumer flavor segmentation, and food product recommendations.

    Final ML model: Gaussian Mixture Model (GMM), K=5, spherical.
    """,
    version="2.0.0",
)


# ==========================================
# ROUTER REGISTRATION
# ==========================================

app.include_router(auth_router)
app.include_router(profile_router)


# ==========================================
# MODEL AND DATASET PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "final_gmm_k5_model.pkl"

SCALER_PATH = BASE_DIR / "models" / "final_gmm_k5_scaler.pkl"

DATASET_PATH = BASE_DIR / "outputs" / "feature_engineered_experiment.csv"

RECOMMENDATIONS_PATH = (
    BASE_DIR
    / "outputs"
    / "gmm_final_k5_food_product_recommendations.csv"
)


# ==========================================
# LOAD FINAL GMM MODEL AND SCALER
# ==========================================

try:
    gmm_model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    model_loaded = True
    scaler_loaded = True

except Exception as error:
    gmm_model = None
    scaler = None

    model_loaded = False
    scaler_loaded = False

    print(f"Model loading error: {error}")


# ==========================================
# FINAL MODEL FEATURES - 19 FEATURES
# ==========================================

FEATURE_NAMES = [
    "Sweetness_Mean",
    "Sweetness_Variation",
    "Saltiness_Mean",
    "Saltiness_Variation",
    "Spiciness_Mean",
    "Spiciness_Variation",
    "Umami_Mean",
    "Umami_Variation",
    "Organic_Purchase_Ratio",
    "Vegan_Propensity_Score",
    "Calorie_Consciousness_Index",
    "Gluten_Free_Preference",
    "Texture_Crunchy_Affinity",
    "Texture_Smooth_Affinity",
    "Beverage_Pairing_Pref_1",
    "Beverage_Pairing_Pref_2",
    "Beverage_Pairing_Pref_3",
    "Beverage_Pairing_Pref_4",
    "Novel_Flavor_Adoption_Rate",
]


# ==========================================
# ROOT ENDPOINT
# ==========================================

@app.get("/")
def home():
    return {
        "message": "Welcome to Consumer Flavor Profiles API",
        "project_title": (
            "Segmenting Consumer Flavor Profiles "
            "to Guide New Product Development"
        ),
        "version": app.version,
        "model": "Gaussian Mixture Model",
        "number_of_segments": 5,
        "model_type": "spherical",
        "documentation": "/docs",
    }


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model_loaded,
        "scaler_loaded": scaler_loaded,
        "database": "configured",
    }


# ==========================================
# FEATURE INFORMATION
# ==========================================

@app.get("/features")
def get_features():
    return {
        "total_features": len(FEATURE_NAMES),
        "features": FEATURE_NAMES,
    }


# ==========================================
# SAMPLE INPUT
# ==========================================

@app.get("/sample-input")
def get_sample_input():
    sample = {
        "Sweetness_Mean": 5.0,
        "Sweetness_Variation": 1.0,
        "Saltiness_Mean": 5.0,
        "Saltiness_Variation": 1.0,
        "Spiciness_Mean": 5.0,
        "Spiciness_Variation": 1.0,
        "Umami_Mean": 5.0,
        "Umami_Variation": 1.0,
        "Organic_Purchase_Ratio": 0.5,
        "Vegan_Propensity_Score": 0.5,
        "Calorie_Consciousness_Index": 0.5,
        "Gluten_Free_Preference": 0.5,
        "Texture_Crunchy_Affinity": 5.0,
        "Texture_Smooth_Affinity": 5.0,
        "Beverage_Pairing_Pref_1": 0.5,
        "Beverage_Pairing_Pref_2": 0.5,
        "Beverage_Pairing_Pref_3": 0.5,
        "Beverage_Pairing_Pref_4": 0.5,
        "Novel_Flavor_Adoption_Rate": 0.5,
    }

    return sample


# ==========================================
# CONSUMER SEGMENT PREDICTION
# ==========================================

@app.post("/predict")
def predict_segment(consumer: ConsumerInput):

    if not model_loaded or not scaler_loaded:
        raise HTTPException(
            status_code=500,
            detail="Final GMM model or scaler is not loaded",
        )

    try:
        input_data = consumer.model_dump()

        input_df = pd.DataFrame(
            [input_data],
            columns=FEATURE_NAMES,
        )

        scaled_data = scaler.transform(input_df)

        predicted_segment = int(
            gmm_model.predict(scaled_data)[0]
        )

        probabilities = gmm_model.predict_proba(
            scaled_data
        )[0]

        segment_probabilities = {
            int(index): round(float(probability), 4)
            for index, probability in enumerate(probabilities)
        }

        return {
            "message": "Consumer segmentation successful",
            "predicted_segment": predicted_segment,
            "segment_probabilities": segment_probabilities,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(error)}",
        )


# ==========================================
# FOOD PRODUCT RECOMMENDATIONS
# ==========================================

@app.get("/recommendations")
def get_recommendations():

    if not RECOMMENDATIONS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Recommendations file not found",
        )

    try:
        recommendations_df = pd.read_csv(
            RECOMMENDATIONS_PATH
        )

        recommendations = recommendations_df.to_dict(
            orient="records"
        )

        return {
            "message": "Food product recommendations retrieved successfully",
            "total_segments": 5,
            "recommendations": recommendations,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Recommendations error: {str(error)}",
        )
