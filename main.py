
from pathlib import Path

from fastapi import FastAPI, Body, HTTPException
import joblib
import pandas as pd


# ==========================================
# PROJECT DIRECTORY
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "gmm_tuned_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "gmm_tuned_scaler.pkl"

DATASET_PATH = BASE_DIR / "dataset" / "Consumer_Flavor_Profiles.csv"

RECOMMENDATIONS_PATH = (
    BASE_DIR / "outputs" / "gmm_tuned_food_product_recommendations.csv"
)


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Consumer Flavor Profiles API",
    description=(
        "Backend API for consumer flavor segmentation "
        "and food product recommendations."
    ),
    version="1.0.0"
)


# ==========================================
# LOAD GMM MODEL AND SCALER
# ==========================================

model = joblib.load(MODEL_PATH)

scaler = joblib.load(SCALER_PATH)

feature_names = list(scaler.feature_names_in_)


# ==========================================
# HOME ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "message": "Welcome to Consumer Flavor Profiles API",
        "project": (
            "Segmenting Consumer Flavor Profiles "
            "to Guide New Product Development"
        ),
        "status": "Backend is running successfully"
    }


# ==========================================
# HEALTH CHECK ENDPOINT
# ==========================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "message": "The backend application is working"
    }


# ==========================================
# GET MODEL FEATURES
# ==========================================

@app.get("/features")
def get_features():

    return {
        "total_features": len(feature_names),
        "features": feature_names
    }


# ==========================================
# GET SAMPLE CONSUMER INPUT
# ==========================================

@app.get("/sample-input")
def get_sample_input():

    df = pd.read_csv(DATASET_PATH)

    sample = df[feature_names].iloc[0].to_dict()

    return {
        "message": "Sample consumer input for GMM prediction",
        "input_data": sample
    }


# ==========================================
# GMM CONSUMER SEGMENT PREDICTION
# ==========================================

@app.post("/predict")
def predict_segment(payload: dict = Body(...)):

    missing_features = [
        feature
        for feature in feature_names
        if feature not in payload
    ]

    if missing_features:

        raise HTTPException(
            status_code=400,
            detail={
                "message": "Missing required features",
                "missing_features": missing_features
            }
        )

    try:

        input_data = pd.DataFrame(
            [[payload[feature] for feature in feature_names]],
            columns=feature_names
        )

        input_data = input_data.apply(
            pd.to_numeric,
            errors="raise"
        )

        scaled_data = scaler.transform(input_data)

        predicted_segment = int(
            model.predict(scaled_data)[0]
        )

        probabilities = model.predict_proba(scaled_data)[0]

        return {
            "predicted_segment": predicted_segment,

            "segment_probabilities": {
                str(i): round(float(probability), 4)
                for i, probability in enumerate(probabilities)
            },

            "message": (
                "Consumer flavor segment predicted successfully"
            )
        }

    except (ValueError, TypeError) as error:

        raise HTTPException(
            status_code=400,
            detail=f"Invalid input values: {error}"
        )


# ==========================================
# FOOD PRODUCT RECOMMENDATIONS
# ==========================================

@app.get("/recommendations")
def get_recommendations():

    if not RECOMMENDATIONS_PATH.exists():

        raise HTTPException(
            status_code=404,
            detail=(
                "Food product recommendations file not found"
            )
        )

    recommendations = pd.read_csv(
        RECOMMENDATIONS_PATH
    )

    return {
        "message": (
            "Food product recommendations "
            "retrieved successfully"
        ),

        "total_segments": len(recommendations),

        "recommendations": recommendations.to_dict(
            orient="records"
        )
    }
