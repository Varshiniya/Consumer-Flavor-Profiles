
# ==========================================
# CONSUMER FLAVOR PROFILES API
# ==========================================

from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException, Depends
from sqlalchemy.orm import Session

from database import Base, engine, get_db
import db_models
from schemas import ConsumerInput

from routers.auth import router as auth_router, get_current_user
from routers.profile import router as profile_router
from routers.history import router as history_router
from routers.users import router as users_router
from routers.admin import router as admin_router


# ==========================================
# DATABASE SETUP
# ==========================================

Base.metadata.create_all(bind=engine)


# ==========================================
# PROFESSIONAL SWAGGER TAG ORDER
# ==========================================

tags_metadata = [
    {
        "name": "General",
        "description": "Project overview, health status, and model information.",
    },
    {
        "name": "Authentication",
        "description": "User registration, login, logout, and secure authentication.",
    },
    {
        "name": "User Profile",
        "description": "Manage account information, preferences, and user dashboard.",
    },
    {
        "name": "ML Prediction",
        "description": "Consumer flavor segmentation using the trained GMM model.",
    },
    {
        "name": "Prediction History",
        "description": "Access prediction history and user activity records.",
    },
    {
        "name": "User Management",
        "description": "User account management operations.",
    },
    {
        "name": "Admin",
        "description": "Administrative dashboard, user management, and monitoring.",
    },
]


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Consumer Flavor Profiles API",
    description="""
# Consumer Flavor Profiles
### Intelligent Consumer Segmentation for New Product Development

Welcome to the **Consumer Flavor Profiles API**.

This machine learning-powered backend application identifies consumer
flavor preference segments and supports data-driven food product development.

## Project Overview

The application analyzes consumer flavor preference patterns and assigns
consumers to meaningful segments using a trained machine learning model.

## Core Capabilities

- **Authentication & Security** — Secure user registration, login, and JWT authentication.
- **User Profile Management** — Manage account details and personal preferences.
- **Consumer Segmentation** — Predict consumer flavor segments using machine learning.
- **Food Product Recommendations** — Provide segment-based product development insights.
- **Prediction History** — Access previous predictions and activity records.
- **Administration** — Manage users and monitor application activity.

## Machine Learning Model

| Parameter | Configuration |
|---|---|
| Algorithm | Gaussian Mixture Model (GMM) |
| Number of Segments | 5 |
| Covariance Type | Spherical |
| Preprocessing | StandardScaler |

## Project Purpose

To identify consumer flavor preference patterns and provide insights
that can guide new product development and food product innovation.

---

**API Version:** 2.0.0

**Technology Stack:** Python, FastAPI, Scikit-learn, SQLAlchemy, SQLite
    """,
    version="2.0.0",
    openapi_tags=tags_metadata,
)


# ==========================================
# ROUTER REGISTRATION
# ==========================================

# Authentication
app.include_router(auth_router)

# User profile and dashboard
app.include_router(profile_router)

# Prediction and activity history
app.include_router(history_router)

# User management
app.include_router(users_router)

# Administration
app.include_router(admin_router)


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

@app.get(
    "/",
    tags=["General"],
    summary="Project Overview",
    description="Provides basic information about the Consumer Flavor Profiles project.",
)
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

@app.get(
    "/health",
    tags=["General"],
    summary="API Health Check",
    description="Checks API status and machine learning model availability.",
)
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

@app.get(
    "/features",
    tags=["General"],
    summary="View Model Features",
    description="Returns the input features required by the GMM model.",
)
def get_features():
    return {
        "total_features": len(FEATURE_NAMES),
        "features": FEATURE_NAMES,
    }


# ==========================================
# SAMPLE INPUT
# ==========================================

@app.get(
    "/sample-input",
    tags=["General"],
    summary="Get Sample Input",
    description="Provides example input values for consumer segmentation.",
)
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
# AUTHENTICATED + DATABASE SAVING
# ==========================================

@app.post(
    "/predict",
    tags=["ML Prediction"],
    summary="Predict Consumer Flavor Segment",
    description=(
        "Predicts a consumer segment using the trained GMM model. "
        "Requires authentication and saves the prediction to user history."
    ),
)
def predict_segment(
    consumer: ConsumerInput,
    current_user: db_models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):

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

        # Save prediction history
        prediction_record = db_models.PredictionHistory(
            user_id=current_user.id,
            predicted_segment=predicted_segment,
            input_data=input_data,
            segment_probabilities=segment_probabilities,
        )

        db.add(prediction_record)

        # Record prediction activity
        activity_record = db_models.ActivityLog(
            user_id=current_user.id,
            action="CONSUMER_PREDICTION",
            details={
                "predicted_segment": predicted_segment,
            },
        )

        db.add(activity_record)

        db.commit()
        db.refresh(prediction_record)

        return {
            "message": "Consumer segmentation successful",
            "prediction_id": prediction_record.id,
            "predicted_segment": predicted_segment,
            "segment_probabilities": segment_probabilities,
            "saved_to_history": True,
        }

    except Exception as error:
        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(error)}",
        )


# ==========================================
# FOOD PRODUCT RECOMMENDATIONS
# ==========================================

@app.get(
    "/recommendations",
    tags=["ML Prediction"],
    summary="Get Food Product Recommendations",
    description=(
        "Returns food product development recommendations "
        "for the identified consumer segments."
    ),
)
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