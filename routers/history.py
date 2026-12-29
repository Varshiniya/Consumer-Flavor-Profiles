
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

import db_models
from database import get_db
from routers.auth import get_current_user


router = APIRouter(
    prefix="/history",
    tags=["Prediction History"],
)


# ==========================================
# GET USER PREDICTION HISTORY
# ==========================================

@router.get("/")
def get_prediction_history(
    current_user: db_models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    predictions = (
        db.query(db_models.PredictionHistory)
        .filter(
            db_models.PredictionHistory.user_id == current_user.id
        )
        .order_by(
            db_models.PredictionHistory.created_at.desc()
        )
        .offset(offset)
        .limit(limit)
        .all()
    )

    total_predictions = (
        db.query(db_models.PredictionHistory)
        .filter(
            db_models.PredictionHistory.user_id == current_user.id
        )
        .count()
    )

    return {
        "message": "Prediction history retrieved successfully",
        "user_id": current_user.id,
        "total_predictions": total_predictions,
        "limit": limit,
        "offset": offset,
        "history": [
            {
                "prediction_id": prediction.id,
                "predicted_segment": prediction.predicted_segment,
                "input_data": prediction.input_data,
                "segment_probabilities": prediction.segment_probabilities,
                "created_at": (
                    prediction.created_at.isoformat()
                    if prediction.created_at
                    else None
                ),
            }
            for prediction in predictions
        ],
    }


# ==========================================
# GET MY ACTIVITY LOGS
# ==========================================

@router.get("/activity")
def get_my_activity_logs(
    current_user: db_models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    total_activities = (
        db.query(db_models.ActivityLog)
        .filter(
            db_models.ActivityLog.user_id == current_user.id
        )
        .count()
    )

    activities = (
        db.query(db_models.ActivityLog)
        .filter(
            db_models.ActivityLog.user_id == current_user.id
        )
        .order_by(
            db_models.ActivityLog.created_at.desc()
        )
        .offset(offset)
        .limit(limit)
        .all()
    )

    activity_list = []

    for activity in activities:
        activity_list.append({
            "activity_id": activity.id,
            "action": activity.action,
            "details": activity.details,
            "created_at": (
                activity.created_at.isoformat()
                if activity.created_at
                else None
            ),
        })

    return {
        "message": "Your activity logs retrieved successfully",
        "user_id": current_user.id,
        "total_activities": total_activities,
        "limit": limit,
        "offset": offset,
        "activities": activity_list,
    }
