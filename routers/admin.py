
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

import db_models
from database import get_db
from routers.users import require_admin


router = APIRouter(
    prefix="/admin",
    tags=["Admin Dashboard"],
)


# ==========================================
# ADMIN DASHBOARD
# ==========================================

@router.get("/dashboard")
def get_admin_dashboard(
    admin_user: db_models.User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    total_users = db.query(db_models.User).count()

    total_predictions = db.query(
        db_models.PredictionHistory
    ).count()

    total_activities = db.query(
        db_models.ActivityLog
    ).count()

    return {
        "message": "Admin dashboard data retrieved successfully",
        "admin_user": admin_user.email,
        "statistics": {
            "total_users": total_users,
            "total_predictions": total_predictions,
            "total_activities": total_activities,
        },
    }


# ==========================================
# ADMIN ACTIVITY LOGS
# ==========================================

@router.get("/activity-logs")
def get_admin_activity_logs(
    admin_user: db_models.User = Depends(require_admin),
    db: Session = Depends(get_db),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    total_logs = db.query(
        db_models.ActivityLog
    ).count()

    logs = (
        db.query(
            db_models.ActivityLog,
            db_models.User.email,
        )
        .outerjoin(
            db_models.User,
            db_models.ActivityLog.user_id == db_models.User.id,
        )
        .order_by(
            db_models.ActivityLog.created_at.desc()
        )
        .offset(offset)
        .limit(limit)
        .all()
    )

    activity_log_list = []

    for log, user_email in logs:
        activity_log_list.append({
            "id": log.id,
            "user_id": log.user_id,
            "user_email": user_email,
            "action": log.action,
            "details": log.details,
            "created_at": (
                log.created_at.isoformat()
                if log.created_at
                else None
            ),
        })

    return {
        "message": "Activity logs retrieved successfully",
        "total_logs": total_logs,
        "limit": limit,
        "offset": offset,
        "activity_logs": activity_log_list,
    }


# ==========================================
# ADMIN VIEW ALL PREDICTIONS
# ==========================================

@router.get("/predictions")
def get_all_predictions(
    admin_user: db_models.User = Depends(require_admin),
    db: Session = Depends(get_db),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    total_predictions = db.query(
        db_models.PredictionHistory
    ).count()

    predictions = (
        db.query(
            db_models.PredictionHistory,
            db_models.User.email,
        )
        .join(
            db_models.User,
            db_models.PredictionHistory.user_id == db_models.User.id,
        )
        .order_by(
            db_models.PredictionHistory.created_at.desc()
        )
        .offset(offset)
        .limit(limit)
        .all()
    )

    prediction_list = []

    for prediction, user_email in predictions:
        prediction_list.append({
            "prediction_id": prediction.id,
            "user_id": prediction.user_id,
            "user_email": user_email,
            "predicted_segment": prediction.predicted_segment,
            "input_data": prediction.input_data,
            "segment_probabilities": prediction.segment_probabilities,
            "created_at": (
                prediction.created_at.isoformat()
                if prediction.created_at
                else None
            ),
        })

    return {
        "message": "All prediction records retrieved successfully",
        "total_predictions": total_predictions,
        "limit": limit,
        "offset": offset,
        "predictions": prediction_list,
    }
