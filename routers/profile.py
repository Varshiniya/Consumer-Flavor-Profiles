
from security import hash_password, verify_password
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

import db_models
import schemas
from database import get_db
from routers.auth import get_current_user


router = APIRouter(
    prefix="/profile",
    tags=["User Profile"],
)


# ==========================================
# VIEW MY PROFILE
# ==========================================

@router.get("/me")
def get_my_profile(
    current_user: db_models.User = Depends(get_current_user),
):
    return {
        "user_id": current_user.id,
        "full_name": current_user.full_name,
        "email": current_user.email,
        "role": current_user.role,
        "is_active": current_user.is_active,
        "theme_preference": current_user.theme_preference,
        "created_at": current_user.created_at,
    }


# ==========================================
# UPDATE MY PROFILE
# ==========================================

@router.put("/me")
def update_my_profile(
    profile_data: schemas.ProfileUpdate,
    current_user: db_models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    existing_user = db.query(db_models.User).filter(
        db_models.User.email == profile_data.email.lower(),
        db_models.User.id != current_user.id,
    ).first()

    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email is already registered",
        )

    current_user.full_name = profile_data.full_name
    current_user.email = profile_data.email.lower()

    db.add(
        db_models.ActivityLog(
            user_id=current_user.id,
            action="PROFILE_UPDATED",
            details={
                "full_name": current_user.full_name,
                "email": current_user.email,
            },
        )
    )

    db.commit()
    db.refresh(current_user)

    return {
        "message": "Profile updated successfully",
        "user_id": current_user.id,
        "full_name": current_user.full_name,
        "email": current_user.email,
    }


# ==========================================
# CHANGE PASSWORD
# ==========================================

@router.put("/password")
def change_password(
    password_data: schemas.PasswordChange,
    current_user: db_models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    # Verify current password
    if not verify_password(
        password_data.current_password,
        current_user.hashed_password,
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Current password is incorrect",
        )

    # Check new password confirmation
    if password_data.new_password != password_data.confirm_new_password:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="New passwords do not match",
        )

    # Prevent using the same password
    if verify_password(
        password_data.new_password,
        current_user.hashed_password,
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="New password must be different from current password",
        )

    # Update password
    current_user.hashed_password = hash_password(
        password_data.new_password
    )

    # Record activity
    db.add(
        db_models.ActivityLog(
            user_id=current_user.id,
            action="PASSWORD_CHANGED",
            details={"message": "Password changed successfully"},
        )
    )

    db.commit()

    return {
        "message": "Password changed successfully"
    }


# ==========================================
# UPDATE THEME
# ==========================================

@router.put("/theme")
def update_theme(
    theme_data: schemas.ThemeUpdate,
    current_user: db_models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if theme_data.theme not in ["light", "dark"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Theme must be either light or dark",
        )

    current_user.theme_preference = theme_data.theme

    db.add(
        db_models.ActivityLog(
            user_id=current_user.id,
            action="THEME_UPDATED",
            details={"theme": theme_data.theme},
        )
    )

    db.commit()
    db.refresh(current_user)

    return {
        "message": "Theme preference updated successfully",
        "theme_preference": current_user.theme_preference,
    }


# ==========================================
# USER DASHBOARD
# ==========================================

@router.get("/dashboard")
def user_dashboard(
    current_user: db_models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    # Get all prediction records belonging to the logged-in user
    predictions = (
        db.query(db_models.PredictionHistory)
        .filter(
            db_models.PredictionHistory.user_id == current_user.id
        )
        .order_by(
            db_models.PredictionHistory.created_at.desc()
        )
        .all()
    )

    total_predictions = len(predictions)

    # Find the most frequently predicted segment
    segment_counts = {}

    for prediction in predictions:
        segment = prediction.predicted_segment
        segment_counts[segment] = segment_counts.get(segment, 0) + 1

    most_predicted_segment = (
        max(segment_counts, key=segment_counts.get)
        if segment_counts
        else None
    )

    # Get the five most recent predictions
    recent_predictions = []

    for prediction in predictions[:5]:
        recent_predictions.append({
            "prediction_id": prediction.id,
            "predicted_segment": prediction.predicted_segment,
            "created_at": (
                prediction.created_at.isoformat()
                if prediction.created_at
                else None
            ),
        })

    return {
        "message": "User dashboard retrieved successfully",
        "user": {
            "user_id": current_user.id,
            "full_name": current_user.full_name,
            "email": current_user.email,
            "role": current_user.role,
            "theme_preference": current_user.theme_preference,
        },
        "statistics": {
            "total_predictions": total_predictions,
            "most_predicted_segment": most_predicted_segment,
            "segment_distribution": segment_counts,
        },
        "recent_predictions": recent_predictions,
    }
