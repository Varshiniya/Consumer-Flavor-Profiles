
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy.orm import Session

import db_models
from database import get_db
from routers.auth import get_current_user


router = APIRouter(
    prefix="/admin/users",
    tags=["Admin User Management"],
)


# Request model for updating a user's role
class RoleUpdate(BaseModel):
    role: Literal["user", "admin"]


# Request model for updating a user's active status
class StatusUpdate(BaseModel):
    is_active: bool


# Admin-only access
def require_admin(
    current_user: db_models.User = Depends(get_current_user),
):
    if current_user.role != "admin":
        raise HTTPException(
            status_code=403,
            detail="Admin access required",
        )

    return current_user


# ==========================================
# LIST ALL USERS
# ==========================================

@router.get("/")
def list_users(
    admin_user: db_models.User = Depends(require_admin),
    db: Session = Depends(get_db),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    users = (
        db.query(db_models.User)
        .order_by(db_models.User.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    total_users = db.query(db_models.User).count()

    return {
        "message": "Users retrieved successfully",
        "total_users": total_users,
        "limit": limit,
        "offset": offset,
        "users": [
            {
                "id": user.id,
                "full_name": user.full_name,
                "email": user.email,
                "role": user.role,
                "is_active": user.is_active,
                "created_at": user.created_at.isoformat(),
            }
            for user in users
        ],
    }


# ==========================================
# UPDATE USER ROLE
# ==========================================

@router.put("/{user_id}/role")
def update_user_role(
    user_id: int,
    role_data: RoleUpdate,
    admin_user: db_models.User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    user = db.query(db_models.User).filter(
        db_models.User.id == user_id
    ).first()

    if user is None:
        raise HTTPException(
            status_code=404,
            detail="User not found",
        )

    if user.id == admin_user.id:
        raise HTTPException(
            status_code=400,
            detail="You cannot change your own role",
        )

    user.role = role_data.role

    db.add(
        db_models.ActivityLog(
            user_id=admin_user.id,
            action="ADMIN_ROLE_UPDATE",
            details={
                "target_user_id": user.id,
                "new_role": role_data.role,
            },
        )
    )

    db.commit()
    db.refresh(user)

    return {
        "message": "User role updated successfully",
        "user_id": user.id,
        "role": user.role,
    }


# ==========================================
# UPDATE USER ACTIVE STATUS
# ==========================================

@router.put("/{user_id}/status")
def update_user_status(
    user_id: int,
    status_data: StatusUpdate,
    admin_user: db_models.User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    user = db.query(db_models.User).filter(
        db_models.User.id == user_id
    ).first()

    if user is None:
        raise HTTPException(
            status_code=404,
            detail="User not found",
        )

    if user.id == admin_user.id:
        raise HTTPException(
            status_code=400,
            detail="You cannot deactivate your own account",
        )

    user.is_active = status_data.is_active

    db.add(
        db_models.ActivityLog(
            user_id=admin_user.id,
            action="ADMIN_USER_STATUS_UPDATE",
            details={
                "target_user_id": user.id,
                "is_active": status_data.is_active,
            },
        )
    )

    db.commit()
    db.refresh(user)

    return {
        "message": "User status updated successfully",
        "user_id": user.id,
        "is_active": user.is_active,
    }
