
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.orm import Session

import db_models
import schemas
import security

from database import get_db


router = APIRouter(
    prefix="/auth",
    tags=["Authentication"],
)

bearer_scheme = HTTPBearer()


# ==========================================
# GET CURRENT AUTHENTICATED USER
# ==========================================

def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
    db: Session = Depends(get_db),
):
    token = credentials.credentials

    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication token",
        headers={"WWW-Authenticate": "Bearer"},
    )

    try:
        payload = security.decode_access_token(token)
        user_id = int(payload.get("sub"))
        token_version = payload.get("ver")

    except Exception:
        raise credentials_exception

    user = db.query(db_models.User).filter(
        db_models.User.id == user_id
    ).first()

    if user is None or not user.is_active:
        raise credentials_exception

    if token_version != user.token_version:
        raise credentials_exception

    return user


# ==========================================
# USER REGISTRATION
# ==========================================

@router.post(
    "/register",
    status_code=status.HTTP_201_CREATED,
)
def register_user(
    user_data: schemas.UserRegister,
    db: Session = Depends(get_db),
):
    existing_user = db.query(db_models.User).filter(
        db_models.User.email == user_data.email.lower()
    ).first()

    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email is already registered",
        )

    new_user = db_models.User(
        full_name=user_data.full_name,
        email=user_data.email.lower(),
        hashed_password=security.hash_password(
            user_data.password
        ),
        role="user",
    )

    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    db.add(
        db_models.ActivityLog(
            user_id=new_user.id,
            action="USER_REGISTERED",
            details={"email": new_user.email},
        )
    )

    db.commit()

    return {
        "message": "Registration successful",
        "user_id": new_user.id,
        "full_name": new_user.full_name,
        "email": new_user.email,
        "role": new_user.role,
    }


# ==========================================
# USER LOGIN
# ==========================================

@router.post("/login")
def login_user(
    login_data: schemas.UserLogin,
    db: Session = Depends(get_db),
):
    user = db.query(db_models.User).filter(
        db_models.User.email == login_data.email.lower()
    ).first()

    if (
        user is None
        or not security.verify_password(
            login_data.password,
            user.hashed_password,
        )
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Your account is inactive",
        )

    access_token = security.create_access_token(
        user_id=user.id,
        token_version=user.token_version,
    )

    db.add(
        db_models.ActivityLog(
            user_id=user.id,
            action="USER_LOGIN",
            details={"email": user.email},
        )
    )

    db.commit()

    return {
        "access_token": access_token,
        "token_type": "bearer",
        "user_id": user.id,
        "full_name": user.full_name,
        "email": user.email,
        "role": user.role,
    }


# ==========================================
# USER LOGOUT
# ==========================================

@router.post("/logout")
def logout_user(
    current_user: db_models.User = Depends(
        get_current_user
    ),
    db: Session = Depends(get_db),
):
    current_user.token_version += 1

    db.add(
        db_models.ActivityLog(
            user_id=current_user.id,
            action="USER_LOGOUT",
            details=None,
        )
    )

    db.commit()

    return {
        "message": "Logout successful"
    }
