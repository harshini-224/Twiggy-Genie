
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from sqlalchemy.orm import Session
from datetime import datetime, timezone

from app.database.connection import SessionLocal
from app.models import User, AuthToken
from app.services.security import (
    hash_password,
    verify_password,
    create_bearer_token,
    hash_token
)

router = APIRouter(prefix="/api/auth", tags=["Authentication"])

security = HTTPBearer()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class SignupRequest(BaseModel):
    name: str
    email: str
    password: str
    city: str
    address: str | None = None
    diet: str = "veg"
    allergens: list[str] = []
    budget: int = 500


class LoginRequest(BaseModel):
    email: str
    password: str


def issue_token(db, user):
    token, token_hash_value, expires_at = create_bearer_token()

    auth_token = AuthToken(
        user_id=user.id,
        token_hash=token_hash_value,
        expires_at=expires_at,
        revoked=False
    )

    db.add(auth_token)
    db.commit()

    return token, expires_at


@router.post("/signup")
def signup(data: SignupRequest, db: Session = Depends(get_db)):
    if len(data.password) < 8:
        raise HTTPException(
            status_code=400,
            detail="Password must contain at least 8 characters"
        )

    if data.diet not in ["veg", "jain", "eggetarian", "nonveg"]:
        raise HTTPException(
            status_code=400,
            detail="Invalid diet preference"
        )

    if data.budget <= 0:
        raise HTTPException(
            status_code=400,
            detail="Budget must be greater than zero"
        )

    email = data.email.strip().lower()

    existing_user = db.query(User).filter(
        User.email == email
    ).first()

    if existing_user:
        raise HTTPException(
            status_code=409,
            detail="Email already registered"
        )

    user = User(
        id=str(uuid4()),
        name=data.name.strip(),
        email=email,
        password_hash=hash_password(data.password),
        city=data.city.strip(),
        address=data.address,
        diet=data.diet,
        allergens=data.allergens,
        budget=data.budget
    )

    db.add(user)
    db.commit()
    db.refresh(user)

    token, expires_at = issue_token(db, user)

    return {
        "message": "Signup successful",
        "user_id": user.id,
        "access_token": token,
        "token_type": "bearer",
        "expires_at": expires_at
    }


@router.post("/login")
def login(data: LoginRequest, db: Session = Depends(get_db)):
    email = data.email.strip().lower()

    user = db.query(User).filter(User.email == email).first()

    if not user or not verify_password(
        data.password, user.password_hash
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password"
        )

    token, expires_at = issue_token(db, user)

    return {
        "message": "Login successful",
        "user_id": user.id,
        "access_token": token,
        "token_type": "bearer",
        "expires_at": expires_at
    }


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db)
):
    token = credentials.credentials
    token_hash_value = hash_token(token)

    auth_token = db.query(AuthToken).filter(
        AuthToken.token_hash == token_hash_value,
        AuthToken.revoked == False
    ).first()

    if not auth_token:
        raise HTTPException(
            status_code=401,
            detail="Invalid or revoked token"
        )

    if auth_token.expires_at <= datetime.now(timezone.utc):
        raise HTTPException(
            status_code=401,
            detail="Token expired. Please login again."
        )

    user = db.query(User).filter(
        User.id == auth_token.user_id
    ).first()

    if not user:
        raise HTTPException(
            status_code=401,
            detail="User not found"
        )

    return user


@router.get("/me")
def get_profile(current_user: User = Depends(get_current_user)):
    return {
        "user_id": current_user.id,
        "name": current_user.name,
        "email": current_user.email,
        "city": current_user.city,
        "address": current_user.address,
        "diet": current_user.diet,
        "allergens": current_user.allergens,
        "budget": current_user.budget
    }
