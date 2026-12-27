
import os
import time
from collections import deque
from threading import Lock
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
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

_DEMO_LOGIN_WINDOW_SECONDS = 60
_DEMO_LOGIN_MAX_REQUESTS = 5
_demo_login_attempts: dict[str, deque[float]] = {}
_demo_login_lock = Lock()


def is_demo_login_enabled() -> bool:
    """Demo login is opt-in and fails closed for unset or invalid values."""
    return (os.getenv("DEMO_LOGIN_ENABLED") or "").strip().lower() == "true"


def enforce_demo_login_rate_limit(client_host: str) -> None:
    """Allow at most five demo account creations per client per minute."""
    now = time.monotonic()
    cutoff = now - _DEMO_LOGIN_WINDOW_SECONDS
    with _demo_login_lock:
        attempts = _demo_login_attempts.setdefault(client_host, deque())
        while attempts and attempts[0] <= cutoff:
            attempts.popleft()
        if len(attempts) >= _DEMO_LOGIN_MAX_REQUESTS:
            retry_after = max(1, int(_DEMO_LOGIN_WINDOW_SECONDS - (now - attempts[0])))
            raise HTTPException(
                status_code=429,
                detail="Demo login rate limit reached. Please try again shortly.",
                headers={"Retry-After": str(retry_after)},
            )
        attempts.append(now)

        # Expire other clients too so the address map stays bounded over time.
        for host, queue in list(_demo_login_attempts.items()):
            while queue and queue[0] <= cutoff:
                queue.popleft()
            if not queue:
                _demo_login_attempts.pop(host, None)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_demo_db(request: Request):
    """Gate demo session creation before opening a database connection."""
    if not is_demo_login_enabled():
        raise HTTPException(status_code=404, detail="Demo login is disabled.")
    client_host = request.client.host if request.client else "unknown"
    enforce_demo_login_rate_limit(client_host)
    yield from get_db()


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


@router.post("/demo")
def demo_login(db: Session = Depends(get_demo_db)):
    user_id = str(uuid4())
    user = User(
        id=user_id,
        name="Twiggy Demo User",
        email=f"demo-{user_id}@twiggy.local",
        password_hash=hash_password(str(uuid4())),
        city="Hyderabad",
        address=None,
        diet="veg",
        allergens=["peanut"],
        budget=500,
    )
    db.add(user)
    db.flush()

    token, expires_at = issue_token(db, user)
    return {
        "message": "Demo login successful",
        "user_id": user_id,
        "access_token": token,
        "token_type": "bearer",
        "expires_at": expires_at,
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
