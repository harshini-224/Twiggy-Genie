
import os
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.database.connection import SessionLocal
from app.models import User, AuthToken
from app.services.security import hash_password, create_bearer_token


router = APIRouter(prefix="/api/eval", tags=["Evaluation"])

_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSY_VALUES = frozenset({"0", "false", "no", "off"})
_ALLOWED_LOCAL_ENVS = frozenset({
    "development",
    "dev",
    "local",
    "test",
    "testing",
    "eval",
    "evaluation",
})
_PRODUCTION_ENVS = frozenset({"production", "prod"})


def get_app_env() -> str:
    """Return the normalized runtime environment name (default: 'development')."""
    raw = os.getenv("APP_ENV") or os.getenv("ENVIRONMENT") or "development"
    return raw.strip().lower()


def is_eval_endpoint_enabled() -> bool:
    """
    Environment-based policy for POST /api/eval/token.

    - production / prod: ALWAYS disabled (fail-closed even if ENABLE_EVAL_ENDPOINT is set).
    - Explicit ENABLE_EVAL_ENDPOINT: honored for non-production environments
      (true/1/yes/on enables; false/0/no/off disables).
    - development / dev / local / test / testing / eval / evaluation: enabled by default
      when ENABLE_EVAL_ENDPOINT is unset.
    - Any other environment (e.g. staging or unrecognized value): disabled by default.
    """
    app_env = get_app_env()
    if app_env in _PRODUCTION_ENVS:
        return False

    explicit = (os.getenv("ENABLE_EVAL_ENDPOINT") or "").strip().lower()
    if explicit in _TRUTHY_VALUES:
        return True
    if explicit in _FALSY_VALUES:
        return False
    if explicit:
        # Unrecognized explicit value fails closed.
        return False

    return app_env in _ALLOWED_LOCAL_ENVS


def require_eval_endpoint_enabled() -> None:
    if not is_eval_endpoint_enabled():
        raise HTTPException(
            status_code=404,
            detail="Evaluation endpoint is disabled.",
        )


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class EvalTokenRequest(BaseModel):
    diet: str = "veg"
    allergens: list[str] = Field(default_factory=list)
    city: str
    budget: int = Field(default=500, gt=0)


@router.post("/token")
def create_eval_token(profile: EvalTokenRequest):
    require_eval_endpoint_enabled()

    allowed_diets = ["veg", "jain", "eggetarian", "nonveg"]

    if profile.diet not in allowed_diets:
        raise HTTPException(
            status_code=400,
            detail=f"Diet must be one of: {allowed_diets}"
        )

    db = SessionLocal()
    try:
        user_id = str(uuid4())

        user = User(
            id=user_id,
            name="Evaluation User",
            email=f"eval-{user_id}@twiggy.local",
            password_hash=hash_password(str(uuid4())),
            city=profile.city.strip(),
            address=None,
            diet=profile.diet,
            allergens=profile.allergens,
            budget=profile.budget
        )

        db.add(user)
        db.flush()

        token, token_hash_value, expires_at = create_bearer_token()

        auth_record = AuthToken(
            user_id=user_id,
            token_hash=token_hash_value,
            expires_at=expires_at,
            revoked=False
        )

        db.add(auth_record)
        db.commit()

        return {
            "user_id": user_id,
            "token": token,
            "access_token": token,
            "token_type": "bearer",
            "expires_at": expires_at
        }
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
