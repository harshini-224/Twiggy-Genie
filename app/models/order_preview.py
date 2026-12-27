
from sqlalchemy import Column, String, Integer, Float, DateTime, JSON
from sqlalchemy.sql import func
from app.database.connection import Base

PREVIEW_STAGE_NOT_REQUIRED = "NOT_REQUIRED"
PREVIEW_STAGE_AWAITING_FIRST = "AWAITING_FIRST_CONFIRMATION"
PREVIEW_STAGE_AWAITING_SECOND = "AWAITING_SECOND_CONFIRMATION"
PREVIEW_STAGE_COMPLETED = "COMPLETED"


class OrderPreview(Base):
    __tablename__ = "order_previews"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id = Column(String(100), nullable=False, index=True)
    confirmation_id = Column(String(100), unique=True, nullable=False)
    restaurant_id = Column(String(10), nullable=False)
    cart_snapshot = Column(JSON, nullable=False)
    total = Column(Float, nullable=False)
    confirmation_stage = Column(
        String(40),
        nullable=False,
        default=PREVIEW_STAGE_NOT_REQUIRED,
    )
    expires_at = Column(DateTime(timezone=True), nullable=False)
    used = Column(Integer, default=0, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
