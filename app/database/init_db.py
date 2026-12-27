
from sqlalchemy import inspect, text

from app.database.connection import engine, Base

# Import models so SQLAlchemy registers them
from app.models import (
    Restaurant, Dish, CartItem,
    FoodOrder, OrderItem, OrderPreview,
    User, AuthToken
)


def ensure_order_preview_confirmation_stage_column():
    """Idempotently add confirmation_stage column to existing order_previews tables."""
    inspector = inspect(engine)
    if "order_previews" not in inspector.get_table_names():
        return
    columns = {col["name"] for col in inspector.get_columns("order_previews")}
    with engine.begin() as conn:
        if "confirmation_stage" not in columns:
            conn.execute(text(
                "ALTER TABLE order_previews "
                "ADD COLUMN confirmation_stage VARCHAR(40) NOT NULL DEFAULT 'NOT_REQUIRED'"
            ))
        # Backfill existing unused high-value previews safely so they still require 2 stages.
        conn.execute(text(
            "UPDATE order_previews "
            "SET confirmation_stage = 'AWAITING_FIRST_CONFIRMATION' "
            "WHERE total > 2000 AND used = 0 AND confirmation_stage = 'NOT_REQUIRED'"
        ))
        conn.execute(text(
            "UPDATE order_previews "
            "SET confirmation_stage = 'COMPLETED' "
            "WHERE used = 1 AND confirmation_stage <> 'COMPLETED'"
        ))


def create_tables():
    Base.metadata.create_all(bind=engine)
    ensure_order_preview_confirmation_stage_column()
    print("Database tables created successfully!")


if __name__ == "__main__":
    create_tables()
