
from sqlalchemy import (
    Column, String, Integer, Float, ForeignKey, DateTime
)
from sqlalchemy.sql import func
from app.database.connection import Base


class FoodOrder(Base):
    __tablename__ = "orders"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id = Column(String(100), nullable=False, index=True)
    restaurant_id = Column(
        String(10), ForeignKey("restaurants.id"), nullable=False
    )
    status = Column(String(30), nullable=False, default="PLACED")
    total = Column(Float, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class OrderItem(Base):
    __tablename__ = "order_items"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    order_id = Column(
        Integer, ForeignKey("orders.id"), nullable=False
    )
    dish_id = Column(String(10), nullable=False)
    dish_name = Column(String(150), nullable=False)
    quantity = Column(Integer, nullable=False)
    unit_price = Column(Float, nullable=False)
    subtotal = Column(Float, nullable=False)
