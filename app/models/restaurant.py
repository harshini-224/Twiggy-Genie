
from sqlalchemy import Column, String, Float, Boolean, Integer
from app.database.connection import Base


class Restaurant(Base):
    __tablename__ = "restaurants"

    id = Column(String(10), primary_key=True)
    name = Column(String(150), nullable=False)
    city = Column(String(50), nullable=False, index=True)
    cuisine = Column(String(100), nullable=False)
    description = Column(String, nullable=True)
    lat = Column(Float, nullable=False)
    lng = Column(Float, nullable=False)
    rating = Column(Float, nullable=False)
    open_hours = Column(String(30), nullable=False)
    is_open = Column(Boolean, default=True, nullable=False)
    price_band = Column(Integer, nullable=False)
