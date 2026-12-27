
from sqlalchemy import Column, String, Integer, ARRAY
from app.database.connection import Base


class User(Base):
    __tablename__ = "users"

    id = Column(String(36), primary_key=True)
    name = Column(String(100), nullable=False)
    email = Column(String(150), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)

    city = Column(String(50), nullable=False)
    address = Column(String(255), nullable=True)

    diet = Column(String(20), nullable=False, default="veg")
    allergens = Column(ARRAY(String), nullable=False, default=list)
    budget = Column(Integer, nullable=False, default=500)
