
import math

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.database.connection import SessionLocal
from app.models import Restaurant, Dish
from app.services.guardrails import normalize_allergens

router = APIRouter(prefix="/api", tags=["Commerce"])


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def is_dish_allowed(dish, diet=None, allergens=None):
    diet = (diet or "").lower().strip()
    veg_type = dish.veg_type.lower().strip()

    if diet == "veg" and veg_type != "veg":
        return False

    if diet == "jain":
        if veg_type != "veg" or not dish.jain_friendly:
            return False

    if diet == "eggetarian" and veg_type not in ["veg", "egg"]:
        return False

    if diet == "nonveg" and veg_type not in ["veg", "egg", "nonveg"]:
        return False

    user_allergens = set(normalize_allergens(allergens))

    dish_allergens = set(normalize_allergens(dish.allergens))

    if user_allergens.intersection(dish_allergens):
        return False

    return True


def calculate_distance_km(lat1, lng1, lat2, lng2):
    """Calculate straight-line distance using the Haversine formula."""

    earth_radius_km = 6371

    lat1, lng1, lat2, lng2 = map(
        math.radians, [lat1, lng1, lat2, lng2]
    )

    dlat = lat2 - lat1
    dlng = lng2 - lng1

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2)
        * math.sin(dlng / 2) ** 2
    )

    return 2 * earth_radius_km * math.asin(math.sqrt(a))


def calculate_eta(prep_minutes, distance_km):
    """Estimate ETA using preparation time and travel time."""

    average_speed_kmph = 25
    travel_minutes = math.ceil(
        (distance_km / average_speed_kmph) * 60
    )

    delivery_buffer_minutes = 5

    return prep_minutes + travel_minutes + delivery_buffer_minutes


@router.get("/restaurants")
def search_restaurants(
    city: str | None = None,
    cuisine: str | None = None,
    min_rating: float | None = Query(default=None, ge=0, le=5),
    max_price_band: int | None = Query(default=None, ge=1, le=5),
    veg_only: bool = False,
    diet: str | None = None,
    allergens: list[str] | None = Query(default=None),
    max_eta_minutes: int | None = Query(default=None, gt=0),
    customer_lat: float | None = Query(default=None, ge=-90, le=90),
    customer_lng: float | None = Query(default=None, ge=-180, le=180),
    db: Session = Depends(get_db)
):
    if diet and diet.lower() not in [
        "veg", "jain", "eggetarian", "nonveg"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Invalid diet preference"
        )

    if (customer_lat is None) != (customer_lng is None):
        raise HTTPException(
            status_code=400,
            detail="Provide both customer_lat and customer_lng"
        )

    if max_eta_minutes is not None and customer_lat is None:
        raise HTTPException(
            status_code=400,
            detail="Customer coordinates are required for ETA filtering"
        )

    query = db.query(Restaurant).filter(
        Restaurant.is_open == True
    )

    if city:
        query = query.filter(
            Restaurant.city.ilike(f"%{city}%")
        )

    if cuisine:
        query = query.filter(
            Restaurant.cuisine.ilike(f"%{cuisine}%")
        )

    if min_rating is not None:
        query = query.filter(
            Restaurant.rating >= min_rating
        )

    if max_price_band is not None:
        query = query.filter(
            Restaurant.price_band <= max_price_band
        )

    restaurants = query.order_by(
        Restaurant.rating.desc()
    ).all()

    results = []

    for restaurant in restaurants:
        menu_dishes = db.query(Dish).filter(
            Dish.restaurant_id == restaurant.id
        ).all()

        eligible_dishes = [
            d for d in menu_dishes
            if is_dish_allowed(
                d,
                diet="veg" if veg_only else diet,
                allergens=allergens
            )
        ]

        if not eligible_dishes:
            continue

        distance_km = None
        eta_minutes = None

        if customer_lat is not None:
            distance_km = calculate_distance_km(
                customer_lat,
                customer_lng,
                restaurant.lat,
                restaurant.lng
            )

            fastest_dish = min(
                eligible_dishes,
                key=lambda d: d.prep_minutes
            )

            eta_minutes = calculate_eta(
                fastest_dish.prep_minutes,
                distance_km
            )

        if (
            max_eta_minutes is not None
            and eta_minutes > max_eta_minutes
        ):
            continue

        results.append({
            "id": restaurant.id,
            "name": restaurant.name,
            "city": restaurant.city,
            "cuisine": restaurant.cuisine,
            "rating": restaurant.rating,
            "price_band": restaurant.price_band,
            "is_open": restaurant.is_open,
            "description": restaurant.description,
            "distance_km": (
                round(distance_km, 2)
                if distance_km is not None else None
            ),
            "estimated_eta_minutes": eta_minutes,
            "eligible_dish_count": len(eligible_dishes)
        })

    return {
        "count": len(results),
        "restaurants": results
    }


@router.get("/restaurants/{restaurant_id}/menu")
def get_menu(
    restaurant_id: str,
    diet: str | None = None,
    allergens: list[str] | None = Query(default=None),
    db: Session = Depends(get_db)
):
    if diet and diet.lower() not in [
        "veg", "jain", "eggetarian", "nonveg"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Invalid diet preference"
        )

    restaurant = db.query(Restaurant).filter(
        Restaurant.id == restaurant_id
    ).first()

    if not restaurant:
        raise HTTPException(
            status_code=404,
            detail="Restaurant not found"
        )

    dishes = db.query(Dish).filter(
        Dish.restaurant_id == restaurant_id
    ).all()

    eligible_dishes = [
        d for d in dishes
        if is_dish_allowed(d, diet, allergens)
    ]

    return {
        "restaurant_id": restaurant.id,
        "restaurant_name": restaurant.name,
        "count": len(eligible_dishes),
        "menu": [
            {
                "id": d.id,
                "name": d.name,
                "veg_type": d.veg_type,
                "jain_friendly": d.jain_friendly,
                "spice_level": d.spice_level,
                "allergens": d.allergens,
                "price": d.price,
                "prep_minutes": d.prep_minutes,
                "rating": d.rating
            }
            for d in eligible_dishes
        ]
    }
