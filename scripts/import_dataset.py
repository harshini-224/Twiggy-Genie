
import json
from pathlib import Path

from sqlalchemy import delete, select, func

from app.database.connection import SessionLocal
from app.models import Restaurant, Dish


# Dataset location
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "datasets"


def load_json(filename):
    file_path = DATASET_DIR / filename

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def import_dataset():

    print("Loading dataset...")

    restaurants = load_json("restaurants.json")
    dishes = load_json("dishes.json")

    print(f"Restaurants found: {len(restaurants)}")
    print(f"Dishes found: {len(dishes)}")

    db = SessionLocal()

    try:
        # Validate restaurant references before importing
        restaurant_ids = {r["id"] for r in restaurants}

        invalid_dishes = [
            d["id"] for d in dishes
            if d["restaurant_id"] not in restaurant_ids
        ]

        if invalid_dishes:
            raise ValueError(
                f"Invalid restaurant references: {invalid_dishes[:10]}"
            )

        # Validate duplicate IDs
        if len(restaurant_ids) != len(restaurants):
            raise ValueError("Duplicate restaurant IDs found")

        dish_ids = [d["id"] for d in dishes]

        if len(set(dish_ids)) != len(dish_ids):
            raise ValueError("Duplicate dish IDs found")

        # Clear previous seed data.
        # Delete child records before parent records.
        db.execute(delete(Dish))
        db.execute(delete(Restaurant))

        # Import restaurants first
        db.bulk_insert_mappings(
            Restaurant,
            restaurants
        )

        print("Restaurants imported successfully!")

        # Import dishes after restaurants
        db.bulk_insert_mappings(
            Dish,
            dishes
        )

        db.commit()

        # Verify database counts
        restaurant_count = db.scalar(
            select(func.count()).select_from(Restaurant)
        )

        dish_count = db.scalar(
            select(func.count()).select_from(Dish)
        )

        print("\n========== IMPORT SUMMARY ==========")
        print("Restaurants:", restaurant_count)
        print("Dishes:", dish_count)

        if restaurant_count == 120 and dish_count == 3000:
            print("\nSUCCESS: Dataset imported and verified!")
        else:
            print("\nWARNING: Record counts do not match expected values.")

    except Exception as error:
        db.rollback()
        print("\nIMPORT FAILED:", error)
        raise

    finally:
        db.close()


if __name__ == "__main__":
    import_dataset()
