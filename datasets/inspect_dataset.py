
import json
from collections import Counter
from pathlib import Path

DATA = Path(__file__).parent

def load_json(filename):
    with open(DATA / filename, encoding="utf-8") as f:
        return json.load(f)

restaurants = load_json("restaurants.json")
dishes = load_json("dishes.json")
intents = load_json("intents.json")

print("\n========== RESTAURANT DATA ==========")
print("Total:", len(restaurants))
print("Fields:", list(restaurants[0].keys()))
print("Sample:", restaurants[0])

print("\nCities:")
print(Counter(r["city"] for r in restaurants))

print("\n========== DISH DATA ==========")
print("Total:", len(dishes))
print("Fields:", list(dishes[0].keys()))
print("Sample:", dishes[0])

print("\nDiet categories:")
print(Counter(d["veg_type"] for d in dishes))

print("\nSpice levels:")
print(Counter(d["spice_level"] for d in dishes))

print("\n========== DATA VALIDATION ==========")

restaurant_ids = {r["id"] for r in restaurants}
dish_ids = [d["id"] for d in dishes]

print("Unique restaurant IDs:", len(restaurant_ids))
print("Unique dish IDs:", len(set(dish_ids)))
print("Duplicate dish IDs:", len(dish_ids) - len(set(dish_ids)))

invalid_restaurant_refs = [
    d["id"] for d in dishes
    if d["restaurant_id"] not in restaurant_ids
]

print("Invalid restaurant references:",
      len(invalid_restaurant_refs))

for field in ["price", "prep_minutes", "rating",
              "spice_level", "allergens"]:
    missing = sum(
        field not in d or d[field] is None
        for d in dishes
    )
    print(f"Missing {field}: {missing}")

print("\n========== INTENTS ==========")
print("Total:", len(intents))
print("First intent:")
print(json.dumps(intents[0], indent=2))
