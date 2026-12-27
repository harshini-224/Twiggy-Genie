from app.models import CartItem, Dish, Restaurant
from app.services.guardrails import validate_dish


def build_cart_snapshot(db, user_id, current_user=None):
    """
    Build the canonical OrderPreview.cart_snapshot dict shared by REST and MCP.
    """
    cart_items = (
        db.query(CartItem)
        .filter(CartItem.user_id == user_id)
        .order_by(CartItem.dish_id.asc())
        .all()
    )

    if not cart_items:
        raise ValueError("Cart is empty")

    items = []
    total = 0
    restaurant_id = None

    for cart_item in cart_items:
        dish = db.query(Dish).filter(
            Dish.id == cart_item.dish_id
        ).first()

        if not dish:
            raise ValueError(f"Dish {cart_item.dish_id} was not found.")

        if current_user is not None:
            validate_dish(dish, current_user)

        if restaurant_id is None:
            restaurant_id = dish.restaurant_id
        elif restaurant_id != dish.restaurant_id:
            raise ValueError("Please order from one restaurant at a time")

        subtotal = dish.price * cart_item.quantity
        total += subtotal

        items.append({
            "dish_id": dish.id,
            "dish_name": dish.name,
            "quantity": cart_item.quantity,
            "unit_price": dish.price,
            "subtotal": subtotal
        })

    restaurant = db.query(Restaurant).filter(
        Restaurant.id == restaurant_id
    ).first()

    if not restaurant:
        raise ValueError("Restaurant not found.")

    if not restaurant.is_open:
        raise ValueError("Restaurant is currently closed")

    if current_user is not None and total > current_user.budget:
        raise ValueError(
            f"Order total ₹{total} exceeds your saved budget "
            f"of ₹{current_user.budget}. "
            "Please modify your cart."
        )

    return {
        "restaurant_id": restaurant.id,
        "restaurant_name": restaurant.name,
        "items": items,
        "total": total
    }
