
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database.connection import SessionLocal
from app.models import CartItem, Dish
from app.models.user import User
from app.routes.auth import get_current_user
from app.services.guardrails import validate_dish

router = APIRouter(prefix="/api/cart", tags=["Cart"])


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@router.post("/add")
def add_to_cart(
    dish_id: str,
    quantity: int = 1,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    if quantity < 1:
        raise HTTPException(
            status_code=400,
            detail="Quantity must be at least 1"
        )

    dish = db.query(Dish).filter(Dish.id == dish_id).first()

    if not dish:
        raise HTTPException(status_code=404, detail="Dish not found")

    # Enforce dietary and allergen restrictions
    try:
        validate_dish(dish, current_user)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    item = db.query(CartItem).filter(
        CartItem.user_id == current_user.id,
        CartItem.dish_id == dish_id
    ).first()

    # Calculate existing cart total
    existing_items = db.query(CartItem, Dish).join(
        Dish, CartItem.dish_id == Dish.id
    ).filter(
        CartItem.user_id == current_user.id
    ).all()

    current_total = sum(
        cart_dish.price * cart_item.quantity
        for cart_item, cart_dish in existing_items
    )

    new_total = current_total + (dish.price * quantity)

    if new_total > current_user.budget:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Your saved budget is ₹{current_user.budget}. "
                f"Adding this dish would make your cart ₹{new_total}."
            )
        )

    if item:
        item.quantity += quantity
    else:
        item = CartItem(
            user_id=current_user.id,
            dish_id=dish_id,
            quantity=quantity
        )
        db.add(item)

    db.commit()
    db.refresh(item)

    unit_price = dish.price
    subtotal = unit_price * item.quantity

    return {
        "message": "Item added to cart",
        "dish_id": dish.id,
        "dish_name": dish.name,
        "unit_price": unit_price,
        "quantity": item.quantity,
        "subtotal": subtotal,
        "cart_total": new_total,
        "budget": current_user.budget
    }


@router.get("/")
def view_cart(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    items = db.query(CartItem, Dish).join(
        Dish, CartItem.dish_id == Dish.id
    ).filter(
        CartItem.user_id == current_user.id
    ).all()

    cart = []
    total = 0

    for item, dish in items:
        subtotal = dish.price * item.quantity
        total += subtotal

        cart.append({
            "dish_id": dish.id,
            "name": dish.name,
            "quantity": item.quantity,
            "unit_price": dish.price,
            "subtotal": subtotal
        })

    return {
        "items": cart,
        "total": total,
        "currency": "INR"
    }


@router.delete("/{dish_id}")
def remove_from_cart(
    dish_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    item = db.query(CartItem).filter(
        CartItem.user_id == current_user.id,
        CartItem.dish_id == dish_id
    ).first()

    if not item:
        raise HTTPException(
            status_code=404,
            detail="Cart item not found"
        )

    db.delete(item)
    db.commit()

    return {"message": "Item removed from cart"}
