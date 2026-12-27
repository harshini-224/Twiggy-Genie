
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from app.database.connection import SessionLocal
from app.models import (
    CartItem, Dish, Restaurant,
    FoodOrder, OrderItem, OrderPreview
)
from app.models.order_preview import (
    PREVIEW_STAGE_AWAITING_FIRST,
    PREVIEW_STAGE_COMPLETED,
    PREVIEW_STAGE_NOT_REQUIRED,
)
from app.models.user import User
from app.routes.auth import get_current_user
from app.services.cart_snapshot import build_cart_snapshot

router = APIRouter(prefix="/api/orders", tags=["Orders"])


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_cart_snapshot(db, user_id, current_user=None):
    try:
        snapshot = build_cart_snapshot(db, user_id, current_user)
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    return snapshot["restaurant_id"], snapshot, snapshot["total"]


@router.post("/preview")
def preview_order(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    restaurant_id, snapshot, total = get_cart_snapshot(
        db, current_user.id, current_user
    )

    confirmation_id = str(uuid4())

    confirmation_stage = (
        PREVIEW_STAGE_AWAITING_FIRST
        if total > 2000
        else PREVIEW_STAGE_NOT_REQUIRED
    )

    preview = OrderPreview(
        user_id=current_user.id,
        confirmation_id=confirmation_id,
        restaurant_id=restaurant_id,
        cart_snapshot=snapshot,
        total=total,
        confirmation_stage=confirmation_stage,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=10),
        used=0
    )

    db.add(preview)
    db.commit()

    return {
    "message": "Order preview created. Explicit confirmation is required.",
    "confirmation_id": confirmation_id,
    "restaurant_id": restaurant_id,
    "items": snapshot["items"],
    "total": total,
    "currency": "INR",
    "expires_in_minutes": 10,
    "requires_confirmation": True,
    "requires_extra_confirmation": total > 2000,
    "budget": current_user.budget,
    "within_saved_budget": total <= current_user.budget
}


@router.post("/place")
def place_order(
    confirmation_id: str,
    confirm_high_value: bool = False,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    preview = db.query(OrderPreview).filter(
        OrderPreview.user_id == current_user.id,
        OrderPreview.confirmation_id == confirmation_id
    ).with_for_update().first()

    if not preview:
        raise HTTPException(
            status_code=404,
            detail="Invalid confirmation ID"
        )

    if preview.used:
        raise HTTPException(
            status_code=400,
            detail="This confirmation has already been used"
        )

    if preview.expires_at <= datetime.now(timezone.utc):
        raise HTTPException(
            status_code=400,
            detail="Confirmation expired. Please preview your order again."
        )

    restaurant = db.query(Restaurant).filter(
        Restaurant.id == preview.restaurant_id
    ).first()

        # Require additional confirmation for orders above ₹2,000
    if preview.total > 2000 and not confirm_high_value:
        raise HTTPException(
            status_code=409,
            detail=(
                "Order exceeds ₹2,000. "
                "Please obtain explicit customer confirmation "
                "before placing this order."
            )
        )

    if not restaurant or not restaurant.is_open:
        raise HTTPException(
            status_code=400,
            detail="Restaurant is currently closed"
        )

    current_restaurant_id, current_snapshot, current_total = (
        get_cart_snapshot(db, current_user.id, current_user)
    )

    if (
        not isinstance(preview.cart_snapshot, dict)
        or current_restaurant_id != preview.restaurant_id
        or current_snapshot != preview.cart_snapshot
        or current_total != preview.total
    ):
        raise HTTPException(
            status_code=409,
            detail="Cart changed. Please preview your order again."
        )

    order = FoodOrder(
        user_id=current_user.id,
        restaurant_id=current_snapshot["restaurant_id"],
        status="PLACED",
        total=current_snapshot["total"]
    )

    db.add(order)
    db.flush()

    for item in current_snapshot["items"]:
        db.add(OrderItem(
            order_id=order.id,
            dish_id=item["dish_id"],
            dish_name=item["dish_name"],
            quantity=item["quantity"],
            unit_price=item["unit_price"],
            subtotal=item["subtotal"]
        ))

    db.query(CartItem).filter(
        CartItem.user_id == current_user.id
    ).delete(synchronize_session=False)

    preview.used = 1
    preview.confirmation_stage = PREVIEW_STAGE_COMPLETED

    db.commit()
    db.refresh(order)

    return {
        "message": "Order placed successfully",
        "order_id": order.id,
        "status": order.status,
        "total": order.total
    }


@router.get("/{order_id}")
def track_order(
    order_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    order = db.query(FoodOrder).filter(
        FoodOrder.id == order_id,
        FoodOrder.user_id == current_user.id
    ).first()

    if not order:
        raise HTTPException(
            status_code=404,
            detail="Order not found"
        )

    items = db.query(OrderItem).filter(
        OrderItem.order_id == order.id
    ).all()

    return {
        "order_id": order.id,
        "status": order.status,
        "restaurant_id": order.restaurant_id,
        "total": order.total,
        "items": [
            {
                "dish_id": item.dish_id,
                "dish_name": item.dish_name,
                "quantity": item.quantity,
                "unit_price": item.unit_price,
                "subtotal": item.subtotal
            }
            for item in items
        ],
        "created_at": order.created_at
    }


@router.post("/{order_id}/cancel")
def cancel_order(
    order_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    order = db.query(FoodOrder).filter(
        FoodOrder.id == order_id,
        FoodOrder.user_id == current_user.id
    ).with_for_update().first()

    if not order:
        raise HTTPException(
            status_code=404,
            detail="Order not found"
        )

    if order.status not in ["PLACED", "ACCEPTED"]:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot cancel an order with status {order.status}"
        )

    order.status = "CANCELLED"
    db.commit()

    return {
        "message": "Order cancelled successfully",
        "order_id": order.id,
        "status": order.status
    }


@router.post("/{order_id}/simulate-next")
def simulate_order_status(
    order_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    order = db.query(FoodOrder).filter(
        FoodOrder.id == order_id,
        FoodOrder.user_id == current_user.id
    ).with_for_update().first()

    if not order:
        raise HTTPException(
            status_code=404,
            detail="Order not found"
        )

    transitions = {
        "PLACED": "ACCEPTED",
        "ACCEPTED": "PREPARING",
        "PREPARING": "OUT_FOR_DELIVERY",
        "OUT_FOR_DELIVERY": "DELIVERED"
    }

    if order.status not in transitions:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot advance order from {order.status}"
        )

    previous_status = order.status
    order.status = transitions[previous_status]

    db.commit()
    db.refresh(order)

    return {
        "message": "Order status updated",
        "order_id": order.id,
        "previous_status": previous_status,
        "current_status": order.status
    }

