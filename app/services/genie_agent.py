
from datetime import datetime, timezone
import inspect
import json
import logging
import re
import threading
import time
import traceback
from typing import Any, Optional

from app.services.llm_client import (
    chat_completion,
    compact_messages_for_prompt,
    extract_usage,
    get_max_history_messages,
    get_model,
    get_primary_provider,
    redact_secrets,
)
from app.services.agent_prompts import GENIE_SYSTEM_PROMPT
from app.services.guardrails import (
    SPICY_MIN_LEVEL,
    contains_nonveg_intent_or_dish_claim,
    dish_dict_satisfies_diet,
    extract_effective_diet,
    extract_explicit_city,
    extract_explicit_prices,
    extract_requested_max_price,
    extract_requested_variants,
    extract_session_allergens,
    find_duplicate_dish_names,
    format_allergen_status,
    has_known_allergen_data,
    is_dish_allowed,
    is_dish_listing_request,
    is_spicy_requested,
    normalize_allergens,
    parse_dish_base_and_variant,
    validate_dish,
    validate_dish_selection_against_menu,
)

VISIBLE_SEARCH_RESTAURANT_LIMIT = 6
AUTO_MENU_FETCH_LIMIT = 6
from app.database.connection import SessionLocal
from app.models import CartItem, Dish, OrderPreview, Restaurant
from app.models.order_preview import (
    PREVIEW_STAGE_AWAITING_FIRST,
    PREVIEW_STAGE_AWAITING_SECOND,
    PREVIEW_STAGE_COMPLETED,
    PREVIEW_STAGE_NOT_REQUIRED,
)
from app import mcp_server


logger = logging.getLogger(__name__)

# ==================================================
# MODEL-FACING TOOL DEFINITIONS
# access_token is never exposed to the LLM.
# The backend injects it during execution.
# ==================================================

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_restaurants",
            "description": (
                "Search open restaurants in a city, optionally "
                "filtered by cuisine, rating and price band. "
                "Dietary and allergen filters are applied automatically "
                "from the user's profile and conversation; never pass "
                "diet or allergens arguments."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City to search. Use empty string if unspecified."
                    },
                    "cuisine": {
                        "type": "string",
                        "description": "Cuisine filter. Use empty string if unspecified."
                    },
                    "min_rating": {
                        "type": "number",
                        "description": "Minimum rating. Use 0 if unspecified."
                    },
                    "max_price_band": {
                        "type": "integer",
                        "description": "Maximum price band from 1 to 5. Use 5 if unspecified."
                    }
                },
                "required": [
                    "city",
                    "cuisine",
                    "min_rating",
                    "max_price_band"
                ],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_menu",
            "description": "Get the eligible menu of a restaurant.",
            "parameters": {
                "type": "object",
                "properties": {
                    "restaurant_id": {"type": "string"}
                },
                "required": ["restaurant_id"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "add_to_cart",
            "description": (
                "Add an exact menu dish record to the user's cart using its "
                "database dish_id and quantity only. Prices are always fetched "
                "exclusively from the database; never pass prices or variants."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "dish_id": {
                        "type": "string",
                        "description": "Exact dish ID returned by get_menu."
                    },
                    "quantity": {"type": "integer"}
                },
                "required": ["dish_id", "quantity"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "view_cart",
            "description": "View the current user's cart.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "preview_order",
            "description": (
                "Preview the cart and generate an order confirmation ID. "
                "Does not place an order."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "place_order",
            "description": (
                "Place an order using a valid preview confirmation ID, "
                "only after explicit user confirmation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "confirmation_id": {
                        "type": "string",
                        "description": (
                            "Confirmation ID from the previously displayed preview."
                        )
                    },
                    "confirm_order": {
                        "type": "boolean",
                        "description": (
                            "True only after explicit user confirmation."
                        )
                    },
                    "confirm_high_value": {
                        "type": "boolean",
                        "description": (
                            "True only after additional confirmation for orders above ₹2000."
                        )
                    }
                },
                # confirmation_id is recovered server-side from
                # the conversation if the model omits it.
                "required": [
                    "confirm_order",
                    "confirm_high_value"
                ],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "track_order",
            "description": (
                "Track an order belonging to the authenticated user. For 'track my order', "
                "omit order_id; the backend resolves the latest database order for this user. "
                "Never use a confirmation reference as an order ID."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "integer", "description": "Numeric database order ID, if specified by the user."}
                },
                "required": [],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_order",
            "description": (
                "Cancel an eligible order belonging to the authenticated user."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "integer"}
                },
                "required": ["order_id"],
                "additionalProperties": False
            }
        }
    }
]


# ==================================================
# TOOL DISPATCHER
# ==================================================

TOOL_FUNCTIONS = {
    "search_restaurants": mcp_server.search_restaurants,
    "get_menu": mcp_server.get_menu,
    "add_to_cart": mcp_server.add_to_cart,
    "view_cart": mcp_server.view_cart,
    "preview_order": mcp_server.preview_order,
    "place_order": mcp_server.place_order,
    "track_order": mcp_server.track_order,
    "cancel_order": mcp_server.cancel_order
}


# ==================================================
# LIVE TOOL REQUIREMENT
# ==================================================

def requires_live_tool(user_message: str) -> bool:
    text = user_message.lower()

    patterns = [
        r"\brestaurants?\b",
        r"\bmenus?\b",
        r"\bdishes\b",
        r"\bdish\b",
        r"\bfood\b",
        r"\bcart\b",
        r"\borders?\b",
        r"\btrack\b",
        r"\bcancel\b",
        r"\badd to\b",
        r"\bcheckout\b",
        r"\bplace order\b",
        r"\bdelivery\b"
    ]

    return any(re.search(pattern, text) for pattern in patterns)


# ==================================================
# CONFIRMATION HELPERS
# ==================================================

HIGH_VALUE_ORDER_THRESHOLD = 2000

HIGH_VALUE_SECOND_CONFIRMATION_PHRASES = (
    "please confirm again",
    "please confirm once more",
    "second confirmation",
    "additional confirmation",
    "extra confirmation",
)

_CONFIRMATION_REF_RE = re.compile(
    r"Confirmation reference:\s*([0-9a-fA-F-]{36})"
)

_COMMA_AWARE_PRICE_RE = re.compile(
    r"(?:₹|rs\.?|inr)\s*(\d[\d,]*(?:\.\d{1,2})?)",
    re.IGNORECASE,
)

_NEGATIVE_OR_CHANGE_RE = re.compile(
    r"\b(?:no|nope|nah|cancel|stop|wait|hold|don't|dont|do\s+not|not|never|"
    r"change|modify|update|remove|delete|add|instead|edit|swap|replace|"
    r"reduce|increase|less|more|different|another|clear|empty|minus|plus)\b",
    re.IGNORECASE,
)

_EXPLICIT_CONFIRMATION_PATTERNS = (
    r"^yes$",
    r"^yes[,.! ]+please[.! ]*$",
    r"^yes[,.! ]+place (the )?order[.! ]*$",
    r"^confirm[.! ]*$",
    r"^i confirm[.! ]*$",
    r"^go ahead[.! ]*$",
    r"^proceed[.! ]*$",
    r"^place (the )?order[.! ]*$",
)

_HIGH_VALUE_SECOND_CONFIRMATION_PATTERNS = (
    r"^yes[,.! ]+i confirm (the )?(?:additional|extra|higher|full|total)?\s*(?:amount|order|total)?[.! ]*$",
    r"^i confirm (the )?(?:additional|extra|higher|full|total)\s+(?:amount|order|total)[.! ]*$",
    r"^yes[,.! ]+(?:i )?confirm (?:the )?(?:₹|rs\.?|inr)?\s*[0-9][0-9,]*(?:\.[0-9]{1,2})?\s*order[.! ]*$",
    r"^(?:i )?confirm (?:the )?(?:₹|rs\.?|inr)?\s*[0-9][0-9,]*(?:\.[0-9]{1,2})?\s*order[.! ]*$",
    r"^yes[,.! ]+(?:i )?confirm[,.! ]+(?:please )?place (?:the )?order[.! ]*$",
    r"^i confirm[,.! ]+(?:please )?place (?:the )?order[.! ]*$",
    r"^yes[,.! ]+(?:please )?confirm[.! ]*$",
    r"^yes[,.! ]+(?:please )?proceed[.! ]*$",
    r"^yes[,.! ]+(?:please )?go ahead[.! ]*$",
    r"^confirm (?:and )?place (?:the )?order[.! ]*$",
)


def _format_inr(amount: Any) -> str:
    num = float(amount)
    if num.is_integer():
        return f"₹{int(num):,}"
    return f"₹{num:,.2f}"


def _extract_amounts_with_commas(text: str) -> list[float]:
    amounts: list[float] = []
    for raw in _COMMA_AWARE_PRICE_RE.findall(text or ""):
        try:
            amounts.append(float(raw.replace(",", "")))
        except ValueError:
            continue
    return amounts


def is_negative_or_change_message(message: str) -> bool:
    """Return True if the message declines, cancels, or modifies the order."""
    text = (message or "").strip()
    if not text:
        return False
    return bool(_NEGATIVE_OR_CHANGE_RE.search(text))


def is_explicit_confirmation(message: str) -> bool:
    text = (message or "").lower().strip()
    if not text or "?" in text or is_negative_or_change_message(text):
        return False

    return any(re.fullmatch(pattern, text) for pattern in _EXPLICIT_CONFIRMATION_PATTERNS)


def is_high_value_second_confirmation(
    message: str,
    expected_total: Optional[float] = None,
) -> bool:
    """Recognize an explicit second confirmation for a high-value order (> ₹2,000)."""
    text = (message or "").lower().strip()
    if not text or "?" in text or is_negative_or_change_message(text):
        return False

    matched = is_explicit_confirmation(text) or any(
        re.fullmatch(pattern, text)
        for pattern in _HIGH_VALUE_SECOND_CONFIRMATION_PATTERNS
    )
    if not matched:
        return False

    if expected_total is not None:
        stated_amounts = _extract_amounts_with_commas(message)
        if stated_amounts and any(abs(a - float(expected_total)) > 0.01 for a in stated_amounts):
            return False

    return True


def is_high_value_second_confirmation_request(content: str) -> bool:
    """Return True if an assistant message explicitly requests a second confirmation."""
    lower = (content or "").lower()
    if not lower:
        return False
    return any(phrase in lower for phrase in HIGH_VALUE_SECOND_CONFIRMATION_PHRASES)


def extract_confirmation_id_from_text(content: str) -> Optional[str]:
    match = _CONFIRMATION_REF_RE.search(content or "")
    return match.group(1) if match else None


def get_latest_assistant_message(
    conversation_history: list[dict],
) -> Optional[str]:
    """Return the immediately preceding message content only if it is from the assistant."""
    if not conversation_history:
        return None
    last_message = conversation_history[-1]
    if last_message.get("role") != "assistant":
        return None
    return last_message.get("content") or ""


def was_preview_shown(
    confirmation_id: str,
    conversation_history: list[dict]
) -> bool:

    for message in reversed(conversation_history):

        if message.get("role") != "assistant":
            continue

        content = message.get("content") or ""

        if confirmation_id in content:
            return True

    return False


def get_confirmation_id(
    conversation_history: list[dict]
):
    """Recover the latest confirmation ID displayed to the user."""

    for message in reversed(conversation_history):

        if message.get("role") != "assistant":
            continue

        confirmation_id = extract_confirmation_id_from_text(
            message.get("content") or ""
        )

        if confirmation_id:
            return confirmation_id

    return None


_DISPLAYED_ORDER_ID_RE = re.compile(r"\bOrder\s+(?:ID\s*:\s*|#\s*)(\d+)\b", re.IGNORECASE)


def get_latest_order_id_from_history(conversation_history: list[dict]) -> Optional[int]:
    """Read only the numeric database order ID shown by a prior assistant turn."""
    for message in reversed(conversation_history or []):
        if message.get("role") != "assistant":
            continue
        match = _DISPLAYED_ORDER_ID_RE.search(message.get("content") or "")
        if match:
            try:
                return int(match.group(1))
            except (TypeError, ValueError):
                return None
    return None


def format_order_placement_response(order_data: dict) -> str:
    """Format placement with the numeric FoodOrder primary key only."""
    order_id = order_data.get("order_id")
    if isinstance(order_id, bool) or not isinstance(order_id, int):
        raise ValueError("The order service did not return a numeric database order ID.")
    return (
        "Your order has been placed successfully!\n\n"
        f"Order #{order_id}\n"
        f"Status: {order_data.get('status', 'PLACED')}\n"
        f"Total: {_format_inr(order_data.get('total', 0))}"
    )


ORDER_LIFECYCLE_STAGES = (
    "PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED"
)


def format_order_tracking_response(order_data: dict) -> str:
    """Render persisted tracking fields and lifecycle without model claims."""
    order_id = order_data.get("order_id")
    if isinstance(order_id, bool) or not isinstance(order_id, int):
        raise ValueError("The tracking service did not return a numeric database order ID.")

    lines = [f"Order #{order_id}", ""]
    status_value = order_data.get("status")
    status = str(status_value).upper() if status_value is not None else None
    if status:
        lines.append(f"Current status: {status}")
    restaurant = order_data.get("restaurant") or order_data.get("restaurant_name")
    if restaurant:
        lines.append(f"Restaurant: {restaurant}")
    if order_data.get("total") is not None:
        lines.append(f"Total: {_format_inr(order_data['total'])}")

    if status == "CANCELLED":
        if lines[-1] != "":
            lines.append("")
        lines.append("This order is cancelled.")
    elif status in ORDER_LIFECYCLE_STAGES:
        current_index = ORDER_LIFECYCLE_STAGES.index(status)
        labels = (
            "Order placed", "Order accepted", "Preparing your order",
            "Out for delivery", "Delivered",
        )
        if lines[-1] != "":
            lines.append("")
        lines.extend(
            f"{'✓' if index < current_index or status == 'DELIVERED' else '●' if index == current_index else '○'} {label}"
            for index, label in enumerate(labels)
        )
    return "\n".join(lines)


def is_latest_order_tracking_request(message: str) -> bool:
    text = (message or "").lower()
    return bool(re.search(
        r"\b(?:track|check|where(?:'s| is))\b.{0,30}\b(?:my|latest|recent|last)\s+order\b|"
        r"\btrack\s+(?:it|that order)\b",
        text,
    ))


def extract_explicit_order_id(message: str) -> Optional[int]:
    match = re.search(r"\b(?:order\s*#|order\s+id\s*[:#]?\s*)(\d+)\b", message or "", re.IGNORECASE)
    return int(match.group(1)) if match else None


def get_valid_order_preview(
    confirmation_id: str,
    user_id: str,
) -> Optional[dict[str, Any]]:
    """
    Retrieve an unused, unexpired OrderPreview owned by the authenticated user.
    Returns a plain dict snapshot so callers do not hold detached ORM instances.
    """
    if not confirmation_id or not user_id:
        return None

    db = SessionLocal()

    try:
        preview = db.query(OrderPreview).filter(
            OrderPreview.confirmation_id == confirmation_id,
            OrderPreview.user_id == user_id
        ).first()

        if not preview:
            return None

        if preview.used:
            return None

        expires_at = preview.expires_at
        if expires_at is None:
            return None
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        if expires_at <= datetime.now(timezone.utc):
            return None

        return {
            "confirmation_id": preview.confirmation_id,
            "user_id": preview.user_id,
            "restaurant_id": preview.restaurant_id,
            "total": preview.total,
            "confirmation_stage": preview.confirmation_stage,
            "expires_at": expires_at,
            "used": preview.used,
        }

    finally:
        db.close()


def transition_preview_to_second_confirmation(
    confirmation_id: str,
    user_id: str,
) -> Optional[dict[str, Any]]:
    """
    Atomically transition a valid, unused, unexpired high-value OrderPreview
    owned by user_id from AWAITING_FIRST_CONFIRMATION to AWAITING_SECOND_CONFIRMATION.
    Returns None without mutating state if any validation fails.
    """
    if not confirmation_id or not user_id:
        return None

    db = SessionLocal()

    try:
        preview = db.query(OrderPreview).filter(
            OrderPreview.confirmation_id == confirmation_id,
            OrderPreview.user_id == user_id
        ).with_for_update().first()

        if not preview:
            return None

        if preview.used:
            return None

        expires_at = preview.expires_at
        if expires_at is None:
            return None
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        if expires_at <= datetime.now(timezone.utc):
            return None

        if preview.total <= HIGH_VALUE_ORDER_THRESHOLD:
            return None

        if preview.confirmation_stage != PREVIEW_STAGE_AWAITING_FIRST:
            return None

        preview.confirmation_stage = PREVIEW_STAGE_AWAITING_SECOND
        db.commit()

        return {
            "confirmation_id": preview.confirmation_id,
            "user_id": preview.user_id,
            "restaurant_id": preview.restaurant_id,
            "total": preview.total,
            "confirmation_stage": preview.confirmation_stage,
            "expires_at": expires_at,
            "used": preview.used,
        }

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


def get_preview_total(confirmation_id: str, user_id: str):
    preview = get_valid_order_preview(confirmation_id, user_id)
    if not preview:
        return None
    return preview["total"]


def get_confirmation_state(
    conversation_history: list[dict],
    user_id: str,
) -> Optional[dict[str, Any]]:
    """
    Determine the authoritative confirmation state from the database for the
    confirmation reference shown in the immediately preceding assistant message.
    Client-supplied message text NEVER determines or advances the stage.
    """
    latest_assistant_message = get_latest_assistant_message(conversation_history)
    if not latest_assistant_message:
        return None

    confirmation_id = extract_confirmation_id_from_text(latest_assistant_message)
    if not confirmation_id:
        return None

    preview = get_valid_order_preview(confirmation_id, user_id)
    if not preview:
        return {
            "status": "invalid",
            "confirmation_id": confirmation_id,
        }

    total = preview["total"]
    db_stage = preview.get("confirmation_stage")
    if total > HIGH_VALUE_ORDER_THRESHOLD:
        if db_stage == PREVIEW_STAGE_AWAITING_FIRST:
            stage = "awaiting_first_confirmation"
        elif db_stage == PREVIEW_STAGE_AWAITING_SECOND:
            stage = "awaiting_second_confirmation"
        else:
            # Fail closed on missing, COMPLETED, or unexpected stage for high-value previews.
            return {
                "status": "invalid",
                "confirmation_id": confirmation_id,
            }
        return {
            "status": "valid",
            "is_high_value": True,
            "stage": stage,
            "confirmation_stage": db_stage,
            "confirmation_id": confirmation_id,
            "total": total,
            "restaurant_id": preview.get("restaurant_id"),
        }

    return {
        "status": "valid",
        "is_high_value": False,
        "stage": "awaiting_confirmation",
        "confirmation_stage": db_stage,
        "confirmation_id": confirmation_id,
        "total": total,
        "restaurant_id": preview.get("restaurant_id"),
    }


def _build_high_value_second_confirmation_message(
    confirmation_id: str,
    total: Any,
) -> str:
    formatted_total = _format_inr(total)
    return (
        f"Your total is {formatted_total}, which exceeds ₹2,000. "
        f"Please confirm once more: do you want to place this order for {formatted_total}? "
        f"Confirmation reference: {confirmation_id}\n\n"
        "Reply 'Yes, I confirm the additional amount' to place the order, "
        "or tell me what you want to change."
    )


def _coerce_min_rating(value: Any) -> float:
    if value is None or value == "":
        return 0.0
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(5.0, num))


def _coerce_max_price_band(value: Any) -> int:
    if value is None or value == "":
        return 5
    try:
        num = int(float(value))
    except (TypeError, ValueError):
        return 5
    if num < 1:
        return 5
    return min(5, num)


def _apply_session_allergens_to_search(
    result: dict,
    user,
    session_allergens: list[str],
    searched_city: str,
    requested_cuisine: str,
    effective_diet: Optional[str] = None,
    max_price: Optional[int] = None,
    spicy_requested: bool = False,
) -> dict:
    """
    Enforce effective diet and session allergens at the DISH level (never relying
    on restaurant cuisine name) and prioritize restaurants with dishes matching
    requested numeric budget and spice constraints.
    """
    if not isinstance(result, dict):
        return result

    active_diet = (effective_diet or getattr(user, "diet", None) or "veg").lower().strip()
    restaurants = result.get("restaurants") or []
    db = SessionLocal()
    try:
        filtered = []
        extra = set(session_allergens) - set(normalize_allergens(user.allergens))
        need_dish_recheck = bool(extra) or active_diet != (getattr(user, "diet", "") or "").lower().strip() or max_price is not None or spicy_requested
        for rest in restaurants:
            if need_dish_recheck:
                dishes = db.query(Dish).filter(Dish.restaurant_id == rest.get("id")).all()
                eligible = [
                    d for d in dishes
                    if is_dish_allowed(d, user, extra_allergens=session_allergens)
                    and dish_dict_satisfies_diet(
                        {"veg_type": d.veg_type, "jain_friendly": d.jain_friendly},
                        active_diet,
                    )
                ]
                if not eligible:
                    continue
                updated = dict(rest)
                updated["eligible_dish_count"] = len(eligible)
                if max_price is not None or spicy_requested:
                    matching = [
                        d for d in eligible
                        if _dish_matches_query_constraints(
                            {"price": d.price, "spice_level": d.spice_level},
                            max_price=max_price,
                            spicy_requested=spicy_requested,
                        )
                    ]
                    updated["matching_dish_count"] = len(matching)
                filtered.append(updated)
            else:
                filtered.append(rest)

        # Rank restaurants with dishes actually matching requested budget/spice first
        # (so e.g. Seafood restaurants with only expensive mild Veg Thalis don't crowd
        # out affordable spicy vegetarian restaurants).
        if max_price is not None or spicy_requested:
            filtered.sort(
                key=lambda r: (
                    1 if r.get("matching_dish_count", 0) > 0 else 0,
                    r.get("matching_dish_count", 0),
                    float(r.get("rating") or 0.0),
                ),
                reverse=True,
            )

        enriched = dict(result)
        enriched["restaurants"] = filtered
        enriched["count"] = len(filtered)
        enriched["searched_city"] = searched_city
        enriched["applied_diet"] = active_diet
        enriched["applied_allergens"] = session_allergens
        if max_price is not None:
            enriched["requested_max_price"] = max_price
        if spicy_requested:
            enriched["requested_spicy"] = True
            enriched["spicy_min_level"] = SPICY_MIN_LEVEL

        if not filtered:
            available_cuisines = sorted({
                r.cuisine
                for r in db.query(Restaurant).filter(
                    Restaurant.city.ilike(f"%{searched_city}%"),
                    Restaurant.is_open == True,
                ).all()
                if r.cuisine
            })
            enriched["requested_cuisine"] = requested_cuisine
            enriched["available_cuisines_in_city"] = available_cuisines
            enriched["note"] = (
                f"No matching open restaurants found in {searched_city}"
                + (f" for cuisine '{requested_cuisine}'" if requested_cuisine else "")
                + f" with {active_diet} dishes"
                + ". Do NOT silently substitute another city or change the user's diet."
            )
        elif (max_price is not None or spicy_requested) and not any(r.get("matching_dish_count", 0) > 0 for r in filtered):
            enriched["note"] = (
                f"None of these restaurants currently have {active_diet} dishes matching all requested "
                "budget/spice filters. Explain this honestly and ask if the user wants to relax their "
                "budget, spice, or diet preference — NEVER change their diet automatically."
            )

        return enriched
    finally:
        db.close()


def _dish_satisfies_allergen_exclusion(
    dish: dict,
    forbidden: set[str],
) -> bool:
    """
    Fail closed when allergen restrictions are active and allergen metadata is
    missing, None, or not an explicit collection.
    """
    if not forbidden:
        return True
    if not isinstance(dish, dict) or "allergens" not in dish:
        return False
    raw = dish.get("allergens")
    if not has_known_allergen_data(raw):
        return False
    return not forbidden.intersection(set(normalize_allergens(raw)))


def _apply_session_allergens_to_menu(
    result: dict,
    user,
    session_allergens: list[str],
    effective_diet: Optional[str] = None,
) -> dict:
    """Filter menu dishes by authoritative effective_diet and normalized session allergens."""
    if not isinstance(result, dict):
        return result

    active_diet = (effective_diet or getattr(user, "diet", None) or "veg").lower().strip()
    menu = result.get("menu") or []
    forbidden = set(normalize_allergens(session_allergens))
    filtered_menu = [
        dish for dish in menu
        if dish_dict_satisfies_diet(dish, active_diet)
        and _dish_satisfies_allergen_exclusion(dish, forbidden)
    ]

    enriched = dict(result)
    enriched["menu"] = filtered_menu
    enriched["count"] = len(filtered_menu)
    enriched["applied_diet"] = active_diet
    enriched["applied_allergens"] = sorted(forbidden)
    duplicates = find_duplicate_dish_names(filtered_menu)
    if duplicates:
        enriched["duplicate_dish_names"] = duplicates
    else:
        enriched.pop("duplicate_dish_names", None)
    return enriched


def _assert_dish_safe_for_session(dish_id: str, user, session_allergens: list[str]) -> None:
    """Reject add_to_cart before calling MCP if dish violates session allergens."""
    if not session_allergens:
        return
    db = SessionLocal()
    try:
        dish = db.query(Dish).filter(Dish.id == dish_id).first()
        if dish:
            validate_dish(dish, user, extra_allergens=session_allergens)
    finally:
        db.close()


def _assert_dish_selection_valid(
    dish_id: str,
    user,
    current_user_message: str,
    conversation_history: list[dict],
    session_allergens: list[str],
) -> None:
    """Reject add_to_cart when variant/price does not match the exact DB dish record."""
    if not dish_id:
        return
    db = SessionLocal()
    try:
        dish = db.query(Dish).filter(Dish.id == dish_id).first()
        if not dish:
            return
        restaurant_dishes = db.query(Dish).filter(
            Dish.restaurant_id == dish.restaurant_id
        ).all()
        validate_dish_selection_against_menu(
            dish=dish,
            restaurant_dishes=restaurant_dishes,
            user=user,
            current_user_message=current_user_message,
            conversation_history=conversation_history,
            extra_allergens=session_allergens,
        )
    finally:
        db.close()


def _ensure_authoritative_cart_response(
    llm_text: str,
    tool_events: list[dict],
) -> str:
    """
    Guarantee that after a successful add_to_cart call, the reply never reports
    an LLM-invented price or variant that conflicts with backend DB data.
    """
    last_add = None
    for event in reversed(tool_events):
        if event.get("tool") == "add_to_cart" and event.get("result", {}).get("success"):
            last_add = event["result"].get("data") or {}
            break

    if not last_add:
        return llm_text

    unit_price = last_add.get("unit_price")
    subtotal = last_add.get("subtotal")
    cart_total = last_add.get("cart_total")
    budget = last_add.get("budget")
    dish_id = last_add.get("dish_id")
    dish_name = str(last_add.get("dish_name") or "")
    quantity = last_add.get("quantity", 1)

    if unit_price is None or cart_total is None:
        return llm_text

    allowed_prices = {int(round(float(unit_price))), int(round(float(cart_total)))}
    if subtotal is not None:
        allowed_prices.add(int(round(float(subtotal))))
    if budget is not None:
        allowed_prices.add(int(round(float(budget))))
        allowed_prices.add(int(round(float(budget) - float(cart_total))))

    claimed_prices = extract_explicit_prices(llm_text)
    price_mismatch = any(p not in allowed_prices for p in claimed_prices)

    _, actual_variant = parse_dish_base_and_variant(dish_name)
    claimed_variants = extract_requested_variants(llm_text)
    variant_mismatch = any(v != actual_variant for v in claimed_variants)

    if not price_mismatch and not variant_mismatch:
        return llm_text

    resolved_subtotal = subtotal if subtotal is not None else unit_price * quantity
    remaining = (budget - cart_total) if budget is not None else None
    lines = [
        "Added to your cart (verified from menu database):",
        f"- **{dish_name}** (`{dish_id}`) × {quantity}",
        f"- Unit price: ₹{unit_price}",
        f"- Item subtotal: ₹{resolved_subtotal}",
        f"- Cart total: ₹{cart_total}",
    ]
    if remaining is not None:
        lines.append(f"- Remaining budget: ₹{remaining}")
    return "\n".join(lines)


def _dish_matches_query_constraints(
    dish: dict,
    *,
    max_price: Optional[int] = None,
    spicy_requested: bool = False,
) -> bool:
    """Return True when a menu dish record satisfies requested numeric budget & spice constraints."""
    if max_price is not None:
        price = dish.get("price")
        if price is None:
            return False
        try:
            if float(price) > float(max_price):
                return False
        except (TypeError, ValueError):
            return False
    if spicy_requested:
        spice = dish.get("spice_level")
        if spice is None:
            return False
        try:
            if int(spice) < SPICY_MIN_LEVEL:
                return False
        except (TypeError, ValueError):
            return False
    return True


def _apply_query_constraints_to_menu(
    result: dict,
    *,
    current_user_message: str,
    conversation_history: list[dict],
) -> dict:
    """
    Annotate get_menu output with explicit numeric budget and spice constraints
    extracted from the user's request while keeping result['menu'] intact for
    variant/disambiguation safety.
    """
    if not isinstance(result, dict):
        return result
    query_text = " ".join(
        [current_user_message or ""]
    )
    max_price = extract_requested_max_price(query_text)
    spicy_req = is_spicy_requested(query_text)
    if max_price is None and not spicy_req and conversation_history:
        recent_user = " ".join(
            (m.get("content") or "")
            for m in conversation_history[-4:]
            if m.get("role") == "user"
        )
        if max_price is None:
            max_price = extract_requested_max_price(recent_user)
        if not spicy_req:
            spicy_req = is_spicy_requested(recent_user)

    enriched = dict(result)
    dishes = enriched.get("menu") or []
    if max_price is not None:
        enriched["requested_max_price"] = max_price
    if spicy_req:
        enriched["requested_spicy"] = True
        enriched["spicy_min_level"] = SPICY_MIN_LEVEL
    if max_price is not None or spicy_req:
        matching = [
            d for d in dishes
            if _dish_matches_query_constraints(
                d,
                max_price=max_price,
                spicy_requested=spicy_req,
            )
        ]
        enriched["matching_dish_count"] = len(matching)
        enriched["matching_dish_ids"] = [d.get("id") for d in matching if d.get("id")]
    return enriched


def _is_incorrect_spicy_claim(text: str, dish_name: str, dish_id: str) -> bool:
    """Return True if a sentence/line labels a mild/non-spicy dish as spicy."""
    if not text:
        return False
    name_l = (dish_name or "").lower().strip()
    id_l = (dish_id or "").lower().strip()
    for line in text.splitlines():
        ll = line.lower()
        if not ((id_l and id_l in ll) or (name_l and name_l in ll)):
            continue
        if re.search(r"\b(?:not\s+spicy|non[- ]?spicy|mild|spice\s*level\s*[:=]?\s*[012]\b|spice\s*[012]\s*/\s*5)", ll):
            continue
        if re.search(r"\bspicy\b", ll):
            return True
    return False


def _format_dish_grounding_line(
    dish: dict,
    *,
    restaurant_name: str = "",
    restaurant_id: str = "",
    session_allergens: Optional[list[str]] = None,
) -> str:
    allergen_str = format_allergen_status(
        dish.get("allergens") if isinstance(dish, dict) and "allergens" in dish else None,
        restricted_allergens=session_allergens,
    )
    spice_val = dish.get("spice_level")
    spice_str = f"Spice {spice_val}/5" if spice_val is not None else "Spice: unknown"
    rest_part = ""
    if restaurant_name:
        rest_part = f" | {restaurant_name} (`{restaurant_id}`)" if restaurant_id else f" | {restaurant_name}"
    prep_part = f" | {dish.get('prep_minutes')} min" if dish.get("prep_minutes") is not None else ""
    rating_part = f" | ★{dish.get('rating')}" if dish.get("rating") is not None else ""
    return (
        f"- **{dish.get('name')}** (`{dish.get('id')}`){rest_part} — "
        f"₹{dish.get('price')} | {spice_str}{prep_part}{rating_part} | {allergen_str}"
    )


def _format_grounded_menu_response(
    menu_data: dict,
    *,
    max_price: Optional[int] = None,
    spicy_requested: bool = False,
    session_allergens: Optional[list[str]] = None,
    effective_diet: Optional[str] = None,
) -> str:
    """Build a warm, 100% tool-grounded menu summary using only authoritative DB fields."""
    rest_name = menu_data.get("restaurant_name") or "Selected restaurant"
    rest_id = menu_data.get("restaurant_id") or ""
    active_diet = (effective_diet or menu_data.get("applied_diet") or "veg").lower().strip()
    forbidden = set(normalize_allergens(session_allergens))
    dishes = [
        d for d in (menu_data.get("menu") or [])
        if dish_dict_satisfies_diet(d, active_diet)
        and _dish_satisfies_allergen_exclusion(d, forbidden)
    ]
    allergens_note = (
        f" (excluding {', '.join(session_allergens)})"
        if session_allergens
        else ""
    )

    matching = [
        d for d in dishes
        if _dish_matches_query_constraints(
            d,
            max_price=max_price,
            spicy_requested=spicy_requested,
        )
    ]

    diet_label = {"veg": "vegetarian", "jain": "Jain", "eggetarian": "eggetarian"}.get(active_diet, "")
    criteria_parts = []
    if spicy_requested:
        criteria_parts.append(f"spicy (spice level {SPICY_MIN_LEVEL}/5+)")
    if diet_label:
        criteria_parts.append(diet_label)
    if max_price is not None:
        criteria_parts.append(f"under ₹{max_price}")
    criteria_label = " ".join(criteria_parts)

    rest_label = f"**{rest_name}** (`{rest_id}`)" if rest_id else f"**{rest_name}**"

    if not matching:
        if criteria_label:
            return (
                f"I checked {rest_label}{allergens_note}, and there are no "
                f"{criteria_label} dishes on its eligible menu right now. "
                "I won't change your dietary preference automatically or relax your filters — "
                "would you like me to check another restaurant or adjust a filter?"
            )
        return (
            f"I checked {rest_label}{allergens_note}, and there are no eligible dishes "
            "available right now. Would you like to try another restaurant or adjust your preference?"
        )

    header = (
        f"Here are the verified {criteria_label} dishes from {rest_label}{allergens_note}:"
        if criteria_label
        else f"Here are the verified eligible dishes from {rest_label}{allergens_note}:"
    )

    lines = [header]
    for d in matching[:12]:
        lines.append(
            _format_dish_grounding_line(
                d,
                restaurant_name=rest_name,
                restaurant_id=rest_id,
                session_allergens=session_allergens,
            )
        )

    duplicates = find_duplicate_dish_names(matching[:12])
    if duplicates:
        lines.append(
            "\nNote: Multiple entries share the same name with separate dish IDs and prices. "
            "Please confirm the exact `dish_id` before adding to your cart."
        )

    if len(matching) > 12:
        lines.append(f"\nShowing 12 of {len(matching)} matching dishes.")

    return "\n".join(lines)


def _format_grounded_multi_menu_response(
    menu_events: list[dict],
    *,
    max_price: Optional[int] = None,
    spicy_requested: bool = False,
    session_allergens: Optional[list[str]] = None,
    effective_diet: Optional[str] = None,
    searched_city: Optional[str] = None,
    searched_restaurants: Optional[list[dict]] = None,
) -> str:
    """
    Build a 100% tool-grounded dish listing aggregated across one or more
    authoritative get_menu results. Every displayed dish includes its name,
    restaurant name, dish ID, price, spice level, and allergen information.
    """
    if not menu_events:
        return "I couldn't retrieve menu details right now. Please try again."
    if len(menu_events) == 1 and menu_events[0].get("restaurant_name") and "menu" in menu_events[0]:
        return _format_grounded_menu_response(
            menu_events[0],
            max_price=max_price,
            spicy_requested=spicy_requested,
            session_allergens=session_allergens,
            effective_diet=effective_diet,
        )

    active_diet = (
        effective_diet
        or menu_events[0].get("applied_diet")
        or "veg"
    ).lower().strip()
    forbidden = set(normalize_allergens(session_allergens))
    diet_label = {"veg": "vegetarian", "jain": "Jain", "eggetarian": "eggetarian"}.get(active_diet, active_diet)
    allergens_note = f" (excluding {', '.join(sorted(forbidden))})" if forbidden else ""

    criteria_parts = []
    if spicy_requested:
        criteria_parts.append(f"spicy (spice level {SPICY_MIN_LEVEL}/5+)")
    if diet_label:
        criteria_parts.append(diet_label)
    if max_price is not None:
        criteria_parts.append(f"under ₹{max_price}")
    criteria_label = " ".join(criteria_parts)

    checked_labels = []
    matched_entries: list[tuple[dict, str, str]] = []
    for menu_data in menu_events:
        rname = str(menu_data.get("restaurant_name") or "Selected restaurant").strip()
        rid = str(menu_data.get("restaurant_id") or "").strip()
        if rname:
            checked_labels.append(f"**{rname}** (`{rid}`)" if rid else f"**{rname}**")
        for dish in menu_data.get("menu") or []:
            if not dish_dict_satisfies_diet(dish, active_diet):
                continue
            if not _dish_satisfies_allergen_exclusion(dish, forbidden):
                continue
            if not _dish_matches_query_constraints(
                dish,
                max_price=max_price,
                spicy_requested=spicy_requested,
            ):
                continue
            matched_entries.append((dish, rname, rid))

    city_label = searched_city or next((m.get("city") for m in menu_events if m.get("city")), "")
    city_part = f" in **{city_label}**" if city_label else ""

    if not matched_entries:
        if not checked_labels or checked_labels == ["**Selected restaurant**"]:
            checked_labels = [
                f"**{r.get('name')}** (`{r.get('id')}`)" if r.get("id") else f"**{r.get('name')}**"
                for r in (searched_restaurants or [])[:6]
                if r.get("name")
            ]
        checked_str = ", ".join(checked_labels[:6]) or "the retrieved menus"
        return (
            f"I checked menus for {checked_str}{city_part}{allergens_note}, and found no "
            f"{criteria_label or 'eligible'} dishes matching all of your constraints right now. "
            "I won't change your dietary preference automatically or relax your allergen, price, or spice filters — "
            "would you like to adjust a filter or check other restaurants?"
        )

    header = (
        f"Here are verified {criteria_label} dishes{city_part}{allergens_note} "
        f"from checked menus ({len(matched_entries)} matching):"
        if criteria_label
        else f"Here are verified eligible dishes{city_part}{allergens_note} "
        f"from checked menus ({len(matched_entries)} matching):"
    )

    lines = [header]
    shown = matched_entries[:18]
    for dish, rname, rid in shown:
        lines.append(
            _format_dish_grounding_line(
                dish,
                restaurant_name=rname,
                restaurant_id=rid,
                session_allergens=session_allergens,
            )
        )

    if len(matched_entries) > len(shown):
        lines.append(f"\nShowing {len(shown)} of {len(matched_entries)} matching dishes.")

    return "\n".join(lines)


def _format_grounded_search_response(
    search_data: dict,
    *,
    effective_diet: str,
    session_allergens: Optional[list[str]] = None,
    max_price: Optional[int] = None,
    spicy_requested: bool = False,
) -> str:
    """Build a truthful search summary grounded strictly in the visible search_restaurants slice."""
    city = search_data.get("searched_city") or "your city"
    restaurants = (search_data.get("restaurants") or [])[:VISIBLE_SEARCH_RESTAURANT_LIMIT]
    active_diet = (effective_diet or "veg").lower().strip()
    diet_label = {"veg": "vegetarian", "jain": "Jain", "eggetarian": "eggetarian"}.get(active_diet, active_diet)
    allergens_note = f" (excluding {', '.join(session_allergens)})" if session_allergens else ""

    if not restaurants:
        return (
            f"I didn't find any open restaurants in **{city}** with matching {diet_label} dishes"
            f"{allergens_note} right now. I won't relax your dietary, allergen, price, or spice filters automatically — "
            "would you like to adjust your filters or try another city?"
        )

    if (max_price is not None or spicy_requested) and not any(r.get("matching_dish_count", 0) > 0 for r in restaurants):
        parts = []
        if spicy_requested:
            parts.append("spicy")
        parts.append(diet_label)
        if max_price is not None:
            parts.append(f"under ₹{max_price}")
        return (
            f"I checked open restaurants in **{city}**{allergens_note}, and none currently have "
            f"{' '.join(parts)} dishes. I won't change your dietary preference automatically — "
            "would you like to relax the budget/spice filter or update your preference?"
        )

    lines = [
        f"Here are open restaurants in **{city}** with eligible {diet_label} dishes{allergens_note}:"
    ]
    for r in restaurants:
        match_part = (
            f" | {r['matching_dish_count']} matching"
            if "matching_dish_count" in r
            else ""
        )
        lines.append(
            f"- **{r.get('name')}** (`{r.get('id')}`) — {r.get('cuisine')} "
            f"| ★{r.get('rating')} | {r.get('eligible_dish_count', 0)} {diet_label} dishes{match_part}"
        )
    lines.append("\nI haven't pulled individual menus yet — tell me which restaurant's menu you'd like to view!")
    return "\n".join(lines)


def _get_all_authoritative_menu_events(tool_events: list[dict]) -> list[dict]:
    """Return deduplicated successful get_menu payloads in order (latest per restaurant_id)."""
    by_id: dict[str, dict] = {}
    order: list[str] = []
    for ev in tool_events or []:
        if ev.get("tool") != "get_menu":
            continue
        res = ev.get("result")
        if not isinstance(res, dict) or res.get("success") is not True:
            continue
        data = res.get("data")
        if not isinstance(data, dict):
            continue
        rid = str(data.get("restaurant_id") or data.get("restaurant_name") or len(order))
        if rid not in by_id:
            order.append(rid)
        by_id[rid] = data
    return [by_id[rid] for rid in order]


def _menu_reply_missing_required_dish_fields(
    llm_text: str,
    menu_events: list[dict],
    *,
    active_diet: str,
    session_allergens: Optional[list[str]],
    max_price: Optional[int],
    spicy_requested: bool,
) -> bool:
    """
    When a user asks to see available dishes, verify that the assistant reply
    actually lists at least one verified matching dish with its required fields
    (dish ID, restaurant name, price, spice level, and allergen info).
    """
    text_l = (llm_text or "").lower()
    forbidden = set(normalize_allergens(session_allergens))
    matching_entries: list[tuple[dict, str]] = []
    for menu_data in menu_events:
        rname = str(menu_data.get("restaurant_name") or "").strip()
        for d in menu_data.get("menu") or []:
            if not dish_dict_satisfies_diet(d, active_diet):
                continue
            if not _dish_satisfies_allergen_exclusion(d, forbidden):
                continue
            if not _dish_matches_query_constraints(d, max_price=max_price, spicy_requested=spicy_requested):
                continue
            matching_entries.append((d, rname))

    if not matching_entries:
        # Honest no-match wording required when 0 dishes satisfy constraints.
        has_no_match = bool(re.search(r"\b(?:no|none|didn't\s+find|do(?:es)?\s+not\s+have|0\s+matching)\b", text_l))
        if not has_no_match:
            return True
        # Never claim any checked dish ID is available when none match.
        for menu_data in menu_events:
            for d in menu_data.get("menu") or []:
                did = str(d.get("id") or "").lower()
                if did and re.search(rf"\b{re.escape(did)}\b", text_l):
                    return True
        return False

    has_complete_dish = False
    for d, rname in matching_entries:
        did = str(d.get("id") or "").lower()
        price = d.get("price")
        if not did or not re.search(rf"\b{re.escape(did)}\b", text_l):
            continue
        if rname and rname.lower() not in text_l:
            continue
        if price is not None and f"₹{price}" not in llm_text and str(price) not in llm_text:
            continue
        if "spice" not in text_l:
            continue
        if "allergen" not in text_l:
            continue
        has_complete_dish = True
        break
    return not has_complete_dish


def _select_authoritative_menu_event(
    llm_text: str,
    tool_events: list[dict],
) -> Optional[dict]:
    """
    Pick the authoritative get_menu tool payload corresponding to the assistant's reply.
    If multiple get_menu calls occurred in one turn, prefer the one named in llm_text.
    """
    menu_events = [
        ev["result"]["data"]
        for ev in (tool_events or [])
        if ev.get("tool") == "get_menu"
        and isinstance(ev.get("result"), dict)
        and ev["result"].get("success") is True
        and isinstance(ev["result"].get("data"), dict)
    ]
    if not menu_events:
        return None
    if len(menu_events) == 1:
        return menu_events[0]
    text_l = (llm_text or "").lower()
    for data in reversed(menu_events):
        rname = str(data.get("restaurant_name") or "").lower().strip()
        rid = str(data.get("restaurant_id") or "").lower().strip()
        if (rname and rname in text_l) or (rid and re.search(rf"\b{re.escape(rid)}\b", text_l)):
            return data
    return menu_events[-1]


def _ensure_authoritative_menu_response(
    llm_text: str,
    tool_events: list[dict],
    *,
    current_user_message: str,
    conversation_history: list[dict],
    session_allergens: Optional[list[str]] = None,
    effective_diet: Optional[str] = None,
) -> str:
    """
    Enforce response grounding identically for Groq and Ollama after get_menu /
    search_restaurants tool calls. Replaces dietary violations, intent reversals,
    hallucinated restaurant names, above-budget recommendations, incorrect spicy
    claims, fabricated prices, or allergen-violating recommendations with a
    verified backend-grounded summary.
    """
    # Do not overwrite an authoritative add_to_cart confirmation.
    if any(
        ev.get("tool") == "add_to_cart" and (ev.get("result") or {}).get("success") is True
        for ev in (tool_events or [])
    ):
        return llm_text

    auth_menu = _select_authoritative_menu_event(llm_text, tool_events)
    active_diet = (
        effective_diet
        or (auth_menu or {}).get("applied_diet")
        or "veg"
    ).lower().strip()

    if not auth_menu:
        # Even without get_menu, enforce diet grounding on search_restaurants replies.
        search_events = [
            ev["result"]["data"]
            for ev in (tool_events or [])
            if ev.get("tool") == "search_restaurants"
            and isinstance(ev.get("result"), dict)
            and ev["result"].get("success") is True
            and isinstance(ev["result"].get("data"), dict)
        ]
        if search_events and is_dish_listing_request(current_user_message):
            city = search_events[-1].get("searched_city") or extract_explicit_city(
                current_user_message, conversation_history
            ) or "the requested city"
            return (
                f"I couldn't verify any dishes in {city} because menu details weren't available. "
                "I won't infer dish availability from restaurant search results. Please try again."
            )
        if search_events and contains_nonveg_intent_or_dish_claim(llm_text, active_diet):
            last_search = search_events[-1]
            return _format_grounded_search_response(
                last_search,
                effective_diet=active_diet,
                session_allergens=session_allergens,
                max_price=last_search.get("requested_max_price") or extract_requested_max_price(current_user_message),
                spicy_requested=bool(last_search.get("requested_spicy")) or is_spicy_requested(current_user_message),
            )
        return llm_text

    # Dish listing requests are rendered from the complete set of authoritative
    # menu payloads. This also keeps Groq and Ollama behavior identical when a
    # provider only returns a restaurant summary or names a different menu.
    if is_dish_listing_request(current_user_message):
        menu_events = _get_all_authoritative_menu_events(tool_events)
        return _format_grounded_multi_menu_response(
            menu_events,
            max_price=extract_requested_max_price(current_user_message),
            spicy_requested=is_spicy_requested(current_user_message),
            session_allergens=session_allergens,
            effective_diet=active_diet,
            searched_city=extract_explicit_city(current_user_message, conversation_history),
            searched_restaurants=next((
                ev["result"]["data"].get("restaurants", [])
                for ev in reversed(tool_events or [])
                if ev.get("tool") == "search_restaurants"
                and (ev.get("result") or {}).get("success") is True
            ), []),
        )

    dishes = auth_menu.get("menu") or []
    auth_rest_name = str(auth_menu.get("restaurant_name") or "").strip()
    auth_rest_id = str(auth_menu.get("restaurant_id") or "").strip()

    max_price = auth_menu.get("requested_max_price")
    if max_price is None:
        max_price = extract_requested_max_price(current_user_message)
    spicy_req = bool(auth_menu.get("requested_spicy")) or is_spicy_requested(current_user_message)

    text_l = (llm_text or "").lower()
    violation = False

    # 0. Dietary intent reversal or non-veg/seafood dish claims for veg/jain users.
    if contains_nonveg_intent_or_dish_claim(llm_text, active_diet):
        violation = True

    # 0b. Explicit endorsement of a dish record whose veg_type violates active_diet.
    if not violation:
        for d in dishes:
            if dish_dict_satisfies_diet(d, active_diet):
                continue
            did = str(d.get("id") or "").lower()
            if did and re.search(rf"\b{re.escape(did)}\b", text_l):
                violation = True
                break

    # 1. Restaurant name mismatch: LLM mentions a DIFFERENT restaurant from search/menu tool results.
    known_restaurants: list[tuple[str, str]] = []
    for ev in tool_events or []:
        if not (ev.get("result") or {}).get("success"):
            continue
        data = (ev.get("result") or {}).get("data") or {}
        if ev.get("tool") == "search_restaurants":
            for r in data.get("restaurants") or []:
                known_restaurants.append((str(r.get("id") or ""), str(r.get("name") or "")))
        elif ev.get("tool") == "get_menu":
            known_restaurants.append((str(data.get("restaurant_id") or ""), str(data.get("restaurant_name") or "")))

    other_mentioned = [
        (rid, rname)
        for rid, rname in known_restaurants
        if rname
        and rid != auth_rest_id
        and rname.lower() != auth_rest_name.lower()
        and rname.lower() in text_l
    ]
    if other_mentioned and auth_rest_name.lower() not in text_l:
        violation = True

    # 2. Fabricated price not present in authoritative menu or requested max_price.
    if not violation:
        allowed_prices = {
            int(round(float(d["price"])))
            for d in dishes
            if d.get("price") is not None
        }
        if max_price is not None:
            allowed_prices.add(int(max_price))
        claimed_prices = extract_explicit_prices(llm_text)
        if any(p not in allowed_prices for p in claimed_prices):
            violation = True

    # 3. Above-budget dish recommendation (only flag explicit budget violations).
    if max_price is not None and not violation:
        claimed_prices = extract_explicit_prices(llm_text)
        if any(p > int(max_price) for p in claimed_prices if p != int(max_price)):
            violation = True
        else:
            for d in dishes:
                try:
                    if float(d.get("price", 0)) <= float(max_price):
                        continue
                except (TypeError, ValueError):
                    continue
                did = str(d.get("id") or "").lower()
                dname = str(d.get("name") or "").lower()
                if did and re.search(rf"\b{re.escape(did)}\b", text_l):
                    violation = True
                    break
                if dname and dname in text_l:
                    # Only flag if there is no matching <= max_price dish sharing the exact name.
                    has_affordable_same_name = any(
                        str(other.get("name") or "").lower() == dname
                        and float(other.get("price", float("inf"))) <= float(max_price)
                        for other in dishes
                    )
                    if not has_affordable_same_name:
                        violation = True
                        break

    # 4. Incorrect spicy claim on a dish whose DB spice_level < SPICY_MIN_LEVEL.
    if not violation:
        for d in dishes:
            spice = d.get("spice_level")
            try:
                is_spicy = spice is not None and int(spice) >= SPICY_MIN_LEVEL
            except (TypeError, ValueError):
                is_spicy = False
            if is_spicy:
                continue
            dname = str(d.get("name") or "")
            did = str(d.get("id") or "")
            if _is_incorrect_spicy_claim(llm_text, dname, did):
                has_spicy_same_name = any(
                    str(other.get("name") or "").lower() == dname.lower()
                    and other.get("spice_level") is not None
                    and int(other["spice_level"]) >= SPICY_MIN_LEVEL
                    for other in dishes
                )
                if not has_spicy_same_name or (did and did.lower() in text_l):
                    violation = True
                    break

    # 5. Allergen safety net: never endorse a dish containing a session-forbidden allergen.
    if not violation and session_allergens:
        forbidden = set(normalize_allergens(session_allergens))
        for d in dishes:
            overlap = forbidden.intersection(set(normalize_allergens(d.get("allergens"))))
            if overlap:
                did = str(d.get("id") or "").lower()
                if did and re.search(rf"\b{re.escape(did)}\b", text_l):
                    violation = True
                    break

    if not violation:
        return llm_text

    return _format_grounded_menu_response(
        auth_menu,
        max_price=max_price,
        spicy_requested=spicy_req,
        session_allergens=session_allergens,
        effective_diet=active_diet,
    )


def _assert_cart_safe_for_session(user, session_allergens: list[str]) -> None:
    """Reject preview_order/place_order if any cart item violates session allergens."""
    if not session_allergens:
        return
    db = SessionLocal()
    try:
        cart_items = db.query(CartItem).filter(CartItem.user_id == user.id).all()
        for item in cart_items:
            dish = db.query(Dish).filter(Dish.id == item.dish_id).first()
            if dish:
                validate_dish(dish, user, extra_allergens=session_allergens)
    finally:
        db.close()


# ==================================================
# PER-USER CONVERSATION CONTEXT CACHE
# Avoids redundant search_restaurants / get_menu lookups during follow-ups
# while keeping every user isolated and validating cart/order calls live.
# ==================================================

_CONTEXT_CACHE_LOCK = threading.Lock()
_USER_CONTEXT_CACHE: dict[str, dict[str, Any]] = {}
_CONTEXT_TTL_SECONDS = 1800  # 30 minutes

_EXPLICIT_MENU_REQUEST_RE = re.compile(
    r"\b(?:show|view|see|display|fetch|refresh|reload|get|list|open)\b.{0,20}\bmenu\b"
    r"|\bmenu\s+(?:again|please|now)\b"
    r"|\bfull\s+menu\b",
    re.IGNORECASE,
)

_EXPLICIT_SEARCH_REQUEST_RE = re.compile(
    r"\b(?:search\s+again|refresh\s+restaurants|other\s+restaurants|different\s+restaurants?"
    r"|more\s+restaurants|another\s+restaurant|change\s+city|new\s+search)\b",
    re.IGNORECASE,
)


def clear_user_context(user_id: str) -> None:
    """Clear cached restaurant/menu context for a single authenticated user."""
    if not user_id:
        return
    with _CONTEXT_CACHE_LOCK:
        _USER_CONTEXT_CACHE.pop(str(user_id), None)


def _get_user_context(user_id: str) -> dict[str, Any]:
    if not user_id:
        return {}
    key = str(user_id)
    now = time.time()
    with _CONTEXT_CACHE_LOCK:
        entry = _USER_CONTEXT_CACHE.get(key)
        if not entry:
            return {}
        if now - entry.get("updated_at", 0) > _CONTEXT_TTL_SECONDS:
            _USER_CONTEXT_CACHE.pop(key, None)
            return {}
        return dict(entry)


def _save_user_menu_context(
    user_id: str,
    *,
    restaurant_id: str,
    restaurant_name: str,
    diet: str,
    allergens: list[str],
    menu_data: dict[str, Any],
) -> None:
    if not user_id:
        return
    key = str(user_id)
    now = time.time()
    with _CONTEXT_CACHE_LOCK:
        entry = _USER_CONTEXT_CACHE.setdefault(key, {})
        entry["updated_at"] = now
        entry["menu"] = {
            "restaurant_id": restaurant_id,
            "restaurant_name": restaurant_name,
            "diet": (diet or "").lower().strip(),
            "allergens": sorted(allergens or []),
            "data": dict(menu_data),
            "saved_at": now,
        }


def _save_user_search_context(
    user_id: str,
    *,
    city: str,
    cuisine: str,
    min_rating: float,
    max_price_band: int,
    diet: str,
    allergens: list[str],
    search_data: dict[str, Any],
) -> None:
    if not user_id:
        return
    key = str(user_id)
    now = time.time()
    with _CONTEXT_CACHE_LOCK:
        entry = _USER_CONTEXT_CACHE.setdefault(key, {})
        entry["updated_at"] = now
        entry["search"] = {
            "city": (city or "").lower().strip(),
            "cuisine": (cuisine or "").lower().strip(),
            "min_rating": float(min_rating),
            "max_price_band": int(max_price_band),
            "diet": (diet or "").lower().strip(),
            "allergens": sorted(allergens or []),
            "data": dict(search_data),
            "saved_at": now,
        }


def get_cached_menu_context(user_id: str) -> Optional[dict[str, Any]]:
    return _get_user_context(user_id).get("menu")


def get_cached_search_context(user_id: str) -> Optional[dict[str, Any]]:
    return _get_user_context(user_id).get("search")


def is_explicit_menu_request(message: str) -> bool:
    return bool(_EXPLICIT_MENU_REQUEST_RE.search(message or ""))


def is_explicit_search_request(message: str) -> bool:
    return bool(_EXPLICIT_SEARCH_REQUEST_RE.search(message or ""))


def _rank_dishes_for_context(dishes: list[dict], query_text: str, limit: int = 8) -> list[dict]:
    """Select the most relevant eligible dishes while keeping same-base variants together."""
    if len(dishes) <= limit:
        return list(dishes)
    tokens = {w for w in re.findall(r"[a-z]{3,}", (query_text or "").lower())}
    max_price = extract_requested_max_price(query_text)
    spicy_req = is_spicy_requested(query_text)
    scored = []
    for idx, dish in enumerate(dishes):
        name_lower = str(dish.get("name") or "").lower()
        base_lower = parse_dish_base_and_variant(name_lower)[0]
        score = sum(3 for tok in tokens if tok in base_lower)
        score += sum(1 for tok in tokens if tok in name_lower and tok not in base_lower)
        if max_price is not None or spicy_req:
            if _dish_matches_query_constraints(dish, max_price=max_price, spicy_requested=spicy_req):
                score += 10
            elif max_price is not None and dish.get("price") is not None and float(dish["price"]) > float(max_price):
                score -= 5
        if dish.get("rating"):
            score += float(dish["rating"]) * 0.1
        scored.append((score, -idx, dish))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    selected = [item[2] for item in scored[:limit]]

    # Keep duplicate-named / same-base variants of the top matched dish together
    # so the model never sees only one of several differently-priced records.
    if scored and scored[0][0] >= 3:
        top_base = parse_dish_base_and_variant(str(scored[0][2].get("name") or ""))[0].lower()
        selected_ids = {d.get("id") for d in selected}
        for _, _, dish in scored:
            if dish.get("id") in selected_ids:
                continue
            if parse_dish_base_and_variant(str(dish.get("name") or ""))[0].lower() == top_base:
                selected.append(dish)
                selected_ids.add(dish.get("id"))
    return selected


def _compact_tool_result_for_llm(
    tool_name: str,
    tool_result: dict[str, Any],
    query_text: str = "",
) -> dict[str, Any]:
    """Trim verbose search/menu payloads sent to the LLM while preserving safety-critical fields."""
    if not isinstance(tool_result, dict) or not tool_result.get("success"):
        return tool_result
    data = tool_result.get("data")
    if not isinstance(data, dict):
        return tool_result

    if tool_name == "search_restaurants":
        restaurants = data.get("restaurants") or []
        compact_rests = [
            {
                "id": r.get("id"),
                "name": r.get("name"),
                "cuisine": r.get("cuisine"),
                "rating": r.get("rating"),
                "price_band": r.get("price_band"),
                "eligible_dish_count": r.get("eligible_dish_count"),
            }
            for r in restaurants[:8]
        ]
        compact_data = {
            k: v for k, v in data.items()
            if k not in ("restaurants",)
        }
        compact_data["restaurants"] = compact_rests
        if len(restaurants) > len(compact_rests):
            compact_data["omitted_count"] = len(restaurants) - len(compact_rests)
        return {"success": True, "data": compact_data}

    if tool_name == "get_menu":
        dishes = data.get("menu") or []
        max_price = data.get("requested_max_price")
        if max_price is None:
            max_price = extract_requested_max_price(query_text)
        spicy_req = bool(data.get("requested_spicy")) or is_spicy_requested(query_text)
        ranked = _rank_dishes_for_context(dishes, query_text, limit=12)
        compact_dishes = []
        for d in ranked:
            entry = {
                "id": d.get("id"),
                "name": d.get("name"),
                "price": d.get("price"),
                "veg_type": d.get("veg_type"),
                "jain_friendly": d.get("jain_friendly"),
                "spice_level": d.get("spice_level"),
                "allergens": d.get("allergens", []),
                "rating": d.get("rating"),
                "prep_minutes": d.get("prep_minutes"),
            }
            if max_price is not None and d.get("price") is not None:
                entry["within_budget"] = float(d["price"]) <= float(max_price)
            if d.get("spice_level") is not None:
                entry["is_spicy"] = int(d["spice_level"]) >= SPICY_MIN_LEVEL
            compact_dishes.append(entry)
        compact_data = {
            "restaurant_id": data.get("restaurant_id"),
            "restaurant_name": data.get("restaurant_name"),
            "count": data.get("count", len(dishes)),
            "applied_allergens": data.get("applied_allergens", []),
            "menu": compact_dishes,
        }
        if max_price is not None:
            compact_data["requested_max_price"] = max_price
        if spicy_req:
            compact_data["requested_spicy"] = True
            compact_data["spicy_min_level"] = SPICY_MIN_LEVEL
        notes = []
        duplicates = data.get("duplicate_dish_names") or find_duplicate_dish_names(dishes)
        if duplicates:
            compact_data["duplicate_dish_names"] = duplicates
            notes.append(
                "Some menu entries share the exact same name with separate dish IDs "
                "and database prices. Never invent variants; always show exact dish IDs "
                "and prices, and ask the user to confirm before adding ambiguous items."
            )
        elif data.get("note"):
            notes.append(data["note"])
        if max_price is not None:
            notes.append(
                f"User budget ceiling is ₹{max_price}. NEVER recommend dishes with price > ₹{max_price} as eligible."
            )
        if spicy_req:
            notes.append(
                f"Only describe dishes with spice_level >= {SPICY_MIN_LEVEL} (is_spicy=true) as spicy. "
                "Never claim mild dishes (spice_level 0-2) are spicy."
            )
        if notes:
            compact_data["note"] = " ".join(notes)
        if len(dishes) > len(compact_dishes):
            compact_data["omitted_count"] = len(dishes) - len(compact_dishes)
        if data.get("cached"):
            compact_data["cached"] = True
        return {"success": True, "data": compact_data}

    return tool_result


_TOOL_SCHEMAS = {
    tool["function"]["name"]: tool["function"].get("parameters", {})
    for tool in TOOLS
    if isinstance(tool, dict) and isinstance(tool.get("function"), dict)
}


def _sanitize_tool_arguments(
    tool_name: str,
    arguments: dict,
    callable_fn,
) -> tuple[dict, list[str]]:
    """
    Filter tool arguments to keys allowed by BOTH the model-facing schema and
    the target callable's actual signature (never allowing access_token from LLM).
    Returns (sanitized_arguments, dropped_keys).
    """
    schema_props = set((_TOOL_SCHEMAS.get(tool_name) or {}).get("properties", {}).keys())
    try:
        sig = inspect.signature(callable_fn)
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in sig.parameters.values()
        )
        sig_params = {
            name
            for name, p in sig.parameters.items()
            if name != "access_token"
            and p.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        }
    except (TypeError, ValueError):
        has_var_kw = True
        sig_params = set()

    allowed = schema_props if has_var_kw else (schema_props & sig_params)
    sanitized: dict[str, Any] = {}
    dropped: list[str] = []
    for key, value in arguments.items():
        if key in allowed:
            sanitized[key] = value
        else:
            dropped.append(key)

    if dropped:
        safe_dropped = [redact_secrets(k) for k in sorted(dropped)]
        logger.warning(
            "Dropped unsupported argument(s) for tool '%s': %s",
            tool_name,
            safe_dropped,
        )
    return sanitized, dropped


def _validate_tool_call_against_schema(tool_name: str, arguments: dict) -> None:
    """Validate tool name and arguments against TOOLS schema before execution."""
    if tool_name not in _TOOL_SCHEMAS:
        raise ValueError(f"Unknown tool requested: {tool_name}")
    if not isinstance(arguments, dict):
        raise ValueError("Invalid tool arguments.")

    schema = _TOOL_SCHEMAS[tool_name]
    properties = schema.get("properties", {})
    required = schema.get("required", [])

    for req_key in required:
        if req_key not in arguments or arguments[req_key] is None:
            # Allow server-side recovery of omitted search defaults or confirmation_id.
            if tool_name == "search_restaurants":
                continue
            raise ValueError(f"Missing required argument '{req_key}' for {tool_name}.")

    type_map = {
        "string": (str,),
        "integer": (int,),
        "number": (int, float),
        "boolean": (bool,),
    }
    for key, val in arguments.items():
        if val is None or key not in properties:
            continue
        expected_type = properties[key].get("type")
        if expected_type == "integer" and isinstance(val, bool):
            raise ValueError(f"Invalid integer argument '{key}' for {tool_name}.")
        if expected_type in type_map and not isinstance(val, type_map[expected_type]):
            # Allow safe numeric string coercion for search_restaurants handled later.
            if tool_name == "search_restaurants" and key in ("min_rating", "max_price_band"):
                continue
            raise ValueError(f"Invalid type for argument '{key}' in {tool_name}.")


def _format_cached_context_for_prompt(
    user,
    active_city: str,
    session_allergens: list[str],
    query_text: str = "",
    effective_diet: Optional[str] = None,
) -> str:
    """Build compact prompt context describing cached search/menu state for this user."""
    sections = []
    user_diet = (effective_diet or user.diet or "").lower().strip()
    norm_allergens = sorted(session_allergens or [])

    cached_search = get_cached_search_context(user.id)
    if (
        cached_search
        and cached_search.get("city") == (active_city or "").lower().strip()
        and cached_search.get("diet") == user_diet
        and cached_search.get("allergens") == norm_allergens
    ):
        restaurants = (cached_search.get("data") or {}).get("restaurants") or []
        if restaurants:
            rest_lines = "\n".join(
                f"- {r.get('id')}: {r.get('name')} ({r.get('cuisine')}, ★{r.get('rating')}, {r.get('eligible_dish_count')} eligible)"
                for r in restaurants[:6]
            )
            sections.append(
                f"CACHED SEARCH ({cached_search.get('data', {}).get('searched_city', active_city)}, showing {min(6, len(restaurants))}/{len(restaurants)}):\n"
                f"{rest_lines}\n"
                "Do NOT repeat search_restaurants when the user picks one of these restaurants."
            )

    cached_menu = get_cached_menu_context(user.id)
    if (
        cached_menu
        and cached_menu.get("diet") == user_diet
        and cached_menu.get("allergens") == norm_allergens
    ):
        menu_items = (cached_menu.get("data") or {}).get("menu") or []
        if menu_items:
            relevant = _rank_dishes_for_context(menu_items, query_text, limit=8)
            dish_lines = "\n".join(
                f"- {d.get('id')}: {d.get('name')} | ₹{d.get('price')} | spice {d.get('spice_level')}/5 | {d.get('prep_minutes')}m | ★{d.get('rating')} | {d.get('veg_type')} | allergens={d.get('allergens', [])}"
                for d in relevant
            )
            extra_note = (
                f" (showing {len(relevant)} most relevant of {len(menu_items)} eligible dishes)"
                if len(menu_items) > len(relevant)
                else ""
            )
            duplicates = find_duplicate_dish_names(relevant)
            dup_warning = (
                "\nWARNING: Multiple records above share the same name with separate dish IDs/prices. "
                "Never rename or invent variants; list exact dish IDs and prices and ask the user to confirm which dish ID to add."
                if duplicates
                else ""
            )
            sections.append(
                f"SELECTED MENU ALREADY RETRIEVED — {cached_menu.get('restaurant_name')} ({cached_menu.get('restaurant_id')}){extra_note}:\n"
                f"{dish_lines}{dup_warning}\n"
                "Reuse this menu for dish, variant, and quantity follow-ups. Do NOT call get_menu again unless switching restaurants, explicitly asked, or restrictions change."
            )

    return "\n\n".join(sections)


# ==================================================
# TOOL EXECUTION
# ==================================================

def execute_tool(
    tool_name: str,
    arguments: dict,
    access_token: str,
    user,
    conversation_history: list[dict],
    current_user_message: str
) -> Any:

    if tool_name not in TOOL_FUNCTIONS:
        raise ValueError("Unknown tool requested.")

    if not isinstance(arguments, dict):
        raise ValueError("Invalid tool arguments.")

    # Remove empty or invalid argument names.
    arguments = {
        key: value
        for key, value in arguments.items()
        if isinstance(key, str) and key.strip()
    }

    # Never allow the model to override authentication.
    arguments.pop("access_token", None)

    explicit_city = extract_explicit_city(
        current_user_message,
        conversation_history,
    )
    session_allergens = extract_session_allergens(
        user.allergens,
        conversation_history,
        current_user_message,
    )
    effective_diet = extract_effective_diet(
        user.diet,
        conversation_history,
        current_user_message,
    )
    effective_city = explicit_city or user.city
    req_max_price = extract_requested_max_price(current_user_message)
    req_spicy = is_spicy_requested(current_user_message)

    # Normalize restaurant search arguments & enforce explicit city override.
    if tool_name == "search_restaurants":

        if explicit_city:
            arguments["city"] = explicit_city
        else:
            arguments["city"] = (arguments.get("city") or "").strip()

        arguments["cuisine"] = (arguments.get("cuisine") or "").strip()
        arguments["min_rating"] = _coerce_min_rating(arguments.get("min_rating"))
        arguments["max_price_band"] = _coerce_max_price_band(arguments.get("max_price_band"))

        cached_search = get_cached_search_context(user.id)
        searched_city = arguments.get("city") or effective_city
        if (
            cached_search
            and not is_explicit_search_request(current_user_message)
            and req_max_price is None
            and not req_spicy
            and cached_search.get("city") == searched_city.lower().strip()
            and cached_search.get("cuisine") == arguments["cuisine"].lower().strip()
            and cached_search.get("min_rating") == arguments["min_rating"]
            and cached_search.get("max_price_band") == arguments["max_price_band"]
            and cached_search.get("diet") == effective_diet
            and cached_search.get("allergens") == sorted(session_allergens)
        ):
            reused = dict(cached_search["data"])
            reused["cached"] = True
            return reused

    if tool_name == "get_menu":
        req_rest_id = (arguments.get("restaurant_id") or "").strip()
        cached_menu = get_cached_menu_context(user.id)
        if (
            cached_menu
            and req_rest_id
            and not is_explicit_menu_request(current_user_message)
            and cached_menu.get("restaurant_id") == req_rest_id
            and cached_menu.get("diet") == effective_diet
            and cached_menu.get("allergens") == sorted(session_allergens)
        ):
            reused_menu = dict(cached_menu["data"])
            reused_menu.pop("requested_max_price", None)
            reused_menu.pop("requested_spicy", None)
            reused_menu.pop("spicy_min_level", None)
            reused_menu.pop("matching_dish_count", None)
            reused_menu.pop("matching_dish_ids", None)
            reused_menu = _apply_session_allergens_to_menu(
                reused_menu,
                user=user,
                session_allergens=session_allergens,
                effective_diet=effective_diet,
            )
            reused_menu = _apply_query_constraints_to_menu(
                reused_menu,
                current_user_message=current_user_message,
                conversation_history=conversation_history,
            )
            reused_menu["cached"] = True
            return reused_menu

    # Normalize add-to-cart arguments: only dish_id and quantity are allowed.
    # Strip any LLM-supplied price/subtotal/total/variant fields so they can
    # never influence backend pricing or cart totals.
    if tool_name == "add_to_cart":
        dish_id = str(arguments.get("dish_id") or "").strip()
        quantity = arguments.get("quantity")
        if quantity is None:
            quantity = 1
        arguments = {
            "dish_id": dish_id,
            "quantity": quantity,
        }
        if dish_id:
            _assert_dish_safe_for_session(dish_id, user, session_allergens)
            _assert_dish_selection_valid(
                dish_id=dish_id,
                user=user,
                current_user_message=current_user_message,
                conversation_history=conversation_history,
                session_allergens=session_allergens,
            )

    if tool_name == "track_order":
        # Resolve generic tracking against the authenticated user's latest row
        # inside the MCP query. Ignore model guesses and confirmation UUIDs.
        if is_latest_order_tracking_request(current_user_message):
            arguments = {}
        else:
            raw_order_id = arguments.get("order_id")
            if raw_order_id is None:
                raw_order_id = extract_explicit_order_id(current_user_message)
            if isinstance(raw_order_id, bool):
                raise ValueError("Order ID must be a database order number.")
            try:
                arguments = {"order_id": int(raw_order_id)}
            except (TypeError, ValueError):
                raise ValueError("Order ID must be a database order number.") from None

    if tool_name == "preview_order":
        _assert_cart_safe_for_session(user, session_allergens)

    # Additional order confirmation protection.
    if tool_name == "place_order":

        _assert_cart_safe_for_session(user, session_allergens)

        latest_confirmation_id = get_confirmation_id(
            conversation_history
        )
        confirmation_id = arguments.get("confirmation_id")

        # Recover confirmation ID if the LLM omitted it.
        if not confirmation_id and latest_confirmation_id:
            confirmation_id = latest_confirmation_id
            arguments["confirmation_id"] = confirmation_id

        if arguments.get("confirm_order") is not True:
            raise ValueError(
                "Explicit user confirmation is required."
            )

        if (
            not confirmation_id
            or not latest_confirmation_id
            or confirmation_id != latest_confirmation_id
            or not was_preview_shown(confirmation_id, conversation_history)
        ):
            raise ValueError(
                "The order preview must be shown to the user before placement."
            )

        latest_assistant_message = get_latest_assistant_message(
            conversation_history
        )
        if not latest_assistant_message or confirmation_id not in latest_assistant_message:
            raise ValueError(
                "The order preview must be shown to the user before placement."
            )

        preview = get_valid_order_preview(
            confirmation_id,
            user.id
        )

        if preview is None:
            raise ValueError(
                "Invalid or expired order preview."
            )

        preview_total = preview["total"]

        if preview_total > HIGH_VALUE_ORDER_THRESHOLD:

            # Authoritative server-side DB state check; client conversation_history
            # can never authorize skipping the first confirmation stage.
            if preview.get("confirmation_stage") != PREVIEW_STAGE_AWAITING_SECOND:
                if not is_explicit_confirmation(current_user_message):
                    raise ValueError(
                        "The latest user message does not contain explicit confirmation."
                    )
                raise ValueError(
                    "This order exceeds ₹2000. Ask the user for an "
                    "additional confirmation before placing it."
                )

            if not is_high_value_second_confirmation(
                current_user_message,
                expected_total=preview_total,
            ):
                raise ValueError(
                    "The latest user message does not contain explicit confirmation."
                )

            if arguments.get("confirm_high_value") is not True:
                raise ValueError(
                    "Additional confirmation is required for orders above ₹2000."
                )

        else:
            if not is_explicit_confirmation(current_user_message):
                raise ValueError(
                    "The latest user message does not contain explicit confirmation."
                )
            arguments["confirm_high_value"] = False

    # Inject authenticated user's token server-side only after stripping any
    # unsupported keys against the tool schema and actual callable signature.
    target_fn = TOOL_FUNCTIONS[tool_name]
    arguments, _ = _sanitize_tool_arguments(tool_name, arguments, target_fn)
    arguments["access_token"] = access_token

    try:
        result = target_fn(**arguments)
    except TypeError as exc:
        logger.warning(
            "Tool '%s' invocation argument mismatch: %s (keys=%s)",
            tool_name,
            redact_secrets(exc),
            sorted(k for k in arguments if k != "access_token"),
        )
        raise ValueError(
            f"Could not execute '{tool_name}' because some arguments were invalid. "
            "Please try again."
        ) from None

    if tool_name == "search_restaurants":
        searched_city = arguments.get("city") or effective_city
        result = _apply_session_allergens_to_search(
            result,
            user=user,
            session_allergens=session_allergens,
            searched_city=searched_city,
            requested_cuisine=arguments.get("cuisine", ""),
            effective_diet=effective_diet,
            max_price=req_max_price,
            spicy_requested=req_spicy,
        )
        _save_user_search_context(
            user.id,
            city=searched_city,
            cuisine=arguments.get("cuisine", ""),
            min_rating=arguments["min_rating"],
            max_price_band=arguments["max_price_band"],
            diet=effective_diet,
            allergens=session_allergens,
            search_data=result,
        )
    elif tool_name == "get_menu":
        result = _apply_session_allergens_to_menu(
            result,
            user=user,
            session_allergens=session_allergens,
            effective_diet=effective_diet,
        )
        result = _apply_query_constraints_to_menu(
            result,
            current_user_message=current_user_message,
            conversation_history=conversation_history,
        )
        if isinstance(result, dict) and result.get("restaurant_id"):
            _save_user_menu_context(
                user.id,
                restaurant_id=result["restaurant_id"],
                restaurant_name=result.get("restaurant_name", ""),
                diet=effective_diet,
                allergens=session_allergens,
                menu_data=result,
            )

    return result


# ==================================================
# MAIN AGENT LOOP
# ==================================================

def run_agent(
    user,
    access_token: str,
    conversation_history: list[dict],
    user_message: str
) -> dict:

    # Clear stale cached search/menu context when starting a brand-new conversation.
    if not conversation_history:
        clear_user_context(user.id)

    explicit_city = extract_explicit_city(user_message, conversation_history)
    session_allergens = extract_session_allergens(
        user.allergens,
        conversation_history,
        user_message,
    )
    effective_diet = extract_effective_diet(
        user.diet,
        conversation_history,
        user_message,
    )
    active_city = explicit_city or user.city
    recent_query_text = " ".join(
        [m.get("content", "") for m in conversation_history[-4:] if m.get("role") == "user"]
        + [user_message]
    )
    cached_context_block = _format_cached_context_for_prompt(
        user,
        active_city=active_city,
        session_allergens=session_allergens,
        query_text=recent_query_text,
        effective_diet=effective_diet,
    )

    city_note = (
        f"Active city for this request: {explicit_city} (explicitly requested in chat — overrides saved city '{user.city}')."
        if explicit_city
        else f"Saved city: {user.city} (ask if the user wants a specific city only when helpful)."
    )

    diet_note = (
        f"Authoritative active diet: {effective_diet} (profile diet: {user.diet}; narrowed by user request)."
        if effective_diet != (user.diet or "").lower().strip()
        else f"Authoritative active diet: {effective_diet} (from authenticated profile)."
    )

    profile_context = f"""
AUTHENTICATED USER PROFILE & ACTIVE CONVERSATION CONTEXT:

Saved city: {user.city}
{city_note}
Diet: {user.diet}
{diet_note}
Saved allergens (normalized): {normalize_allergens(user.allergens)}
Active allergens for this conversation (normalized dataset categories): {session_allergens}
Saved budget: ₹{user.budget}

Rules for this context:
- Always search in '{active_city}' unless the user explicitly names another city. Never silently switch back to '{user.city}'.
- ALWAYS enforce diet '{effective_diet}' at the DISH level. Restaurant cuisine (e.g., Seafood) does NOT mean dishes are non-vegetarian or vegetarian — inspect each dish's `veg_type` returned by `get_menu`.
- NEVER recommend non-vegetarian dishes or reinterpret a vegetarian request as 'not for vegetarians' unless the user explicitly changes their preference.
- Avoid every allergen in {session_allergens}. Backend guardrails enforce them.
- Dataset allergen categories: dairy, egg, gluten, peanut, shellfish, soy, tree_nut.
- Never invent restaurant names, dish names, prices, ratings, availability, or order details.
- Only report information returned by backend tools.
"""
    if cached_context_block:
        profile_context += "\n\n" + cached_context_block

    system_prompt = GENIE_SYSTEM_PROMPT + "\n\n" + profile_context

    # Keep valid conversation roles, bounded by LLM_MAX_HISTORY_MESSAGES while
    # preserving any confirmation references and high-value warnings.
    max_hist = get_max_history_messages()
    raw_history = [
        {"role": m["role"], "content": m.get("content", "")}
        for m in conversation_history
        if m.get("role") in ("user", "assistant")
    ]
    raw_history.append({"role": "user", "content": user_message})
    messages = compact_messages_for_prompt(
        [{"role": "system", "content": system_prompt}] + raw_history,
        max_history_messages=max_hist,
    )

    tool_events = []

    initial_provider = get_primary_provider()
    pinned_provider: Optional[str] = None
    pinned_reason: Optional[str] = None
    usage_totals: dict[str, Any] = {
        "provider": initial_provider,
        "model": get_model(),
        "fallback_used": False,
        "fallback_reason": None,
        "groq_failures": 0,
        "ollama_failures": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "llm_calls": 0,
        "by_provider": {},
    }

    def _record_usage(call_usage: dict[str, Any]) -> None:
        nonlocal pinned_provider, pinned_reason
        prov = call_usage.get("provider", initial_provider)
        model_name = call_usage.get("model", usage_totals["model"])
        used_fallback = bool(call_usage.get("fallback_used", False))
        fb_reason = call_usage.get("fallback_reason")

        if used_fallback and not usage_totals["fallback_used"]:
            usage_totals["groq_failures"] += 1
            pinned_provider = prov
            pinned_reason = fb_reason
        if fb_reason and not usage_totals["fallback_reason"]:
            usage_totals["fallback_reason"] = fb_reason

        usage_totals["provider"] = prov
        usage_totals["model"] = model_name
        usage_totals["fallback_used"] = usage_totals["fallback_used"] or used_fallback
        usage_totals["llm_calls"] += 1

        bucket = usage_totals["by_provider"].setdefault(prov, {
            "model": model_name,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "llm_calls": 0,
            **({"api_cost_inr": 0.0} if prov == "ollama" else {}),
        })
        bucket["model"] = model_name
        bucket["prompt_tokens"] += call_usage["prompt_tokens"]
        bucket["completion_tokens"] += call_usage["completion_tokens"]
        bucket["total_tokens"] += call_usage["total_tokens"]
        bucket["llm_calls"] += 1

        # Keep top-level token fields aligned with the active provider so
        # Groq and Ollama token counts are never mixed together.
        usage_totals["prompt_tokens"] = bucket["prompt_tokens"]
        usage_totals["completion_tokens"] = bucket["completion_tokens"]
        usage_totals["total_tokens"] = bucket["total_tokens"]
        if prov == "ollama":
            usage_totals["api_cost_inr"] = 0.0
        else:
            usage_totals.pop("api_cost_inr", None)

    def _build_return(response_text: str, iterations_count: int) -> dict[str, Any]:
        return {
            "response": response_text,
            "tool_events": tool_events,
            "iterations": iterations_count,
            "usage": usage_totals,
            "provider": usage_totals["provider"],
            "model": usage_totals["model"],
            "fallback_used": usage_totals["fallback_used"],
            "fallback_reason": usage_totals["fallback_reason"],
        }

    MAX_ITERATIONS = 8

    # Deterministic server-side high-value confirmation routing.
    # Runs before calling the LLM so small/fallback models cannot loop on
    # preview_order or skip the required second confirmation.
    if conversation_history and not is_negative_or_change_message(user_message):
        confirmation_state = get_confirmation_state(conversation_history, user.id)
        if confirmation_state is not None:
            if (
                confirmation_state.get("status") == "invalid"
                and (
                    is_explicit_confirmation(user_message)
                    or is_high_value_second_confirmation(user_message)
                )
            ):
                usage_totals["provider"] = "deterministic"
                usage_totals["model"] = None
                return _build_return(
                    (
                        "I couldn't confirm that order because the order preview is "
                        "invalid, expired, or has already been used. "
                        "Please preview your order again before confirming."
                    ),
                    0,
                )

            if (
                confirmation_state.get("status") == "valid"
                and confirmation_state.get("is_high_value") is True
            ):
                conf_id = confirmation_state["confirmation_id"]
                stage = confirmation_state["stage"]

                if stage == "awaiting_first_confirmation" and is_explicit_confirmation(user_message):
                    usage_totals["provider"] = "deterministic"
                    usage_totals["model"] = None
                    transitioned = transition_preview_to_second_confirmation(
                        confirmation_id=conf_id,
                        user_id=user.id,
                    )
                    if transitioned is None:
                        return _build_return(
                            (
                                "I couldn't confirm that order because the order preview is "
                                "invalid, expired, has already been used, or changed state. "
                                "Please preview your order again before confirming."
                            ),
                            0,
                        )
                    return _build_return(
                        _build_high_value_second_confirmation_message(
                            confirmation_id=conf_id,
                            total=transitioned["total"],
                        ),
                        0,
                    )

                if (
                    stage == "awaiting_first_confirmation"
                    and is_high_value_second_confirmation(
                        user_message,
                        expected_total=confirmation_state["total"],
                    )
                ):
                    # Reject forged Turn 2 history attempting to jump straight to
                    # final confirmation while DB is still in AWAITING_FIRST_CONFIRMATION.
                    usage_totals["provider"] = "deterministic"
                    usage_totals["model"] = None
                    return _build_return(
                        (
                            f"Your total is {_format_inr(confirmation_state['total'])}, "
                            "which exceeds ₹2,000. First confirmation has not been recorded "
                            "on the server yet. Please reply 'Yes, place the order' to start "
                            f"the two-step confirmation. Confirmation reference: {conf_id}"
                        ),
                        0,
                    )

                if (
                    stage == "awaiting_second_confirmation"
                    and is_high_value_second_confirmation(
                        user_message,
                        expected_total=confirmation_state["total"],
                    )
                ):
                    usage_totals["provider"] = "deterministic"
                    usage_totals["model"] = None
                    place_args = {
                        "confirmation_id": conf_id,
                        "confirm_order": True,
                        "confirm_high_value": True,
                    }
                    try:
                        result = execute_tool(
                            tool_name="place_order",
                            arguments=dict(place_args),
                            access_token=access_token,
                            user=user,
                            conversation_history=conversation_history,
                            current_user_message=user_message,
                        )
                        tool_result = {
                            "success": True,
                            "data": result,
                        }
                    except ValueError as exc:
                        tool_result = {
                            "success": False,
                            "error": str(exc),
                        }
                    except Exception as exc:
                        traceback.print_exc()
                        tool_result = {
                            "success": False,
                            "error": f"{type(exc).__name__}: {str(exc)}",
                        }

                    tool_events.append({
                        "tool": "place_order",
                        "arguments": place_args,
                        "result": tool_result,
                    })

                    if not tool_result["success"]:
                        return _build_return(
                            (
                                "I couldn't complete this operation. "
                                f"Reason: {tool_result.get('error', 'Unknown error')} "
                                "Please review the issue before trying again."
                            ),
                            0,
                        )

                    order_data = tool_result.get("data", {})
                    return _build_return(
                        (
                            "Your order has been placed successfully!\n\n"
                            f"Order #{order_data.get('order_id', 'N/A')}\n"
                            f"Status: {order_data.get('status', 'PLACED')}\n"
                            f"Total: ₹{order_data.get('total', 'N/A')}"
                        ),
                        0,
                    )

    # Tracking replies must come from the persisted MCP result, even when a
    # provider ignores tool_choice or responds with a generic acknowledgement.
    if re.search(r"\btrack(?:ing)?\b", user_message or "", re.IGNORECASE):
        tracking_args = {}
        explicit_order_id = extract_explicit_order_id(user_message)
        if explicit_order_id is not None:
            tracking_args["order_id"] = explicit_order_id
        try:
            tracking_data = execute_tool(
                tool_name="track_order",
                arguments=tracking_args,
                access_token=access_token,
                user=user,
                conversation_history=conversation_history,
                current_user_message=user_message,
            )
            tracking_result = {"success": True, "data": tracking_data}
            response_text = format_order_tracking_response(tracking_data)
        except Exception as exc:
            tracking_result = {"success": False, "error": str(exc)}
            response_text = (
                "I couldn't track that order. "
                f"Reason: {tracking_result['error']}"
            )
        tool_events.append({
            "tool": "track_order",
            "arguments": tracking_args,
            "result": tracking_result,
        })
        usage_totals["provider"] = "deterministic"
        usage_totals["model"] = None
        return _build_return(response_text, 0)

    required_tool = requires_live_tool(user_message)

    for iteration in range(MAX_ITERATIONS):

        chat_kwargs: dict[str, Any] = {
            "messages": messages,
            "tools": TOOLS,
            "tool_choice": (
                "required" if required_tool and iteration == 0
                else "auto"
            ),
            "temperature": 0.45,
        }
        if pinned_provider:
            chat_kwargs["force_provider"] = pinned_provider
            chat_kwargs["fallback_reason_override"] = pinned_reason

        response = chat_completion(**chat_kwargs)

        call_usage = extract_usage(response)
        _record_usage(call_usage)

        assistant_message = response.choices[0].message
        tool_calls = assistant_message.tool_calls

        # No more tool calls: return final response (verifying authoritative cart & menu grounding).
        if not tool_calls:
            final_text = _ensure_authoritative_cart_response(
                assistant_message.content or "",
                tool_events,
            )
            final_text = _ensure_authoritative_menu_response(
                final_text,
                tool_events,
                current_user_message=user_message,
                conversation_history=conversation_history,
                session_allergens=session_allergens,
                effective_diet=effective_diet,
            )
            return _build_return(final_text, iteration + 1)

        # Append assistant tool-call message.
        messages.append(
            assistant_message.model_dump(exclude_none=True)
        )

        for tool_call in tool_calls:

            tool_name = tool_call.function.name
            arguments = {}
            logged_arguments = {}

            try:

                arguments = json.loads(
                    tool_call.function.arguments or "{}"
                )

                if not isinstance(arguments, dict):
                    raise ValueError("Invalid tool arguments.")

                # Remove empty argument names.
                arguments = {
                    key: value
                    for key, value in arguments.items()
                    if isinstance(key, str) and key.strip()
                }

                logged_arguments = {
                    key: value
                    for key, value in arguments.items()
                    if key != "access_token"
                }

                # Resolve generic requests against the latest authenticated
                # database order inside MCP; never forward a UUID reference.
                if tool_name == "track_order" and is_latest_order_tracking_request(user_message):
                    arguments = {}
                    logged_arguments = {}
                elif tool_name == "track_order" and arguments.get("order_id") is None:
                    specified_id = extract_explicit_order_id(user_message)
                    if specified_id is not None:
                        arguments["order_id"] = specified_id
                        logged_arguments = dict(arguments)
                elif tool_name == "track_order" and isinstance(arguments.get("order_id"), str):
                    try:
                        arguments["order_id"] = int(arguments["order_id"])
                        logged_arguments = dict(arguments)
                    except ValueError:
                        raise ValueError("Order ID must be a numeric database order ID.") from None

                _validate_tool_call_against_schema(tool_name, arguments)

                result = execute_tool(
                    tool_name=tool_name,
                    arguments=arguments,
                    access_token=access_token,
                    user=user,
                    conversation_history=conversation_history,
                    current_user_message=user_message
                )

                tool_result = {
                    "success": True,
                    "data": result
                }

            except ValueError as exc:

                tool_result = {
                    "success": False,
                    "error": str(exc),
                    "recoverable": tool_name in ("search_restaurants", "get_menu", "add_to_cart"),
                }

            except Exception as exc:

                traceback.print_exc()

                tool_result = {
                    "success": False,
                    "error": f"{type(exc).__name__}: {str(exc)}"
                }

            tool_events.append({
                "tool": tool_name,
                "arguments": logged_arguments,
                "result": tool_result
            })

            # A request to show dishes requires menu evidence. Fetch each
            # restaurant returned by the authoritative search before allowing
            # the model to describe availability. Existing menu calls are
            # deduplicated by restaurant ID in the final formatter.
            if (
                tool_name == "search_restaurants"
                and tool_result.get("success") is True
                and is_dish_listing_request(user_message)
            ):
                search_data = tool_result.get("data") or {}
                restaurants = (search_data.get("restaurants") or [])[:AUTO_MENU_FETCH_LIMIT]
                for restaurant in restaurants:
                    restaurant_id = str(restaurant.get("id") or "").strip()
                    if not restaurant_id:
                        continue
                    try:
                        menu_result = execute_tool(
                            tool_name="get_menu",
                            arguments={"restaurant_id": restaurant_id},
                            access_token=access_token,
                            user=user,
                            conversation_history=conversation_history,
                            current_user_message=user_message,
                        )
                        menu_tool_result = {"success": True, "data": menu_result}
                    except Exception as exc:
                        menu_tool_result = {"success": False, "error": str(exc)}
                    tool_events.append({
                        "tool": "get_menu",
                        "arguments": {"restaurant_id": restaurant_id},
                        "result": menu_tool_result,
                    })

            compact_for_llm = _compact_tool_result_for_llm(
                tool_name,
                tool_result,
                query_text=recent_query_text,
            )
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(
                    compact_for_llm,
                    default=str
                )
            })

            # Stop immediately on order placement errors or unexpected exceptions.
            # For recoverable ValueError blocks on browsing/cart tools, let Genie
            # explain the issue warmly and suggest safe alternatives.
            if not tool_result["success"] and (
                tool_name == "place_order"
                or not tool_result.get("recoverable", False)
            ):
                return _build_return(
                    (
                        "I couldn't complete this operation. "
                        f"Reason: {tool_result.get('error', 'Unknown error')} "
                        "Please review the issue before trying again."
                    ),
                    iteration + 1,
                )

            # Return preview directly.
            # Never place the order during preview.
            if tool_name == "preview_order":

                preview = tool_result.get("data", {})

                confirmation_id = preview.get("confirmation_id")
                items = preview.get("items", [])

                item_lines = "\n".join(
                    f"- {item.get('dish_name')} (`{item.get('dish_id')}`) x "
                    f"{item.get('quantity')} @ ₹{item.get('unit_price')} = "
                    f"₹{item.get('subtotal')}"
                    for item in items
                )

                restaurant_name = (
                    preview.get("restaurant_name")
                    or preview.get("restaurant")
                    or "Selected restaurant"
                )

                response_text = (
                    "Here is your order preview:\n\n"
                    f"Restaurant: {restaurant_name}\n"
                    f"{item_lines}\n\n"
                    f"Total: ₹{preview.get('total')}\n\n"
                    f"Confirmation reference: {confirmation_id}\n\n"
                    "Please reply 'Yes, place the order' "
                    "to confirm, or tell me what you want to change."
                )

                return _build_return(response_text, iteration + 1)

            # Stop immediately after successful order placement.
            if tool_name == "place_order":

                order_data = tool_result.get("data", {})

                return _build_return(
                    (
                        "Your order has been placed successfully!\n\n"
                        f"Order #{order_data.get('order_id', 'N/A')}\n"
                        f"Status: {order_data.get('status', 'PLACED')}\n"
                        f"Total: ₹{order_data.get('total', 'N/A')}"
                    ),
                    iteration + 1,
                )

            if tool_name == "track_order" and tool_result.get("success") is True:
                return _build_return(
                    format_order_tracking_response(tool_result.get("data") or {}),
                    iteration + 1,
                )

    return _build_return(
        (
            "I couldn't complete that request in this attempt. "
            "Please try again."
        ),
        MAX_ITERATIONS,
    )

