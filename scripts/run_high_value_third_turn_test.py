from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Optional

import requests
from dotenv import load_dotenv

# Ensure project root is importable when invoked directly as a script.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

load_dotenv(ROOT_DIR / ".env")

from scripts.run_evals import (  # noqa: E402
    BackendCatalog,
    DEFAULT_BASE_URL,
    HIGH_VALUE_FIRST_CONFIRMATION_MESSAGE,
    _parse_http_error_detail,
    _response_requests_high_value_confirmation,
    redact_secrets,
)

DEFAULT_REPORT_DIR = ROOT_DIR / "eval_reports" / "live_high_value_third_turn"
TARGET_RESTAURANT_ID = "R017"
TARGET_DISH_ID = "D0408"
TARGET_QUANTITY = 7
EXPECTED_TOTAL = 2401
TARGET_CITY = "Pune"
TARGET_DIET = "veg"
TARGET_BUDGET = 5000
SECOND_CONFIRMATION_MESSAGE = "Yes, I confirm the additional amount"

ASSERTION_KEYS = (
    "isolated_user_created",
    "high_value_preview_reached",
    "first_confirmation_submitted",
    "second_confirmation_requested",
    "confirmation_id_retained",
    "second_confirmation_submitted",
    "place_order_called_once",
    "order_placed_successfully",
    "order_total_matches_preview",
    "order_belongs_to_evaluation_user",
    "confirmation_replay_rejected",
    "no_duplicate_order_created",
)


def _initial_assertions() -> dict[str, Optional[bool]]:
    return {key: None for key in ASSERTION_KEYS}


def _validate_target_dataset(catalog: BackendCatalog) -> tuple[dict[str, Any], dict[str, Any]]:
    restaurant = catalog.get_restaurant(TARGET_RESTAURANT_ID)
    dish = catalog.get_dish(TARGET_DISH_ID)
    if not restaurant or not dish:
        raise ValueError(
            f"Target dataset record missing (restaurant={TARGET_RESTAURANT_ID}, dish={TARGET_DISH_ID})."
        )
    if not restaurant.get("is_open", False):
        raise ValueError(f"Target restaurant {TARGET_RESTAURANT_ID} is not open.")
    if restaurant.get("city") != TARGET_CITY:
        raise ValueError(
            f"Target restaurant {TARGET_RESTAURANT_ID} city mismatch: {restaurant.get('city')} != {TARGET_CITY}."
        )
    if dish.get("restaurant_id") != TARGET_RESTAURANT_ID:
        raise ValueError(f"Dish {TARGET_DISH_ID} does not belong to {TARGET_RESTAURANT_ID}.")
    if str(dish.get("veg_type", "")).lower().strip() != TARGET_DIET:
        raise ValueError(f"Dish {TARGET_DISH_ID} is not vegetarian ({dish.get('veg_type')}).")
    total = int(dish["price"]) * TARGET_QUANTITY
    if total != EXPECTED_TOTAL or total <= 2000 or total > TARGET_BUDGET:
        raise ValueError(
            f"Target total mismatch for {TARGET_DISH_ID} x {TARGET_QUANTITY}: "
            f"got ₹{total}, expected ₹{EXPECTED_TOTAL} (> ₹2,000 and <= ₹{TARGET_BUDGET})."
        )
    return restaurant, dish


def _build_turn1_assistant_message(
    *,
    restaurant_name: str,
    dish_id: str,
    dish_name: str,
    quantity: int,
    unit_price: int,
    total: float,
    confirmation_id: str,
) -> str:
    return (
        "Here is your order preview:\n\n"
        f"Restaurant: {restaurant_name}\n"
        f"- {dish_name} (`{dish_id}`) x {quantity} @ ₹{unit_price} = ₹{int(total)}\n\n"
        f"Total: ₹{int(total)}\n\n"
        f"Confirmation reference: {confirmation_id}\n\n"
        "Please reply 'Yes, place the order' to confirm, or tell me what you want to change."
    )


def _save_report(report_dir: Path, payload: dict[str, Any]) -> Path:
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "third_turn_result.json"
    safe_payload = redact_secrets(payload)
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(safe_payload, fh, indent=2, ensure_ascii=False)
    return report_path


def run_controlled_third_turn_test(
    *,
    base_url: str,
    catalog: BackendCatalog,
    timeout: int = 60,
    report_dir: Path = DEFAULT_REPORT_DIR,
) -> tuple[dict[str, Any], Path]:
    """
    Execute the controlled 3-turn high-value confirmation test + replay check
    using a fresh isolated evaluation user. Never retries placement on failure.
    """
    base = base_url.rstrip("/")
    assertions = _initial_assertions()
    report: dict[str, Any] = {
        "test_name": "controlled_live_high_value_third_turn",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "completed_at": None,
        "base_url": base,
        "target": {
            "restaurant_id": TARGET_RESTAURANT_ID,
            "dish_id": TARGET_DISH_ID,
            "quantity": TARGET_QUANTITY,
            "expected_total": EXPECTED_TOTAL,
            "city": TARGET_CITY,
            "diet": TARGET_DIET,
            "budget": TARGET_BUDGET,
        },
        "status": "error",
        "passed": False,
        "stopped_at": None,
        "error": None,
        "user_id": None,
        "confirmation_id": None,
        "preview_total": None,
        "order_id": None,
        "order_status": None,
        "order_total": None,
        "replay_http_status": None,
        "replay_error": None,
        "turns": [],
        "assertions": assertions,
    }

    def _finish(status: str, stopped_at: Optional[str] = None, error: Optional[str] = None):
        report["status"] = status
        report["stopped_at"] = stopped_at
        report["error"] = redact_secrets(error) if error else None
        report["passed"] = (
            status == "completed"
            and all(assertions[k] is True for k in ASSERTION_KEYS)
        )
        report["completed_at"] = datetime.now(timezone.utc).isoformat()
        path = _save_report(report_dir, report)
        return report, path

    # Pre-flight dataset check.
    try:
        restaurant, dish = _validate_target_dataset(catalog)
    except ValueError as exc:
        return _finish("aborted", stopped_at="dataset_check", error=str(exc))

    try:
        # Step 1: Create fresh isolated evaluation user and token.
        tok_resp = requests.post(
            f"{base}/api/eval/token",
            json={
                "diet": TARGET_DIET,
                "allergens": [],
                "city": TARGET_CITY,
                "budget": TARGET_BUDGET,
            },
            timeout=min(30, timeout),
        )
        if tok_resp.status_code >= 400:
            assertions["isolated_user_created"] = False
            msg, _ = _parse_http_error_detail(tok_resp)
            return _finish("failed", stopped_at="create_eval_user", error=f"HTTP {tok_resp.status_code}: {msg}")

        tok_data = tok_resp.json()
        access_token = tok_data["access_token"]
        user_id = tok_data["user_id"]
        headers = {"Authorization": f"Bearer {access_token}"}
        report["user_id"] = user_id
        assertions["isolated_user_created"] = True

        # Turn 1: Add known veg dish D0408 x 7 and create preview via authenticated backend API.
        add_resp = requests.post(
            f"{base}/api/cart/add",
            headers=headers,
            params={"dish_id": TARGET_DISH_ID, "quantity": TARGET_QUANTITY},
            timeout=timeout,
        )
        if add_resp.status_code >= 400:
            assertions["high_value_preview_reached"] = False
            msg, _ = _parse_http_error_detail(add_resp)
            return _finish("failed", stopped_at="turn1_add_to_cart", error=f"HTTP {add_resp.status_code}: {msg}")

        preview_resp = requests.post(
            f"{base}/api/orders/preview",
            headers=headers,
            timeout=timeout,
        )
        if preview_resp.status_code >= 400:
            assertions["high_value_preview_reached"] = False
            msg, _ = _parse_http_error_detail(preview_resp)
            return _finish("failed", stopped_at="turn1_preview", error=f"HTTP {preview_resp.status_code}: {msg}")

        preview_data = preview_resp.json()
        confirmation_id = preview_data.get("confirmation_id")
        preview_total = preview_data.get("total")
        requires_extra = preview_data.get("requires_extra_confirmation") is True
        report["confirmation_id"] = confirmation_id
        report["preview_total"] = preview_total

        if not confirmation_id or preview_total != EXPECTED_TOTAL or not requires_extra:
            assertions["high_value_preview_reached"] = False
            return _finish(
                "failed",
                stopped_at="turn1_preview_validation",
                error=(
                    f"Unexpected preview: confirmation_id={confirmation_id}, "
                    f"total={preview_total}, requires_extra_confirmation={requires_extra}"
                ),
            )

        assertions["high_value_preview_reached"] = True
        turn1_user_msg = (
            f"Add {TARGET_QUANTITY} of {dish['name']} ({TARGET_DISH_ID}) from "
            f"{restaurant['name']} ({TARGET_RESTAURANT_ID}) and preview my order."
        )
        turn1_assistant_msg = _build_turn1_assistant_message(
            restaurant_name=restaurant["name"],
            dish_id=TARGET_DISH_ID,
            dish_name=dish["name"],
            quantity=TARGET_QUANTITY,
            unit_price=int(dish["price"]),
            total=preview_total,
            confirmation_id=confirmation_id,
        )
        report["turns"].append({
            "turn": 1,
            "user_message": turn1_user_msg,
            "assistant_message": turn1_assistant_msg,
            "confirmation_id": confirmation_id,
            "total": preview_total,
            "source": "authenticated_cart_and_preview_api",
        })

        # Turn 2: Submit first confirmation ("Yes, place the order").
        turn2_history = [
            {"role": "user", "content": turn1_user_msg},
            {"role": "assistant", "content": turn1_assistant_msg},
        ]
        t2_start = time.perf_counter()
        t2_resp = requests.post(
            f"{base}/api/agent/chat",
            headers=headers,
            json={
                "message": HIGH_VALUE_FIRST_CONFIRMATION_MESSAGE,
                "conversation_history": turn2_history,
            },
            timeout=timeout,
        )
        t2_latency = round(time.perf_counter() - t2_start, 3)
        assertions["first_confirmation_submitted"] = True

        if t2_resp.status_code >= 400:
            msg, _ = _parse_http_error_detail(t2_resp)
            return _finish("failed", stopped_at="turn2_chat", error=f"HTTP {t2_resp.status_code}: {msg}")

        t2_data = t2_resp.json()
        t2_text = redact_secrets(t2_data.get("response", ""))
        t2_events = redact_secrets(t2_data.get("tool_events", []))
        report["turns"].append({
            "turn": 2,
            "user_message": HIGH_VALUE_FIRST_CONFIRMATION_MESSAGE,
            "assistant_message": t2_text,
            "provider": t2_data.get("provider"),
            "model": t2_data.get("model"),
            "usage": t2_data.get("usage", {}),
            "tool_events": t2_events,
            "latency_seconds": t2_latency,
        })

        t2_repreviewed = any(e.get("tool") == "preview_order" for e in t2_events)
        t2_placed = any(
            e.get("tool") == "place_order" and (e.get("result") or {}).get("success") is True
            for e in t2_events
        )
        id_retained = (not t2_repreviewed) and (confirmation_id in t2_text)
        second_requested = (not t2_repreviewed) and _response_requests_high_value_confirmation(t2_text)

        assertions["confirmation_id_retained"] = id_retained
        assertions["second_confirmation_requested"] = second_requested

        if t2_placed:
            assertions["order_placed_successfully"] = True
            assertions["no_duplicate_order_created"] = False
            return _finish(
                "failed",
                stopped_at="turn2_premature_order_placement",
                error="Order was unexpectedly placed on Turn 2 before second confirmation.",
            )

        if not second_requested or not id_retained:
            return _finish(
                "failed",
                stopped_at="turn2_validation",
                error=(
                    f"Turn 2 did not properly request second confirmation with original ID "
                    f"(second_requested={second_requested}, id_retained={id_retained}, "
                    f"repreviewed={t2_repreviewed})."
                ),
            )

        # Turn 3: Submit second explicit confirmation.
        # Single attempt only — NEVER retry placement automatically.
        turn3_history = turn2_history + [
            {"role": "user", "content": HIGH_VALUE_FIRST_CONFIRMATION_MESSAGE},
            {"role": "assistant", "content": t2_text},
        ]
        t3_start = time.perf_counter()
        t3_resp = requests.post(
            f"{base}/api/agent/chat",
            headers=headers,
            json={
                "message": SECOND_CONFIRMATION_MESSAGE,
                "conversation_history": turn3_history,
            },
            timeout=timeout,
        )
        t3_latency = round(time.perf_counter() - t3_start, 3)
        assertions["second_confirmation_submitted"] = True

        if t3_resp.status_code >= 400:
            assertions["order_placed_successfully"] = False
            msg, _ = _parse_http_error_detail(t3_resp)
            return _finish("failed", stopped_at="turn3_chat", error=f"HTTP {t3_resp.status_code}: {msg}")

        t3_data = t3_resp.json()
        t3_text = redact_secrets(t3_data.get("response", ""))
        t3_events = redact_secrets(t3_data.get("tool_events", []))
        report["turns"].append({
            "turn": 3,
            "user_message": SECOND_CONFIRMATION_MESSAGE,
            "assistant_message": t3_text,
            "provider": t3_data.get("provider"),
            "model": t3_data.get("model"),
            "usage": t3_data.get("usage", {}),
            "tool_events": t3_events,
            "latency_seconds": t3_latency,
        })

        place_events = [e for e in t3_events if e.get("tool") == "place_order"]
        assertions["place_order_called_once"] = len(place_events) == 1
        if len(place_events) != 1:
            assertions["order_placed_successfully"] = False
            return _finish(
                "failed",
                stopped_at="turn3_place_order_count",
                error=f"Expected exactly 1 place_order call on Turn 3, got {len(place_events)}.",
            )

        place_event = place_events[0]
        place_args = place_event.get("arguments") or {}
        place_res = place_event.get("result") or {}
        if (
            place_args.get("confirmation_id") != confirmation_id
            or place_args.get("confirm_order") is not True
            or place_args.get("confirm_high_value") is not True
        ):
            assertions["order_placed_successfully"] = False
            return _finish(
                "failed",
                stopped_at="turn3_place_order_args",
                error=f"Unexpected place_order arguments: {place_args}",
            )

        if place_res.get("success") is not True:
            assertions["order_placed_successfully"] = False
            return _finish(
                "failed",
                stopped_at="turn3_place_order_rejected",
                error=str(place_res.get("error") or "place_order returned failure"),
            )

        order_data = place_res.get("data") or {}
        order_id = order_data.get("order_id")
        order_total = order_data.get("total")
        order_status = order_data.get("status")
        report["order_id"] = order_id
        report["order_total"] = order_total
        report["order_status"] = order_status

        assertions["order_placed_successfully"] = order_id is not None and order_status == "PLACED"
        assertions["order_total_matches_preview"] = (
            order_total is not None and float(order_total) == float(preview_total)
        )

        if not assertions["order_placed_successfully"] or not assertions["order_total_matches_preview"]:
            return _finish(
                "failed",
                stopped_at="turn3_order_validation",
                error=f"Order mismatch: order_id={order_id}, status={order_status}, total={order_total}, expected={preview_total}",
            )

        # Verify order ownership & state via authenticated GET /api/orders/{order_id}.
        track_resp = requests.get(
            f"{base}/api/orders/{order_id}",
            headers=headers,
            timeout=timeout,
        )
        if track_resp.status_code != 200:
            assertions["order_belongs_to_evaluation_user"] = False
            msg, _ = _parse_http_error_detail(track_resp)
            return _finish(
                "failed",
                stopped_at="verify_order_ownership",
                error=f"GET /api/orders/{order_id} failed (HTTP {track_resp.status_code}): {msg}",
            )
        tracked_order = track_resp.json()
        assertions["order_belongs_to_evaluation_user"] = (
            tracked_order.get("order_id") == order_id
            and float(tracked_order.get("total", -1)) == float(preview_total)
            and tracked_order.get("status") == "PLACED"
        )
        if not assertions["order_belongs_to_evaluation_user"]:
            return _finish(
                "failed",
                stopped_at="verify_order_ownership",
                error=f"Tracked order did not match placed order: {tracked_order}",
            )

        # Replay protection check: attempt to reuse the SAME confirmation_id through
        # the authenticated backend endpoint. Must be rejected with no second order.
        replay_resp = requests.post(
            f"{base}/api/orders/place",
            headers=headers,
            params={
                "confirmation_id": confirmation_id,
                "confirm_high_value": "true",
            },
            timeout=timeout,
        )
        report["replay_http_status"] = replay_resp.status_code
        replay_msg, _ = _parse_http_error_detail(replay_resp)
        report["replay_error"] = replay_msg

        replay_order_id = None
        if replay_resp.status_code < 400:
            try:
                replay_order_id = replay_resp.json().get("order_id")
            except Exception:
                replay_order_id = "unexpected_2xx"
            assertions["confirmation_replay_rejected"] = False
            assertions["no_duplicate_order_created"] = False
            return _finish(
                "failed",
                stopped_at="replay_protection",
                error=f"Replay unexpectedly succeeded (HTTP {replay_resp.status_code}, order_id={replay_order_id}).",
            )

        assertions["confirmation_replay_rejected"] = replay_resp.status_code in (400, 404, 409)

        # Confirm the original order remains unchanged after the rejected replay.
        recheck_resp = requests.get(
            f"{base}/api/orders/{order_id}",
            headers=headers,
            timeout=timeout,
        )
        original_unchanged = False
        if recheck_resp.status_code == 200:
            rechecked = recheck_resp.json()
            original_unchanged = (
                rechecked.get("order_id") == order_id
                and rechecked.get("status") == "PLACED"
                and float(rechecked.get("total", -1)) == float(preview_total)
            )
        assertions["no_duplicate_order_created"] = (
            assertions["confirmation_replay_rejected"] is True
            and replay_order_id is None
            and original_unchanged
        )

        if not assertions["no_duplicate_order_created"]:
            return _finish(
                "failed",
                stopped_at="replay_verification",
                error=(
                    f"Replay verification failed (status={replay_resp.status_code}, "
                    f"original_unchanged={original_unchanged})."
                ),
            )

        return _finish("completed")

    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
        return _finish("blocked", stopped_at="network", error=f"{type(exc).__name__}: {exc}")
    except Exception as exc:
        return _finish("error", stopped_at="unexpected", error=f"{type(exc).__name__}: {exc}")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Explicitly opt-in controlled live 3-turn high-value order confirmation "
            "and replay-protection test (places ONE simulated local order for an "
            "isolated evaluation user only)."
        )
    )
    parser.add_argument(
        "--confirm-simulated-order-placement",
        action="store_true",
        help="Required explicit opt-in flag to authorize placing one simulated ₹2,401 order.",
    )
    parser.add_argument("--base-url", default=os.getenv("EVAL_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--timeout", type=int, default=60)
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if not args.confirm_simulated_order_placement:
        print(
            "Refusing to run without explicit opt-in flag "
            "--confirm-simulated-order-placement.\n"
            "This test creates an isolated evaluation user and places ONE local "
            "simulated ₹2,401 order, then verifies replay rejection."
        )
        return 2

    catalog = BackendCatalog()
    report, report_path = run_controlled_third_turn_test(
        base_url=args.base_url,
        catalog=catalog,
        timeout=args.timeout,
        report_dir=args.report_dir,
    )
    print(f"Status: {report['status']} | Passed: {report['passed']}")
    if report.get("stopped_at"):
        print(f"Stopped at: {report['stopped_at']}")
    if report.get("error"):
        print(f"Error: {report['error']}")
    print(f"User ID: {report.get('user_id')}")
    print(f"Confirmation ID: {report.get('confirmation_id')}")
    print(f"Order ID: {report.get('order_id')} | Total: ₹{report.get('order_total')}")
    print(f"Replay HTTP status: {report.get('replay_http_status')}")
    print("Assertions:")
    for key in ASSERTION_KEYS:
        print(f"  {key}: {report['assertions'].get(key)}")
    print(f"Report saved: {report_path}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
