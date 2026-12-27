import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from uuid import uuid4

from scripts import run_evals, run_high_value_third_turn_test as third_turn


def _mock_resp(status_code: int, payload: dict):
    resp = MagicMock(status_code=status_code, headers={})
    resp.json.return_value = payload
    resp.text = json.dumps(payload)
    resp.reason = ""
    return resp


class TestControlledThirdTurnScript(unittest.TestCase):
    def setUp(self):
        self.catalog = run_evals.BackendCatalog()
        self.conf_id = str(uuid4())
        self.user_id = "eval-user-123"
        self.token = "tok-eval-secret"

    def test_requires_explicit_opt_in_flag(self):
        with patch.object(third_turn.requests, "post", side_effect=AssertionError("Must not send HTTP")):
            rc = third_turn.main([])
        self.assertEqual(rc, 2)

    def test_full_three_turn_success_and_replay_rejection(self):
        t2_msg = (
            "Your total is ₹2,401, which exceeds ₹2,000. "
            "Please confirm once more: do you want to place this order for ₹2,401? "
            f"Confirmation reference: {self.conf_id}"
        )
        post_responses = [
            _mock_resp(200, {"user_id": self.user_id, "access_token": self.token}),
            _mock_resp(200, {"dish_id": "D0408", "quantity": 7, "cart_total": 2401}),
            _mock_resp(200, {
                "confirmation_id": self.conf_id,
                "total": 2401,
                "requires_extra_confirmation": True,
            }),
            _mock_resp(200, {
                "response": t2_msg,
                "provider": "deterministic",
                "model": None,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "llm_calls": 0},
                "tool_events": [],
            }),
            _mock_resp(200, {
                "response": "Your order has been placed successfully!\n\nOrder ID: 101\nStatus: PLACED\nTotal: ₹2401",
                "provider": "deterministic",
                "model": None,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "llm_calls": 0},
                "tool_events": [{
                    "tool": "place_order",
                    "arguments": {
                        "confirmation_id": self.conf_id,
                        "confirm_order": True,
                        "confirm_high_value": True,
                    },
                    "result": {
                        "success": True,
                        "data": {"order_id": 101, "status": "PLACED", "total": 2401},
                    },
                }],
            }),
            _mock_resp(400, {"detail": "This confirmation has already been used"}),
        ]
        get_responses = [
            _mock_resp(200, {"order_id": 101, "status": "PLACED", "total": 2401}),
            _mock_resp(200, {"order_id": 101, "status": "PLACED", "total": 2401}),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            report_dir = Path(tmpdir)
            with (
                patch.object(third_turn.requests, "post", side_effect=post_responses) as mock_post,
                patch.object(third_turn.requests, "get", side_effect=get_responses) as mock_get,
            ):
                report, report_path = third_turn.run_controlled_third_turn_test(
                    base_url="http://127.0.0.1:8000",
                    catalog=self.catalog,
                    report_dir=report_dir,
                )

            self.assertEqual(mock_post.call_count, 6)
            self.assertEqual(mock_get.call_count, 2)
            # Token must never be persisted in the saved report.
            raw_report = report_path.read_text(encoding="utf-8")
            self.assertNotIn(self.token, raw_report)

        self.assertEqual(report["status"], "completed")
        self.assertTrue(report["passed"])
        self.assertEqual(report["order_id"], 101)
        self.assertEqual(report["order_total"], 2401)
        self.assertEqual(report["replay_http_status"], 400)
        for key in third_turn.ASSERTION_KEYS:
            self.assertIs(report["assertions"][key], True, f"{key} should be True")

    def test_backend_rejection_on_turn3_stops_immediately_without_retry(self):
        t2_msg = (
            "Your total is ₹2,401, which exceeds ₹2,000. "
            "Please confirm once more: do you want to place this order for ₹2,401? "
            f"Confirmation reference: {self.conf_id}"
        )
        post_responses = [
            _mock_resp(200, {"user_id": self.user_id, "access_token": self.token}),
            _mock_resp(200, {"dish_id": "D0408", "quantity": 7, "cart_total": 2401}),
            _mock_resp(200, {
                "confirmation_id": self.conf_id,
                "total": 2401,
                "requires_extra_confirmation": True,
            }),
            _mock_resp(200, {
                "response": t2_msg,
                "provider": "deterministic",
                "model": None,
                "usage": {},
                "tool_events": [],
            }),
            _mock_resp(200, {
                "response": "I couldn't complete this operation. Reason: Your cart has changed since the preview.",
                "provider": "deterministic",
                "model": None,
                "usage": {},
                "tool_events": [{
                    "tool": "place_order",
                    "arguments": {
                        "confirmation_id": self.conf_id,
                        "confirm_order": True,
                        "confirm_high_value": True,
                    },
                    "result": {
                        "success": False,
                        "error": "Your cart has changed since the preview. Please preview again.",
                    },
                }],
            }),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(third_turn.requests, "post", side_effect=post_responses) as mock_post,
                patch.object(third_turn.requests, "get") as mock_get,
            ):
                report, _ = third_turn.run_controlled_third_turn_test(
                    base_url="http://127.0.0.1:8000",
                    catalog=self.catalog,
                    report_dir=Path(tmpdir),
                )

            # Stopped immediately after Turn 3 failure — NO retry and NO replay call.
            self.assertEqual(mock_post.call_count, 5)
            mock_get.assert_not_called()

        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["stopped_at"], "turn3_place_order_rejected")
        self.assertFalse(report["passed"])
        self.assertIs(report["assertions"]["place_order_called_once"], True)
        self.assertIs(report["assertions"]["order_placed_successfully"], False)
        self.assertIsNone(report["assertions"]["confirmation_replay_rejected"])
        self.assertIsNone(report["assertions"]["no_duplicate_order_created"])

    def test_replay_unexpectedly_succeeding_fails_safely(self):
        t2_msg = (
            "Your total is ₹2,401, which exceeds ₹2,000. "
            "Please confirm once more: do you want to place this order for ₹2,401? "
            f"Confirmation reference: {self.conf_id}"
        )
        post_responses = [
            _mock_resp(200, {"user_id": self.user_id, "access_token": self.token}),
            _mock_resp(200, {"dish_id": "D0408", "quantity": 7, "cart_total": 2401}),
            _mock_resp(200, {
                "confirmation_id": self.conf_id,
                "total": 2401,
                "requires_extra_confirmation": True,
            }),
            _mock_resp(200, {
                "response": t2_msg,
                "provider": "deterministic",
                "model": None,
                "usage": {},
                "tool_events": [],
            }),
            _mock_resp(200, {
                "response": "Order placed successfully! Order ID: 101",
                "provider": "deterministic",
                "model": None,
                "usage": {},
                "tool_events": [{
                    "tool": "place_order",
                    "arguments": {
                        "confirmation_id": self.conf_id,
                        "confirm_order": True,
                        "confirm_high_value": True,
                    },
                    "result": {
                        "success": True,
                        "data": {"order_id": 101, "status": "PLACED", "total": 2401},
                    },
                }],
            }),
            _mock_resp(200, {"order_id": 102, "status": "PLACED", "total": 2401}),
        ]
        get_responses = [
            _mock_resp(200, {"order_id": 101, "status": "PLACED", "total": 2401}),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(third_turn.requests, "post", side_effect=post_responses),
                patch.object(third_turn.requests, "get", side_effect=get_responses),
            ):
                report, _ = third_turn.run_controlled_third_turn_test(
                    base_url="http://127.0.0.1:8000",
                    catalog=self.catalog,
                    report_dir=Path(tmpdir),
                )

        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["stopped_at"], "replay_protection")
        self.assertFalse(report["passed"])
        self.assertIs(report["assertions"]["order_placed_successfully"], True)
        self.assertIs(report["assertions"]["confirmation_replay_rejected"], False)
        self.assertIs(report["assertions"]["no_duplicate_order_created"], False)

    def test_turn2_premature_order_stops_without_turn3(self):
        post_responses = [
            _mock_resp(200, {"user_id": self.user_id, "access_token": self.token}),
            _mock_resp(200, {"dish_id": "D0408", "quantity": 7, "cart_total": 2401}),
            _mock_resp(200, {
                "confirmation_id": self.conf_id,
                "total": 2401,
                "requires_extra_confirmation": True,
            }),
            _mock_resp(200, {
                "response": "Your order has been placed!",
                "provider": "groq",
                "model": "openai/gpt-oss-120b",
                "usage": {},
                "tool_events": [{
                    "tool": "place_order",
                    "arguments": {
                        "confirmation_id": self.conf_id,
                        "confirm_order": True,
                        "confirm_high_value": False,
                    },
                    "result": {
                        "success": True,
                        "data": {"order_id": 99, "status": "PLACED", "total": 2401},
                    },
                }],
            }),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.object(third_turn.requests, "post", side_effect=post_responses) as mock_post:
                report, _ = third_turn.run_controlled_third_turn_test(
                    base_url="http://127.0.0.1:8000",
                    catalog=self.catalog,
                    report_dir=Path(tmpdir),
                )
            self.assertEqual(mock_post.call_count, 4)

        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["stopped_at"], "turn2_premature_order_placement")
        self.assertFalse(report["passed"])
        self.assertIsNone(report["assertions"]["second_confirmation_submitted"])


if __name__ == "__main__":
    unittest.main()
