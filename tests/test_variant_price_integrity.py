import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app import mcp_server
from app.database.connection import engine
from app.main import app
from app.models import AuthToken, CartItem, FoodOrder, OrderItem, OrderPreview, User
from app.routes.auth import get_current_user
from app.routes.cart import get_db as cart_get_db
from app.routes.orders import get_db as orders_get_db
from app.services import genie_agent
from app.services.security import create_bearer_token, hash_password


class _NonClosingSession:
    """Delegate to a savepoint-scoped SQLAlchemy session without closing it."""

    def __init__(self, session: Session):
        self._session = session

    def close(self):
        pass

    def __getattr__(self, name):
        return getattr(self._session, name)


def _llm_tool_response(tool_name: str, args: dict, call_id: str = "call_1"):
    tc = SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=tool_name, arguments=json.dumps(args)),
    )
    msg = MagicMock()
    msg.tool_calls = [tc]
    msg.content = None
    msg.model_dump.return_value = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": tool_name, "arguments": json.dumps(args)},
            }
        ],
    }
    return SimpleNamespace(
        model="mock-model",
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        choices=[SimpleNamespace(message=msg)],
    )


def _llm_text_response(text: str):
    msg = SimpleNamespace(tool_calls=None, content=text)
    return SimpleNamespace(
        model="mock-model",
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        choices=[SimpleNamespace(message=msg)],
    )


class TestVariantAndPriceIntegrity(unittest.TestCase):
    def setUp(self):
        self.conn = engine.connect()
        self.tx = self.conn.begin()
        self.db = Session(bind=self.conn, join_transaction_mode="create_savepoint")
        self.proxy_db = _NonClosingSession(self.db)

        self.user_id = str(uuid4())
        self.user = User(
            id=self.user_id,
            name="Variant Integrity Test User",
            email=f"variant-test-{self.user_id}@twiggy.local",
            password_hash=hash_password("TestPass123!"),
            city="Chennai",
            address=None,
            diet="veg",
            allergens=[],
            budget=1000,
        )
        self.db.add(self.user)
        self.db.flush()

        self.token, token_hash, expires_at = create_bearer_token()
        self.db.add(
            AuthToken(
                user_id=self.user_id,
                token_hash=token_hash,
                expires_at=expires_at,
                revoked=False,
            )
        )
        self.db.commit()

        genie_agent.clear_user_context(self.user_id)

        def _override_get_db():
            yield self.proxy_db

        app.dependency_overrides[cart_get_db] = _override_get_db
        app.dependency_overrides[orders_get_db] = _override_get_db
        app.dependency_overrides[get_current_user] = lambda: self.user
        self.client = TestClient(app)

        self.mcp_patch = patch.object(mcp_server, "SessionLocal", return_value=self.proxy_db)
        self.agent_db_patch = patch.object(genie_agent, "SessionLocal", return_value=self.proxy_db)
        self.mcp_patch.start()
        self.agent_db_patch.start()

    def tearDown(self):
        genie_agent.clear_user_context(self.user_id)
        self.agent_db_patch.stop()
        self.mcp_patch.stop()
        app.dependency_overrides.clear()
        self.db.close()
        self.tx.rollback()
        self.conn.close()

    def test_masala_junction_18_menu_exposes_exact_records_and_duplicate_warning(self):
        menu = mcp_server.get_menu(access_token=self.token, restaurant_id="R018")
        self.assertEqual(menu["restaurant_id"], "R018")
        self.assertEqual(menu["restaurant_name"], "Masala Junction 18")

        mysore_items = {
            d["id"]: (d["name"], d["price"])
            for d in menu["menu"]
            if "mysore" in d["name"].lower()
        }
        self.assertEqual(
            mysore_items,
            {
                "D0432": ("Mysore Masala Dosa", 409),
                "D0437": ("Mysore Masala Dosa (Combo)", 272),
                "D0438": ("Mysore Masala Dosa (Combo)", 341),
                "D0441": ("Mysore Masala Dosa (Combo)", 341),
            },
        )
        # No "Mysore Masala Dosa (Regular)" exists in the database.
        self.assertFalse(
            any("regular" in d["name"].lower() and "mysore" in d["name"].lower() for d in menu["menu"])
        )
        # Duplicate-named entries must be explicitly surfaced.
        self.assertIn("duplicate_dish_names", menu)
        self.assertIn("Mysore Masala Dosa (Combo)", menu["duplicate_dish_names"])
        dup_ids = {d["id"] for d in menu["duplicate_dish_names"]["Mysore Masala Dosa (Combo)"]}
        self.assertEqual(dup_ids, {"D0437", "D0438", "D0441"})
        self.assertIn("note", menu)

    def test_selecting_real_variant_adds_correct_dish_id_and_db_price(self):
        res = genie_agent.execute_tool(
            tool_name="add_to_cart",
            arguments={"dish_id": "D0438", "quantity": 1},
            access_token=self.token,
            user=self.user,
            conversation_history=[],
            current_user_message="Please add Mysore Masala Dosa (Combo) at ₹341",
        )
        self.assertEqual(res["dish_id"], "D0438")
        self.assertEqual(res["dish_name"], "Mysore Masala Dosa (Combo)")
        self.assertEqual(res["unit_price"], 341)
        self.assertEqual(res["subtotal"], 341)
        self.assertEqual(res["cart_total"], 341)

        # REST add-to-cart also returns authoritative DB unit_price and subtotal.
        rest_resp = self.client.post("/api/cart/add", params={"dish_id": "D0432", "quantity": 1})
        self.assertEqual(rest_resp.status_code, 200)
        body = rest_resp.json()
        self.assertEqual(body["dish_id"], "D0432")
        self.assertEqual(body["dish_name"], "Mysore Masala Dosa")
        self.assertEqual(body["unit_price"], 409)
        self.assertEqual(body["subtotal"], 409)
        self.assertEqual(body["cart_total"], 750)

    def test_selecting_nonexistent_variant_is_rejected_with_actual_menu_items(self):
        with self.assertRaises(ValueError) as ctx:
            genie_agent.execute_tool(
                tool_name="add_to_cart",
                arguments={"dish_id": "D0432", "quantity": 1},
                access_token=self.token,
                user=self.user,
                conversation_history=[],
                current_user_message="Add Mysore Masala Dosa (Regular)",
            )
        msg = str(ctx.exception)
        self.assertIn("does not exist", msg)
        self.assertIn("Regular", msg)
        # Actual available items and prices must be offered for clarification.
        self.assertIn("D0432", msg)
        self.assertIn("409", msg)
        self.assertIn("D0437", msg)
        self.assertIn("272", msg)
        self.assertIn("D0438", msg)
        self.assertIn("341", msg)
        self.assertEqual(
            self.db.query(CartItem).filter(CartItem.user_id == self.user_id).count(),
            0,
        )

    def test_reproduced_bug_combo_341_cannot_add_combo_272(self):
        history = [
            {"role": "user", "content": "Show me Mysore Masala Dosa at Masala Junction 18"},
            {
                "role": "assistant",
                "content": (
                    "Mysore Masala Dosa has two variants:\n"
                    "- Regular – ₹272\n"
                    "- Combo – ₹341"
                ),
            },
        ]
        # Reproduces the exact bug: user selects "Combo" after seeing ₹341,
        # LLM tries to add D0437 (₹272).
        with self.assertRaises(ValueError) as ctx:
            genie_agent.execute_tool(
                tool_name="add_to_cart",
                arguments={"dish_id": "D0437", "quantity": 1},
                access_token=self.token,
                user=self.user,
                conversation_history=history,
                current_user_message="Combo",
            )
        err = str(ctx.exception)
        self.assertIn("Price mismatch", err)
        self.assertIn("341", err)
        self.assertIn("272", err)
        self.assertIn("D0438", err)
        self.assertIn("D0441", err)
        self.assertEqual(
            self.db.query(CartItem).filter(CartItem.user_id == self.user_id).count(),
            0,
        )

    def test_ambiguous_duplicate_name_with_different_prices_requires_clarification(self):
        with self.assertRaises(ValueError) as ctx:
            genie_agent.execute_tool(
                tool_name="add_to_cart",
                arguments={"dish_id": "D0437", "quantity": 1},
                access_token=self.token,
                user=self.user,
                conversation_history=[],
                current_user_message="Add Mysore Masala Dosa (Combo)",
            )
        err = str(ctx.exception)
        self.assertIn("different prices", err)
        self.assertIn("D0437", err)
        self.assertIn("D0438", err)
        self.assertIn("D0441", err)
        self.assertIn("272", err)
        self.assertIn("341", err)
        self.assertEqual(
            self.db.query(CartItem).filter(CartItem.user_id == self.user_id).count(),
            0,
        )

    def test_two_variants_with_different_prices_cannot_be_interchanged(self):
        # User specifies exact dish_id D0438 (₹341), LLM tries D0437 (₹272) -> rejected.
        with self.assertRaisesRegex(ValueError, "Dish ID mismatch"):
            genie_agent.execute_tool(
                tool_name="add_to_cart",
                arguments={"dish_id": "D0437", "quantity": 1},
                access_token=self.token,
                user=self.user,
                conversation_history=[],
                current_user_message="Add D0438 please",
            )

        # User specifies ₹341, LLM tries D0437 (₹272) -> rejected.
        with self.assertRaisesRegex(ValueError, "Price mismatch"):
            genie_agent.execute_tool(
                tool_name="add_to_cart",
                arguments={"dish_id": "D0437", "quantity": 1},
                access_token=self.token,
                user=self.user,
                conversation_history=[],
                current_user_message="Add Mysore Masala Dosa (Combo) for ₹341",
            )

        # User specifies ₹272, LLM tries D0438 (₹341) -> rejected.
        with self.assertRaisesRegex(ValueError, "Price mismatch"):
            genie_agent.execute_tool(
                tool_name="add_to_cart",
                arguments={"dish_id": "D0438", "quantity": 1},
                access_token=self.token,
                user=self.user,
                conversation_history=[],
                current_user_message="Add Mysore Masala Dosa (Combo) for ₹272",
            )

        # Matching exact dish_id D0438 succeeds at ₹341.
        ok_341 = genie_agent.execute_tool(
            tool_name="add_to_cart",
            arguments={"dish_id": "D0438", "quantity": 1},
            access_token=self.token,
            user=self.user,
            conversation_history=[],
            current_user_message="Add D0438 please",
        )
        self.assertEqual(ok_341["dish_id"], "D0438")
        self.assertEqual(ok_341["unit_price"], 341)

        # Adding the separate ₹272 entry D0437 keeps both rows distinct with their own DB prices.
        ok_272 = genie_agent.execute_tool(
            tool_name="add_to_cart",
            arguments={"dish_id": "D0437", "quantity": 1},
            access_token=self.token,
            user=self.user,
            conversation_history=[],
            current_user_message="Also add Mysore Masala Dosa (Combo) for ₹272",
        )
        self.assertEqual(ok_272["dish_id"], "D0437")
        self.assertEqual(ok_272["unit_price"], 272)
        self.assertEqual(ok_272["cart_total"], 613)

        cart = mcp_server.view_cart(access_token=self.token)
        by_id = {item["dish_id"]: item["unit_price"] for item in cart["items"]}
        self.assertEqual(by_id, {"D0437": 272, "D0438": 341})
        self.assertEqual(cart["total"], 613)

    def test_llm_generated_prices_cannot_influence_cart_totals_or_reply(self):
        # LLM tries both to inject bogus price/variant tool args AND to lie in its text reply.
        with patch.object(
            genie_agent,
            "chat_completion",
            side_effect=[
                _llm_tool_response(
                    "add_to_cart",
                    {
                        "dish_id": "D0438",
                        "quantity": 2,
                        "price": 1,
                        "unit_price": 10,
                        "subtotal": 20,
                        "cart_total": 20,
                        "variant": "Regular",
                    },
                ),
                _llm_text_response(
                    "Added 2 × Mysore Masala Dosa (Regular) for ₹272! Cart total: ₹272."
                ),
            ],
        ):
            result = genie_agent.run_agent(
                user=self.user,
                access_token=self.token,
                conversation_history=[],
                user_message="Add 2 of D0438 to my cart",
            )

        self.assertEqual(result["tool_events"][0]["tool"], "add_to_cart")
        tool_out = result["tool_events"][0]["result"]
        self.assertTrue(tool_out["success"])
        self.assertEqual(tool_out["data"]["dish_id"], "D0438")
        self.assertEqual(tool_out["data"]["unit_price"], 341)
        self.assertEqual(tool_out["data"]["subtotal"], 682)
        self.assertEqual(tool_out["data"]["cart_total"], 682)

        # Assistant reply must be overridden with authoritative DB values (no ₹272, no Regular).
        self.assertIn("D0438", result["response"])
        self.assertIn("Mysore Masala Dosa (Combo)", result["response"])
        self.assertIn("₹341", result["response"])
        self.assertIn("₹682", result["response"])
        self.assertNotIn("₹272", result["response"])
        self.assertNotIn("Regular", result["response"])

        cart = mcp_server.view_cart(access_token=self.token)
        self.assertEqual(cart["total"], 682)

    def test_cart_preview_and_placed_order_totals_remain_identical(self):
        menu = genie_agent.execute_tool(
            tool_name="get_menu",
            arguments={"restaurant_id": "R018"},
            access_token=self.token,
            user=self.user,
            conversation_history=[],
            current_user_message="Show menu for Masala Junction 18",
        )
        self.assertEqual(menu["restaurant_id"], "R018")

        added = genie_agent.execute_tool(
            tool_name="add_to_cart",
            arguments={"dish_id": "D0438", "quantity": 1},
            access_token=self.token,
            user=self.user,
            conversation_history=[],
            current_user_message="Add D0438",
        )
        self.assertEqual(added["unit_price"], 341)
        self.assertEqual(added["cart_total"], 341)

        cart = genie_agent.execute_tool(
            tool_name="view_cart",
            arguments={},
            access_token=self.token,
            user=self.user,
            conversation_history=[],
            current_user_message="View cart",
        )
        self.assertEqual(cart["total"], 341)
        self.assertEqual(cart["items"][0]["dish_id"], "D0438")
        self.assertEqual(cart["items"][0]["unit_price"], 341)

        preview = genie_agent.execute_tool(
            tool_name="preview_order",
            arguments={},
            access_token=self.token,
            user=self.user,
            conversation_history=[],
            current_user_message="Preview order",
        )
        conf_id = preview["confirmation_id"]
        self.assertEqual(preview["total"], 341)
        self.assertEqual(preview["items"][0]["dish_id"], "D0438")
        self.assertEqual(preview["items"][0]["unit_price"], 341)
        self.assertEqual(preview["items"][0]["subtotal"], 341)

        preview_row = (
            self.db.query(OrderPreview)
            .filter(OrderPreview.confirmation_id == conf_id)
            .first()
        )
        self.assertEqual(preview_row.total, 341)
        self.assertEqual(preview_row.cart_snapshot["total"], 341)
        self.assertEqual(preview_row.cart_snapshot["items"][0]["dish_id"], "D0438")
        self.assertEqual(preview_row.cart_snapshot["items"][0]["unit_price"], 341)

        preview_history = [
            {
                "role": "assistant",
                "content": (
                    f"Here is your order preview:\n"
                    f"- Mysore Masala Dosa (Combo) (`D0438`) x 1 @ ₹341 = ₹341\n"
                    f"Total: ₹341\n"
                    f"Confirmation reference: {conf_id}"
                ),
            }
        ]
        placed = genie_agent.execute_tool(
            tool_name="place_order",
            arguments={
                "confirmation_id": conf_id,
                "confirm_order": True,
                "confirm_high_value": False,
            },
            access_token=self.token,
            user=self.user,
            conversation_history=preview_history,
            current_user_message="Yes, place the order",
        )
        self.assertEqual(placed["status"], "PLACED")
        self.assertEqual(placed["total"], 341)

        order = self.db.query(FoodOrder).filter(FoodOrder.id == placed["order_id"]).first()
        order_items = self.db.query(OrderItem).filter(OrderItem.order_id == order.id).all()
        self.assertEqual(order.total, 341)
        self.assertEqual(len(order_items), 1)
        self.assertEqual(order_items[0].dish_id, "D0438")
        self.assertEqual(order_items[0].dish_name, "Mysore Masala Dosa (Combo)")
        self.assertEqual(order_items[0].unit_price, 341)
        self.assertEqual(order_items[0].subtotal, 341)

        tracked = mcp_server.track_order(access_token=self.token, order_id=order.id)
        self.assertEqual(tracked["total"], 341)
        self.assertEqual(tracked["items"][0]["dish_id"], "D0438")
        self.assertEqual(tracked["items"][0]["unit_price"], 341)
        self.assertEqual(tracked["items"][0]["subtotal"], 341)

        # All totals across cart, preview, placed order, and tracked order are identical.
        self.assertEqual(
            len({added["cart_total"], cart["total"], preview["total"], placed["total"], order.total, tracked["total"]}),
            1,
        )

    def test_rank_dishes_keeps_all_mysore_masala_dosa_variants_together(self):
        menu = mcp_server.get_menu(access_token=self.token, restaurant_id="R018")
        ranked = genie_agent._rank_dishes_for_context(
            menu["menu"],
            query_text="Mysore Masala Dosa",
            limit=2,
        )
        ranked_ids = {d["id"] for d in ranked}
        self.assertTrue({"D0432", "D0437", "D0438", "D0441"}.issubset(ranked_ids))

    def test_budget_auth_and_confirmation_safeguards_preserved(self):
        # Invalid token rejected.
        with self.assertRaisesRegex(ValueError, "Invalid authentication token"):
            mcp_server.add_to_cart(access_token="bad-token", dish_id="D0438", quantity=1)

        # Budget enforcement preserved (3 × ₹341 = ₹1023 > ₹1000).
        with self.assertRaisesRegex(ValueError, "budget"):
            genie_agent.execute_tool(
                tool_name="add_to_cart",
                arguments={"dish_id": "D0438", "quantity": 3},
                access_token=self.token,
                user=self.user,
                conversation_history=[],
                current_user_message="Add 3 of D0438",
            )

        # Non-veg dish still blocked for veg user (D0426 Chettinad Chicken at R018).
        with self.assertRaisesRegex(ValueError, "dietary or allergen"):
            mcp_server.add_to_cart(access_token=self.token, dish_id="D0426", quantity=1)

        # Order confirmation safeguard preserved.
        with self.assertRaisesRegex(ValueError, "Explicit user confirmation"):
            genie_agent.execute_tool(
                tool_name="place_order",
                arguments={
                    "confirmation_id": "missing",
                    "confirm_order": False,
                    "confirm_high_value": False,
                },
                access_token=self.token,
                user=self.user,
                conversation_history=[],
                current_user_message="just place it",
            )


if __name__ == "__main__":
    unittest.main()
