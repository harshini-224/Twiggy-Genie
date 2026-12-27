import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

from sqlalchemy.orm import Session

from app import mcp_server
from app.database.connection import engine
from app.models import AuthToken, User
from app.services import genie_agent
from app.services.security import create_bearer_token, hash_password


class _NonClosingSession:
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
    msg.model_dump.return_value = {"role": "assistant", "tool_calls": [{"id": call_id}]}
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


class TestMenuContextCachingAndSevenTurnFlow(unittest.TestCase):
    def setUp(self):
        self.conn = engine.connect()
        self.tx = self.conn.begin()
        self.db = Session(bind=self.conn, join_transaction_mode="create_savepoint")
        self.proxy_db = _NonClosingSession(self.db)

        self.user_id = str(uuid4())
        self.user = User(
            id=self.user_id,
            name="Menu Dedup Test User",
            email=f"menu-dedup-{self.user_id}@twiggy.local",
            password_hash=hash_password("TestPass123!"),
            city="Hyderabad",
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

        self.mcp_patch = patch.object(mcp_server, "SessionLocal", return_value=self.proxy_db)
        self.agent_db_patch = patch.object(genie_agent, "SessionLocal", return_value=self.proxy_db)
        self.mcp_patch.start()
        self.agent_db_patch.start()

    def tearDown(self):
        genie_agent.clear_user_context(self.user_id)
        self.agent_db_patch.stop()
        self.mcp_patch.stop()
        self.db.close()
        self.tx.rollback()
        self.conn.close()

    def test_exact_seven_turn_conversation_fetches_menu_once_and_orders_safely(self):
        history: list[dict] = []
        captured_prompts: list[str] = []

        real_get_menu = mcp_server.get_menu
        real_search = mcp_server.search_restaurants
        get_menu_mock = MagicMock(side_effect=real_get_menu)
        search_mock = MagicMock(side_effect=real_search)

        def fake_chat_side_effect_factory(responses):
            it = iter(responses)

            def _chat(messages, **kwargs):
                captured_prompts.append(messages[0]["content"])
                return next(it)

            return _chat

        with patch.dict(
            genie_agent.TOOL_FUNCTIONS,
            {"get_menu": get_menu_mock, "search_restaurants": search_mock},
        ):
            # Turn 1: "I want something sweet."
            with patch.object(
                genie_agent,
                "chat_completion",
                side_effect=fake_chat_side_effect_factory([
                    _llm_text_response("Sweet cravings! Which city should I search in?"),
                ]),
            ):
                r1 = genie_agent.run_agent(self.user, self.token, history, "I want something sweet.")
            history.extend([
                {"role": "user", "content": "I want something sweet."},
                {"role": "assistant", "content": r1["response"]},
            ])

            # Turn 2: "Bengaluru."
            with patch.object(
                genie_agent,
                "chat_completion",
                side_effect=fake_chat_side_effect_factory([
                    _llm_text_response("Bengaluru, got it! Desserts sound right?"),
                ]),
            ):
                r2 = genie_agent.run_agent(self.user, self.token, history, "Bengaluru.")
            history.extend([
                {"role": "user", "content": "Bengaluru."},
                {"role": "assistant", "content": r2["response"]},
            ])

            # Turn 3: "Desserts." -> searches Bengaluru Desserts once
            with patch.object(
                genie_agent,
                "chat_completion",
                side_effect=fake_chat_side_effect_factory([
                    _llm_tool_response("search_restaurants", {"city": "Bengaluru", "cuisine": "Desserts", "min_rating": 0, "max_price_band": 5}),
                    _llm_text_response("Here are open dessert spots in Bengaluru, including Green Cafe 103!"),
                ]),
            ):
                r3 = genie_agent.run_agent(self.user, self.token, history, "Desserts.")
            history.extend([
                {"role": "user", "content": "Desserts."},
                {"role": "assistant", "content": r3["response"]},
            ])
            self.assertEqual(search_mock.call_count, 1)

            # Turn 4: Select Green Cafe 103 -> fetches menu ONCE
            with patch.object(
                genie_agent,
                "chat_completion",
                side_effect=fake_chat_side_effect_factory([
                    _llm_tool_response("get_menu", {"restaurant_id": "R103"}),
                    _llm_text_response("Here's Green Cafe 103's menu! What would you like?"),
                ]),
            ):
                r4 = genie_agent.run_agent(self.user, self.token, history, "Green Cafe 103.")
            history.extend([
                {"role": "user", "content": "Green Cafe 103."},
                {"role": "assistant", "content": r4["response"]},
            ])
            self.assertEqual(get_menu_mock.call_count, 1)
            self.assertFalse(r4["tool_events"][0]["result"]["data"].get("cached", False))

            # Turn 5: "Gulab Jamun." -> even if LLM asks for get_menu("R103") again, cache prevents DB call!
            with patch.object(
                genie_agent,
                "chat_completion",
                side_effect=fake_chat_side_effect_factory([
                    _llm_tool_response("get_menu", {"restaurant_id": "R103"}),
                    _llm_text_response("Would you like Gulab Jamun Regular or Combo?"),
                ]),
            ):
                r5 = genie_agent.run_agent(self.user, self.token, history, "Gulab Jamun.")
            history.extend([
                {"role": "user", "content": "Gulab Jamun."},
                {"role": "assistant", "content": r5["response"]},
            ])
            self.assertEqual(get_menu_mock.call_count, 1)
            self.assertTrue(r5["tool_events"][0]["result"]["data"].get("cached", False))
            # System prompt includes the cached R103 menu & dish IDs!
            self.assertIn("D2574: Gulab Jamun (Regular)", captured_prompts[-1])

            # Turn 6: "Regular." -> reuses cached context without calling get_menu DB again
            with patch.object(
                genie_agent,
                "chat_completion",
                side_effect=fake_chat_side_effect_factory([
                    _llm_text_response("Gulab Jamun (Regular) at ₹223 — how many would you like?"),
                ]),
            ):
                r6 = genie_agent.run_agent(self.user, self.token, history, "Regular.")
            history.extend([
                {"role": "user", "content": "Regular."},
                {"role": "assistant", "content": r6["response"]},
            ])
            self.assertEqual(get_menu_mock.call_count, 1)
            self.assertEqual(r6["tool_events"], [])

            # Turn 7: "2." -> adds D2574 x 2 directly via real backend add_to_cart
            with patch.object(
                genie_agent,
                "chat_completion",
                side_effect=fake_chat_side_effect_factory([
                    _llm_tool_response("add_to_cart", {"dish_id": "D2574", "quantity": 2}),
                    _llm_text_response("Added 2 × Gulab Jamun (Regular) to your cart (₹446 total)!"),
                ]),
            ):
                r7 = genie_agent.run_agent(self.user, self.token, history, "2.")
            history.extend([
                {"role": "user", "content": "2."},
                {"role": "assistant", "content": r7["response"]},
            ])
            self.assertEqual(get_menu_mock.call_count, 1)
            self.assertEqual(r7["tool_events"][0]["tool"], "add_to_cart")
            self.assertTrue(r7["tool_events"][0]["result"]["success"])
            self.assertEqual(r7["tool_events"][0]["result"]["data"]["quantity"], 2)
            self.assertEqual(r7["tool_events"][0]["result"]["data"]["cart_total"], 446)

            # Checkout preview -> explicit confirmation -> place -> track -> cancel
            preview = genie_agent.execute_tool("preview_order", {}, self.token, self.user, history, "preview")
            conf_id = preview["confirmation_id"]
            self.assertEqual(preview["restaurant_name"], "Green Cafe 103")
            self.assertEqual(preview["total"], 446)

            preview_history = history + [
                {"role": "assistant", "content": f"Confirmation reference: {conf_id}"}
            ]
            placed = genie_agent.execute_tool(
                "place_order",
                {"confirmation_id": conf_id, "confirm_order": True, "confirm_high_value": False},
                self.token,
                self.user,
                preview_history,
                "Yes, place the order",
            )
            order_id = placed["order_id"]
            self.assertEqual(placed["status"], "PLACED")

            tracked = genie_agent.execute_tool("track_order", {"order_id": order_id}, self.token, self.user, preview_history, "track")
            self.assertEqual(tracked["status"], "PLACED")

            cancelled = genie_agent.execute_tool("cancel_order", {"order_id": order_id}, self.token, self.user, preview_history, "cancel")
            self.assertEqual(cancelled["status"], "CANCELLED")

    def test_cache_refreshes_on_different_restaurant_explicit_request_and_allergen_change(self):
        real_get_menu = mcp_server.get_menu
        get_menu_mock = MagicMock(side_effect=real_get_menu)
        history = [{"role": "user", "content": "Bengaluru Desserts"}]

        with patch.dict(genie_agent.TOOL_FUNCTIONS, {"get_menu": get_menu_mock}):
            # Initial fetch for R103
            res1 = genie_agent.execute_tool("get_menu", {"restaurant_id": "R103"}, self.token, self.user, history, "Green Cafe 103")
            self.assertEqual(get_menu_mock.call_count, 1)
            self.assertFalse(res1.get("cached", False))

            # Explicit menu refresh bypasses cache
            res2 = genie_agent.execute_tool("get_menu", {"restaurant_id": "R103"}, self.token, self.user, history, "show the menu again")
            self.assertEqual(get_menu_mock.call_count, 2)
            self.assertFalse(res2.get("cached", False))

            # Selecting a different restaurant (R031) fetches fresh menu
            res3 = genie_agent.execute_tool("get_menu", {"restaurant_id": "R031"}, self.token, self.user, history, "Biryani Express 31")
            self.assertEqual(get_menu_mock.call_count, 3)
            self.assertEqual(res3["restaurant_id"], "R031")

            # New allergen mentioned in conversation invalidates cache and enforces dairy block
            allergy_history = history + [
                {"role": "assistant", "content": "Any allergies to avoid?"},
                {"role": "user", "content": "milk"},
            ]
            res4 = genie_agent.execute_tool("get_menu", {"restaurant_id": "R031"}, self.token, self.user, allergy_history, "check options")
            self.assertEqual(get_menu_mock.call_count, 4)
            self.assertEqual(res4["applied_allergens"], ["dairy"])

    def test_context_cache_isolated_between_users_and_cleared_on_new_chat(self):
        real_get_menu = mcp_server.get_menu
        with patch.dict(genie_agent.TOOL_FUNCTIONS, {"get_menu": real_get_menu}):
            genie_agent.execute_tool("get_menu", {"restaurant_id": "R103"}, self.token, self.user, [{"role": "user", "content": "hi"}], "Green Cafe 103")
            self.assertIsNotNone(genie_agent.get_cached_menu_context(self.user_id))
            # Another user never sees this user's cached menu
            self.assertIsNone(genie_agent.get_cached_menu_context(str(uuid4())))

            # Starting a new chat (empty conversation_history) clears the cache
            with patch.object(genie_agent, "chat_completion", return_value=_llm_text_response("Hey! What are you craving?")):
                genie_agent.run_agent(self.user, self.token, [], "hi")
            self.assertIsNone(genie_agent.get_cached_menu_context(self.user_id))


if __name__ == "__main__":
    unittest.main()
