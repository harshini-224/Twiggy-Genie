import inspect
import json
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from app import mcp_server
from app.services import genie_agent


def _make_tool_call_resp(name: str, args: dict, *, provider: str = "groq", model: str = "openai/gpt-oss-120b"):
    tc = SimpleNamespace(
        id="call_1",
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )

    class _Msg:
        def __init__(self):
            self.content = None
            self.tool_calls = [tc]

        def model_dump(self, exclude_none=True):
            return {
                "role": "assistant",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }],
            }

    return SimpleNamespace(
        model=model,
        provider=provider,
        fallback_used=(provider == "ollama"),
        fallback_reason="RPM" if provider == "ollama" else None,
        usage=SimpleNamespace(prompt_tokens=50, completion_tokens=20, total_tokens=70),
        choices=[SimpleNamespace(message=_Msg())],
    )


def _make_text_resp(text: str, *, provider: str = "groq", model: str = "openai/gpt-oss-120b"):
    return SimpleNamespace(
        model=model,
        provider=provider,
        fallback_used=(provider == "ollama"),
        fallback_reason="RPM" if provider == "ollama" else None,
        usage=SimpleNamespace(prompt_tokens=50, completion_tokens=20, total_tokens=70),
        choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=None))],
    )


class TestToolSchemaAndArgumentSafety(unittest.TestCase):
    def setUp(self):
        self.user = SimpleNamespace(
            id="u-schema-test",
            city="Hyderabad",
            diet="veg",
            allergens=["peanut"],
            budget=500,
        )
        genie_agent.clear_user_context(self.user.id)

    def tearDown(self):
        genie_agent.clear_user_context(self.user.id)

    # 1. search_restaurants called with `diet` (and `allergens`) in model arguments.
    def test_search_restaurants_drops_diet_and_allergens_from_model_args(self):
        captured = {}

        def strict_search(access_token: str, city: str = "", cuisine: str = "", min_rating: float = 0, max_price_band: int = 5):
            captured["access_token"] = access_token
            captured["city"] = city
            captured["cuisine"] = cuisine
            captured["min_rating"] = min_rating
            captured["max_price_band"] = max_price_band
            return {"count": 1, "restaurants": [{"id": "R064", "name": "Spice House 64"}]}

        mock_db = MagicMock()
        mock_db.query.return_value.filter.return_value.all.return_value = [
            SimpleNamespace(
                id="D001",
                name="Mirchi Dosa",
                veg_type="veg",
                jain_friendly=False,
                allergens=[],
                price=220,
                spice_level=4,
            )
        ]

        with (
            patch.dict(genie_agent.TOOL_FUNCTIONS, {"search_restaurants": strict_search}),
            patch.object(genie_agent, "SessionLocal", return_value=mock_db),
            self.assertLogs("app.services.genie_agent", level="WARNING") as log_ctx,
        ):
            out = genie_agent.execute_tool(
                tool_name="search_restaurants",
                arguments={
                    "city": "Hyderabad",
                    "cuisine": "South Indian",
                    "min_rating": 3.5,
                    "max_price_band": 3,
                    "diet": "veg",
                    "allergens": ["peanut"],
                    "spicy": True,
                },
                access_token="tok-secret-value",
                user=self.user,
                conversation_history=[],
                current_user_message="Find spicy veg food in Hyderabad",
            )

        self.assertEqual(out["count"], 1)
        self.assertEqual(captured["city"], "Hyderabad")
        self.assertEqual(captured["access_token"], "tok-secret-value")
        self.assertNotIn("diet", captured)
        self.assertNotIn("allergens", captured)
        self.assertNotIn("spicy", captured)
        log_output = "\n".join(log_ctx.output)
        self.assertIn("diet", log_output)
        self.assertNotIn("tok-secret-value", log_output)

    # 2. Unsupported arguments cannot crash tool execution or leak raw TypeError.
    def test_unsupported_arguments_cannot_crash_tool_execution(self):
        def strict_view_cart(access_token: str):
            return {"items": [], "total": 0}

        with (
            patch.dict(genie_agent.TOOL_FUNCTIONS, {"view_cart": strict_view_cart}),
            self.assertLogs("app.services.genie_agent", level="WARNING"),
        ):
            out = genie_agent.execute_tool(
                tool_name="view_cart",
                arguments={"unexpected": "abc", "diet": "veg", "access_token": "spoofed"},
                access_token="real-tok",
                user=self.user,
                conversation_history=[],
                current_user_message="show my cart",
            )
        self.assertEqual(out["total"], 0)

        # Even if a callable raises TypeError directly, execute_tool wraps it cleanly.
        def failing_tool(access_token: str, restaurant_id: str):
            raise TypeError("internal signature leak Bearer abc.def.ghi")

        with (
            patch.dict(genie_agent.TOOL_FUNCTIONS, {"get_menu": failing_tool}),
            self.assertLogs("app.services.genie_agent", level="WARNING") as log_ctx,
        ):
            with self.assertRaisesRegex(ValueError, "arguments were invalid") as exc_ctx:
                genie_agent.execute_tool(
                    tool_name="get_menu",
                    arguments={"restaurant_id": "R064"},
                    access_token="real-tok",
                    user=self.user,
                    conversation_history=[],
                    current_user_message="show menu",
                )
        self.assertNotIn("TypeError", str(exc_ctx.exception))
        self.assertNotIn("internal signature", str(exc_ctx.exception))
        self.assertNotIn("abc.def.ghi", "\n".join(log_ctx.output))

    # 3. Dietary & allergen preferences remain enforced from authenticated user profile.
    def test_dietary_and_allergen_preferences_enforced_from_user_profile(self):
        # Model tries to pass diet="nonveg" on search_restaurants; must be dropped and
        # real MCP search_restaurants must still filter strictly by user.diet="veg" & peanut-free.
        with (
            patch.object(mcp_server, "get_authenticated_user", return_value=self.user),
            self.assertLogs("app.services.genie_agent", level="WARNING"),
        ):
            result = genie_agent.execute_tool(
                tool_name="search_restaurants",
                arguments={
                    "city": "Hyderabad",
                    "cuisine": "",
                    "min_rating": 0,
                    "max_price_band": 5,
                    "diet": "nonveg",
                    "allergens": [],
                },
                access_token="tok",
                user=self.user,
                conversation_history=[],
                current_user_message="find food in Hyderabad",
            )
        self.assertEqual(result["searched_city"], "Hyderabad")
        self.assertIn("peanut", result["applied_allergens"])
        # Confirm every returned restaurant actually has >= 1 veg, peanut-free dish.
        self.assertGreater(result["count"], 0)
        for rest in result["restaurants"]:
            self.assertGreater(rest["eligible_dish_count"], 0)

    # 4. All 8 tool schemas match their actual MCP callable signatures.
    def test_all_eight_tool_schemas_match_callable_signatures(self):
        self.assertEqual(len(genie_agent.TOOLS), 8)
        self.assertEqual(len(genie_agent.TOOL_FUNCTIONS), 8)
        for tool in genie_agent.TOOLS:
            fn_def = tool["function"]
            name = fn_def["name"]
            params = fn_def["parameters"]
            with self.subTest(tool=name):
                self.assertIn(name, genie_agent.TOOL_FUNCTIONS)
                self.assertIs(params.get("additionalProperties"), False)
                schema_props = set(params.get("properties", {}).keys())
                self.assertNotIn("access_token", schema_props)
                sig = inspect.signature(genie_agent.TOOL_FUNCTIONS[name])
                fn_params = {k for k in sig.parameters if k != "access_token"}
                self.assertEqual(schema_props, fn_params)
                self.assertIn("access_token", sig.parameters)

    # 5. Groq and Ollama receive identical schemas and handle stray `diet` consistently.
    def test_groq_and_ollama_tool_argument_handling_consistent(self):
        captured_tools = []
        captured_calls = []

        def strict_search(access_token: str, city: str = "", cuisine: str = "", min_rating: float = 0, max_price_band: int = 5):
            captured_calls.append({"city": city, "cuisine": cuisine, "min_rating": min_rating, "max_price_band": max_price_band})
            return {"count": 1, "restaurants": [{"id": "R064", "name": "Spice House 64"}]}

        mock_db = MagicMock()
        mock_db.query.return_value.filter.return_value.all.return_value = [
            SimpleNamespace(
                id="D001",
                name="Mirchi Dosa",
                veg_type="veg",
                jain_friendly=False,
                allergens=[],
                price=220,
                spice_level=4,
            )
        ]

        for provider, model in (("groq", "openai/gpt-oss-120b"), ("ollama", "qwen2.5:3b")):
            genie_agent.clear_user_context(self.user.id)
            r1 = _make_tool_call_resp(
                "search_restaurants",
                {"city": "Hyderabad", "cuisine": "South Indian", "min_rating": 0, "max_price_band": 5, "diet": "veg"},
                provider=provider,
                model=model,
            )
            r2 = _make_text_resp("Found Spice House 64 in Hyderabad.", provider=provider, model=model)

            def fake_chat(**kwargs):
                captured_tools.append(kwargs["tools"])
                return r1 if len(captured_tools) % 2 == 1 else r2

            with (
                patch.object(genie_agent, "chat_completion", side_effect=fake_chat),
                patch.dict(genie_agent.TOOL_FUNCTIONS, {"search_restaurants": strict_search}),
                patch.object(genie_agent, "SessionLocal", return_value=mock_db),
                self.assertLogs("app.services.genie_agent", level="WARNING"),
            ):
                out = genie_agent.run_agent(
                    self.user,
                    "tok",
                    [],
                    "Find vegetarian restaurants in Hyderabad",
                )

            self.assertEqual(out["tool_events"][0]["tool"], "search_restaurants")
            self.assertTrue(out["tool_events"][0]["result"]["success"])
            self.assertNotIn("TypeError", out["response"])

        self.assertEqual(captured_tools[0], captured_tools[2])
        self.assertEqual(captured_calls[0], captured_calls[1])


if __name__ == "__main__":
    unittest.main()
