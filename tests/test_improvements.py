import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

from app import mcp_server
from app.services import genie_agent, guardrails


class TestAllergenNormalizationAndExtraction(unittest.TestCase):
    def test_common_allergen_synonyms_match_dataset_taxonomy(self):
        self.assertEqual(guardrails.normalize_allergen("badam"), {"tree_nut"})
        self.assertEqual(guardrails.normalize_allergen("almonds"), {"tree_nut"})
        self.assertEqual(guardrails.normalize_allergen("cashew"), {"tree_nut"})
        self.assertEqual(guardrails.normalize_allergen("nuts"), {"peanut", "tree_nut"})
        self.assertEqual(guardrails.normalize_allergen("peanuts"), {"peanut"})
        self.assertEqual(guardrails.normalize_allergen("milk"), {"dairy"})
        self.assertEqual(guardrails.normalize_allergen("paneer"), {"dairy"})
        self.assertEqual(guardrails.normalize_allergen("soybeans"), {"soy"})
        self.assertEqual(guardrails.normalize_allergen("tofu"), {"soy"})
        self.assertEqual(guardrails.normalize_allergen("prawns"), {"shellfish"})
        self.assertEqual(guardrails.normalize_allergen("wheat"), {"gluten"})
        self.assertEqual(guardrails.normalize_allergen("eggs"), {"egg"})

    def test_categories_are_not_interchangeable(self):
        self.assertNotIn("peanut", guardrails.normalize_allergen("badam"))
        self.assertNotIn("tree_nut", guardrails.normalize_allergen("peanuts"))
        self.assertNotIn("soy", guardrails.normalize_allergen("milk"))

    def test_is_dish_allowed_normalizes_synonyms(self):
        user = SimpleNamespace(diet="veg", allergens=["badam"])
        tree_nut_dish = SimpleNamespace(
            name="Rasmalai", veg_type="veg", jain_friendly=False, allergens=["dairy", "tree_nut"]
        )
        peanut_dish = SimpleNamespace(
            name="Peanut Chikki", veg_type="veg", jain_friendly=True, allergens=["peanut"]
        )
        self.assertFalse(guardrails.is_dish_allowed(tree_nut_dish, user))
        # badam -> tree_nut only, so peanut-only dish is still allowed
        self.assertTrue(guardrails.is_dish_allowed(peanut_dish, user))

        # Generic "nuts" blocks both peanut and tree_nut
        nut_user = SimpleNamespace(diet="veg", allergens=["nuts"])
        self.assertFalse(guardrails.is_dish_allowed(tree_nut_dish, nut_user))
        self.assertFalse(guardrails.is_dish_allowed(peanut_dish, nut_user))

    def test_multiturn_allergen_reply_extraction(self):
        history = [
            {"role": "user", "content": "I want something sweet under ₹300"},
            {"role": "assistant", "content": "Sweet cravings! Which city should I search in?"},
            {"role": "user", "content": "Chennai."},
            {"role": "assistant", "content": "Chennai, got it! Any ingredients you'd like me to avoid, such as nuts, dairy or gluten?"},
        ]
        self.assertEqual(
            guardrails.extract_session_allergens([], history, "badam"),
            ["tree_nut"],
        )
        self.assertEqual(
            guardrails.extract_session_allergens([], history, "nuts"),
            ["peanut", "tree_nut"],
        )
        self.assertEqual(
            guardrails.extract_session_allergens(["milk"], history, "soybeans"),
            ["dairy", "soy"],
        )
        self.assertEqual(
            guardrails.extract_session_allergens([], history, "none"),
            [],
        )

    def test_positive_dish_request_does_not_add_false_allergen(self):
        self.assertEqual(
            guardrails.extract_session_allergens([], [], "I want paneer biryani"),
            [],
        )
        self.assertEqual(
            guardrails.extract_session_allergens([], [], "no paneer and avoid soybeans"),
            ["dairy", "soy"],
        )
        self.assertEqual(
            guardrails.extract_session_allergens([], [], "dairy-free dinner please"),
            ["dairy"],
        )


class TestCityOverrideAndAgentGuardrails(unittest.TestCase):
    def test_explicit_city_overrides_saved_city_across_turns(self):
        history = [
            {"role": "user", "content": "I want something sweet under ₹300"},
            {"role": "assistant", "content": "Which city should I search in?"},
            {"role": "user", "content": "Chennai."},
            {"role": "assistant", "content": "Any allergies?"},
        ]
        self.assertEqual(guardrails.extract_explicit_city("nuts", history), "Chennai")
        self.assertEqual(guardrails.extract_explicit_city("try Bangalore instead", history), "Bengaluru")
        self.assertIsNone(guardrails.extract_explicit_city("something spicy", []))

    def test_execute_tool_forces_explicit_city_and_coerces_args(self):
        user = SimpleNamespace(
            id="u-test",
            city="Hyderabad",
            diet="veg",
            allergens=[],
            budget=300,
        )
        history = [
            {"role": "user", "content": "I want something sweet under ₹300"},
            {"role": "assistant", "content": "Which city should I search in?"},
            {"role": "user", "content": "Chennai."},
            {"role": "assistant", "content": "Chennai, got it! Any allergies or ingredients you'd like me to avoid?"},
        ]
        captured = {}

        def fake_search(**kwargs):
            captured.update(kwargs)
            return {"count": 0, "restaurants": []}

        fake_rest = SimpleNamespace(cuisine="South Indian")
        mock_db = MagicMock()
        mock_db.query.return_value.filter.return_value.all.return_value = [fake_rest]

        with (
            patch.dict(genie_agent.TOOL_FUNCTIONS, {"search_restaurants": fake_search}),
            patch.object(genie_agent, "SessionLocal", return_value=mock_db),
        ):
            out = genie_agent.execute_tool(
                tool_name="search_restaurants",
                arguments={
                    "city": "Hyderabad",  # model mistakenly passed saved city
                    "cuisine": "Desserts",
                    "min_rating": "4.0",
                    "max_price_band": "0",
                },
                access_token="tok-123",
                user=user,
                conversation_history=history,
                current_user_message="nuts",
            )

        self.assertEqual(captured["city"], "Chennai")
        self.assertEqual(captured["min_rating"], 4.0)
        self.assertEqual(captured["max_price_band"], 5)
        self.assertEqual(out["searched_city"], "Chennai")
        self.assertEqual(out["applied_allergens"], ["peanut", "tree_nut"])
        self.assertIn("South Indian", out["available_cuisines_in_city"])
        self.assertIn("Do NOT silently substitute", out["note"])

    def test_execute_tool_filters_menu_by_session_allergens(self):
        user = SimpleNamespace(id="u-test", city="Bengaluru", diet="veg", allergens=[], budget=500)
        history = [
            {"role": "assistant", "content": "Any allergies or ingredients to avoid?"},
            {"role": "user", "content": "badam"},
        ]
        fake_menu = {
            "restaurant_id": "R001",
            "restaurant_name": "Sweet Spot",
            "count": 2,
            "menu": [
                {"id": "D1", "name": "Rasmalai", "allergens": ["dairy", "tree_nut"], "price": 148},
                {"id": "D2", "name": "Fruit Custard", "allergens": ["dairy"], "price": 148},
            ],
        }
        with patch.dict(genie_agent.TOOL_FUNCTIONS, {"get_menu": lambda **kw: fake_menu}):
            out = genie_agent.execute_tool(
                tool_name="get_menu",
                arguments={"restaurant_id": "R001"},
                access_token="tok-123",
                user=user,
                conversation_history=history,
                current_user_message="show menu",
            )

        self.assertEqual(out["count"], 1)
        self.assertEqual(out["menu"][0]["name"], "Fruit Custard")
        self.assertEqual(out["applied_allergens"], ["tree_nut"])

    def test_execute_tool_blocks_add_to_cart_for_session_allergen(self):
        user = SimpleNamespace(id="u-test", city="Bengaluru", diet="veg", allergens=[], budget=500)
        history = [
            {"role": "assistant", "content": "Any allergies?"},
            {"role": "user", "content": "paneer"},
        ]
        dairy_dish = SimpleNamespace(
            id="D99",
            name="Chilli Paneer",
            veg_type="veg",
            jain_friendly=False,
            allergens=["dairy", "soy"],
        )
        mock_db = MagicMock()
        mock_db.query.return_value.filter.return_value.first.return_value = dairy_dish

        with (
            patch.object(genie_agent, "SessionLocal", return_value=mock_db),
            patch.dict(genie_agent.TOOL_FUNCTIONS, {"add_to_cart": MagicMock()}),
        ):
            with self.assertRaisesRegex(ValueError, "dietary or allergen"):
                genie_agent.execute_tool(
                    tool_name="add_to_cart",
                    arguments={"dish_id": "D99", "quantity": 1},
                    access_token="tok-123",
                    user=user,
                    conversation_history=history,
                    current_user_message="add it",
                )

    def test_recoverable_tool_error_allows_natural_followup_response(self):
        tool_call = SimpleNamespace(
            id="call_1",
            function=SimpleNamespace(name="add_to_cart", arguments='{"dish_id": "D99", "quantity": 1}'),
        )
        msg1 = MagicMock()
        msg1.tool_calls = [tool_call]
        msg1.content = None
        msg1.model_dump.return_value = {"role": "assistant", "tool_calls": [{"id": "call_1"}]}
        msg2 = SimpleNamespace(
            tool_calls=None,
            content="That dish contains dairy, so I skipped it. Want to see dairy-free options?",
        )
        resp1 = SimpleNamespace(model="m", usage=None, choices=[SimpleNamespace(message=msg1)])
        resp2 = SimpleNamespace(model="m", usage=None, choices=[SimpleNamespace(message=msg2)])
        user = SimpleNamespace(id="u-test", city="Chennai", diet="veg", allergens=[], budget=300)

        with (
            patch.object(genie_agent, "chat_completion", side_effect=[resp1, resp2]),
            patch.object(genie_agent, "execute_tool", side_effect=ValueError("This dish violates your allergen restrictions.")),
        ):
            out = genie_agent.run_agent(user, "tok", [], "add chilli paneer")

        self.assertIn("dairy-free options", out["response"])
        self.assertFalse(out["tool_events"][0]["result"]["success"])

    def test_place_order_confirmation_and_high_value_guards_preserved(self):
        user = SimpleNamespace(id="u-test", city="Pune", diet="veg", allergens=[], budget=5000)
        with self.assertRaisesRegex(ValueError, "Explicit user confirmation"):
            genie_agent.execute_tool(
                tool_name="place_order",
                arguments={"confirmation_id": "abc", "confirm_order": False, "confirm_high_value": False},
                access_token="tok",
                user=user,
                conversation_history=[],
                current_user_message="order it",
            )

        hv_id = str(uuid4())
        history = [{"role": "assistant", "content": f"Preview total ₹2500. Confirmation reference: {hv_id}"}]
        hv_preview = {
            "confirmation_id": hv_id,
            "user_id": user.id,
            "total": 2500,
            "confirmation_stage": "AWAITING_FIRST_CONFIRMATION",
            "used": 0,
        }
        with patch.object(genie_agent, "get_valid_order_preview", return_value=hv_preview):
            with self.assertRaisesRegex(ValueError, "2000"):
                genie_agent.execute_tool(
                    tool_name="place_order",
                    arguments={"confirmation_id": hv_id, "confirm_order": True, "confirm_high_value": False},
                    access_token="tok",
                    user=user,
                    conversation_history=history,
                    current_user_message="Yes, place the order",
                )


class TestChennaiLiveDatabaseSearch(unittest.TestCase):
    def test_chennai_restaurants_exist_and_filter_accurately(self):
        from app.database.connection import SessionLocal
        from app.models import Restaurant

        db = SessionLocal()
        try:
            chennai_open = db.query(Restaurant).filter(
                Restaurant.city.ilike("%chennai%"),
                Restaurant.is_open == True,
            ).all()
            self.assertGreater(len(chennai_open), 0)

            user = SimpleNamespace(id="u-hyd", city="Hyderabad", diet="veg", allergens=[], budget=500)
            with patch.object(mcp_server, "get_authenticated_user", return_value=user):
                res = mcp_server.search_restaurants(access_token="tok", city="Chennai")
            self.assertGreater(res["count"], 0)
            self.assertTrue(all(r["city"] == "Chennai" for r in res["restaurants"]))

            # Desserts cuisine does not exist in Chennai — must return 0, not Hyderabad!
            with patch.object(mcp_server, "get_authenticated_user", return_value=user):
                dessert_res = mcp_server.search_restaurants(
                    access_token="tok",
                    city="Chennai",
                    cuisine="Desserts",
                )
            self.assertEqual(dessert_res["count"], 0)
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
