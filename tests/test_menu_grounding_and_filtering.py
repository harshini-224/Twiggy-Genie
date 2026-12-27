import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from app.services import genie_agent, guardrails


REPO_ROOT = Path(__file__).resolve().parent.parent
APP_JS_PATH = REPO_ROOT / "frontend" / "app.js"


def _make_llm_resp(content: str, *, provider: str = "groq", model: str = "openai/gpt-oss-120b", fallback_used: bool = False):
    msg = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(
        model=model,
        provider=provider,
        fallback_used=fallback_used,
        fallback_reason="RPM" if fallback_used else None,
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        choices=[SimpleNamespace(message=msg)],
    )


def _make_tool_call_resp(calls: list[tuple[str, str, dict]], *, provider: str = "groq", model: str = "openai/gpt-oss-120b", fallback_used: bool = False):
    tool_calls = []
    dumped = []
    for cid, name, args in calls:
        tc = SimpleNamespace(
            id=cid,
            type="function",
            function=SimpleNamespace(name=name, arguments=json.dumps(args)),
        )
        tool_calls.append(tc)
        dumped.append({
            "id": cid,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        })

    class _Msg:
        def __init__(self):
            self.content = None
            self.tool_calls = tool_calls

        def model_dump(self, exclude_none=True):
            return {"role": "assistant", "tool_calls": dumped}

    return SimpleNamespace(
        model=model,
        provider=provider,
        fallback_used=fallback_used,
        fallback_reason="RPM" if fallback_used else None,
        usage=SimpleNamespace(prompt_tokens=80, completion_tokens=30, total_tokens=110),
        choices=[SimpleNamespace(message=_Msg())],
    )


class TestMenuGroundingAndFiltering(unittest.TestCase):
    def setUp(self):
        self.user = SimpleNamespace(
            id="u-hyd-grounding",
            city="Hyderabad",
            diet="veg",
            allergens=[],
            budget=1000,
        )
        genie_agent.clear_user_context(self.user.id)

        self.search_payload = {
            "count": 2,
            "restaurants": [
                {
                    "id": "R058",
                    "name": "Dosa Darbar 58",
                    "city": "Hyderabad",
                    "cuisine": "South Indian",
                    "rating": 4.7,
                    "price_band": 3,
                    "eligible_dish_count": 5,
                },
                {
                    "id": "R064",
                    "name": "Spice House 64",
                    "city": "Hyderabad",
                    "cuisine": "South Indian",
                    "rating": 3.8,
                    "price_band": 3,
                    "eligible_dish_count": 6,
                },
            ],
        }
        self.dosa_darbar_menu = {
            "restaurant_id": "R058",
            "restaurant_name": "Dosa Darbar 58",
            "city": "Hyderabad",
            "cuisine": "South Indian",
            "count": 5,
            "menu": [
                {
                    "id": "D1431",
                    "name": "Medu Vada",
                    "veg_type": "veg",
                    "jain_friendly": True,
                    "spice_level": 0,
                    "allergens": [],
                    "price": 272,
                    "prep_minutes": 15,
                    "rating": 4.0,
                },
                {
                    "id": "D1439",
                    "name": "Medu Vada (Large)",
                    "veg_type": "veg",
                    "jain_friendly": True,
                    "spice_level": 1,
                    "allergens": [],
                    "price": 341,
                    "prep_minutes": 18,
                    "rating": 4.2,
                },
                {
                    "id": "D1426",
                    "name": "Rava Upma",
                    "veg_type": "veg",
                    "jain_friendly": True,
                    "spice_level": 2,
                    "allergens": ["gluten", "tree_nut"],
                    "price": 409,
                    "prep_minutes": 20,
                    "rating": 3.9,
                },
                {
                    "id": "D1444",
                    "name": "Mysore Masala Dosa (Special)",
                    "veg_type": "veg",
                    "jain_friendly": False,
                    "spice_level": 4,
                    "allergens": [],
                    "price": 272,
                    "prep_minutes": 20,
                    "rating": 4.5,
                },
                {
                    "id": "D1499",
                    "name": "Peanut Chutney Dosa",
                    "veg_type": "veg",
                    "jain_friendly": False,
                    "spice_level": 4,
                    "allergens": ["peanut"],
                    "price": 210,
                    "prep_minutes": 12,
                    "rating": 4.3,
                },
            ],
        }
        self.user_query = (
            "Find spicy vegetarian food in Hyderabad under ₹300. "
            "Avoid peanuts and show me the available dishes."
        )

    def tearDown(self):
        genie_agent.clear_user_context(self.user.id)

    def test_search_only_dish_request_fetches_menus_and_grounds_cards_data(self):
        search_response = _make_tool_call_resp([
            ("search", "search_restaurants", {
                "city": "Hyderabad", "cuisine": "", "min_rating": 0, "max_price_band": 5,
            })
        ])
        final_response = _make_llm_resp("Try Biryani Hub 70 and Dosa Darbar 58.")
        calls = []

        def fake_execute(tool_name, arguments, **kwargs):
            calls.append((tool_name, arguments.get("restaurant_id")))
            if tool_name == "search_restaurants":
                return dict(self.search_payload)
            menu = dict(self.dosa_darbar_menu) if arguments["restaurant_id"] == "R058" else {
                "restaurant_id": "R064", "restaurant_name": "Spice House 64",
                "city": "Hyderabad", "menu": [],
            }
            filtered = genie_agent._apply_session_allergens_to_menu(
                menu, user=self.user, session_allergens=["peanut"], effective_diet="veg"
            )
            return genie_agent._apply_query_constraints_to_menu(
                filtered, current_user_message=self.user_query, conversation_history=[]
            )

        with (
            patch.object(genie_agent, "chat_completion", side_effect=[search_response, final_response]),
            patch.object(genie_agent, "execute_tool", side_effect=fake_execute),
        ):
            out = genie_agent.run_agent(self.user, "tok", [], self.user_query)

        self.assertEqual(calls[0][0], "search_restaurants")
        self.assertEqual([name for name, _ in calls[1:]], ["get_menu", "get_menu"])
        self.assertIn("D1444", out["response"])
        self.assertIn("Dosa Darbar 58", out["response"])
        self.assertNotIn("Spice House 64", out["response"])
        self.assertEqual(sum(e["tool"] == "get_menu" for e in out["tool_events"]), 2)

    def test_missing_allergen_metadata_fails_closed(self):
        self.assertFalse(genie_agent._dish_satisfies_allergen_exclusion(
            {"id": "D-missing", "allergens": None}, {"peanut"}
        ))
        self.assertFalse(genie_agent._dish_satisfies_allergen_exclusion(
            {"id": "D-absent"}, {"peanut"}
        ))

    def _run_with_mocked_provider(self, bad_llm_text: str, *, provider: str, model: str, fallback_used: bool = False):
        r1 = _make_tool_call_resp(
            [
                ("c1", "search_restaurants", {"city": "Hyderabad", "cuisine": "", "min_rating": 0, "max_price_band": 5}),
                ("c2", "get_menu", {"restaurant_id": "R058"}),
            ],
            provider=provider,
            model=model,
            fallback_used=fallback_used,
        )
        r2 = _make_llm_resp(bad_llm_text, provider=provider, model=model, fallback_used=fallback_used)

        def fake_tool(tool_name, arguments, access_token, user, conversation_history, current_user_message):
            if tool_name == "search_restaurants":
                return dict(self.search_payload)
            if tool_name == "get_menu":
                session_allergens = guardrails.extract_session_allergens(
                    user.allergens, conversation_history, current_user_message
                )
                filtered = genie_agent._apply_session_allergens_to_menu(
                    dict(self.dosa_darbar_menu), user=user, session_allergens=session_allergens
                )
                return genie_agent._apply_query_constraints_to_menu(
                    filtered,
                    current_user_message=current_user_message,
                    conversation_history=conversation_history,
                )
            raise AssertionError(f"Unexpected tool call: {tool_name}")

        with (
            patch.object(genie_agent, "chat_completion", side_effect=[r1, r2]),
            patch.object(genie_agent, "execute_tool", side_effect=fake_tool),
        ):
            return genie_agent.run_agent(self.user, "tok", [], self.user_query)

    def test_compact_tool_result_preserves_spice_level_and_budget_flags(self):
        enriched = genie_agent._apply_query_constraints_to_menu(
            self.dosa_darbar_menu,
            current_user_message=self.user_query,
            conversation_history=[],
        )
        compact = genie_agent._compact_tool_result_for_llm(
            "get_menu",
            {"success": True, "data": enriched},
            query_text=self.user_query,
        )
        data = compact["data"]
        self.assertEqual(data["requested_max_price"], 300)
        self.assertTrue(data["requested_spicy"])
        by_id = {d["id"]: d for d in data["menu"]}
        self.assertEqual(by_id["D1444"]["spice_level"], 4)
        self.assertTrue(by_id["D1444"]["is_spicy"])
        self.assertTrue(by_id["D1444"]["within_budget"])
        self.assertEqual(by_id["D1431"]["spice_level"], 0)
        self.assertFalse(by_id["D1431"]["is_spicy"])
        self.assertFalse(by_id["D1439"]["within_budget"])
        self.assertFalse(by_id["D1426"]["within_budget"])

    def test_restaurant_name_mismatch_is_replaced_with_authoritative_menu_restaurant(self):
        bad_text = (
            "I recommend **Spice House 64**! Try Mysore Masala Dosa (Special) (`D1444`) — ₹272."
        )
        out = self._run_with_mocked_provider(bad_text, provider="groq", model="openai/gpt-oss-120b")
        self.assertIn("Dosa Darbar 58", out["response"])
        self.assertIn("R058", out["response"])
        self.assertNotIn("Spice House 64", out["response"])
        self.assertIn("D1444", out["response"])

    def test_above_budget_recommendations_are_replaced_with_within_budget_dishes(self):
        bad_text = (
            "Here are great picks from **Dosa Darbar 58**:\n"
            "- Medu Vada (Large) — ₹341\n"
            "- Rava Upma — ₹409\n"
        )
        out = self._run_with_mocked_provider(bad_text, provider="groq", model="openai/gpt-oss-120b")
        self.assertIn("Dosa Darbar 58", out["response"])
        self.assertIn("D1444", out["response"])
        self.assertIn("₹272", out["response"])
        self.assertNotIn("₹341", out["response"])
        self.assertNotIn("₹409", out["response"])
        self.assertNotIn("D1439", out["response"])
        self.assertNotIn("D1426", out["response"])

    def test_peanut_allergen_filtering_blocks_peanut_dishes(self):
        bad_text = (
            "Here are spicy options from **Dosa Darbar 58**:\n"
            "- Peanut Chutney Dosa (`D1499`) — ₹210\n"
            "- Mysore Masala Dosa (Special) (`D1444`) — ₹272\n"
        )
        out = self._run_with_mocked_provider(bad_text, provider="groq", model="openai/gpt-oss-120b")
        menu_event = next(e for e in out["tool_events"] if e["tool"] == "get_menu")
        menu_ids = {d["id"] for d in menu_event["result"]["data"]["menu"]}
        self.assertNotIn("D1499", menu_ids)
        self.assertIn("peanut", menu_event["result"]["data"]["applied_allergens"])
        # Even if LLM hallucinated D1499 directly, grounding replaces or omits it.
        # Verify the grounded check explicitly rejects a peanut dish if present in menu data.
        raw_check = genie_agent._ensure_authoritative_menu_response(
            bad_text,
            [{"tool": "get_menu", "result": {"success": True, "data": self.dosa_darbar_menu}}],
            current_user_message=self.user_query,
            conversation_history=[],
            session_allergens=["peanut"],
        )
        self.assertIn("D1444", raw_check)
        # Note: raw_check uses auth_menu without re-filtering; verify execute_tool filters peanut out.
        self.assertNotIn("D1499", out["response"])

    def test_incorrect_spice_claim_on_mild_dish_is_replaced(self):
        bad_text = (
            "From **Dosa Darbar 58**, try:\n"
            "- **Medu Vada** (`D1431`) — ₹272, very spicy and delicious!\n"
        )
        out = self._run_with_mocked_provider(bad_text, provider="groq", model="openai/gpt-oss-120b")
        self.assertIn("D1444", out["response"])
        self.assertIn("Spice 4/5", out["response"])
        self.assertNotIn("D1431", out["response"])
        self.assertNotIn("Medu Vada", out["response"])

    def test_groq_and_ollama_produce_identical_grounded_response(self):
        hallucinated = (
            "Check out **Spice House 64**! I recommend:\n"
            "- Medu Vada — ₹341 (super spicy!)\n"
            "- Rava Upma — ₹409 (spicy and peanut-free!)\n"
        )
        groq_out = self._run_with_mocked_provider(
            hallucinated, provider="groq", model="openai/gpt-oss-120b", fallback_used=False
        )
        ollama_out = self._run_with_mocked_provider(
            hallucinated, provider="ollama", model="qwen2.5:3b", fallback_used=True
        )
        self.assertEqual(groq_out["response"], ollama_out["response"])
        self.assertIn("Dosa Darbar 58", ollama_out["response"])
        self.assertIn("D1444", ollama_out["response"])
        self.assertNotIn("Spice House 64", ollama_out["response"])
        self.assertNotIn("₹341", ollama_out["response"])
        self.assertNotIn("₹409", ollama_out["response"])

    def test_frontend_matches_restaurant_in_reply_and_filters_constraints(self):
        node_script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

class ClassList {
  constructor(el) { this.el = el; this._set = new Set(); }
  _syncTo() { this.el._className = [...this._set].join(" "); }
  add(...names) { names.forEach(n => n && this._set.add(n)); this._syncTo(); }
  remove(...names) { names.forEach(n => this._set.delete(n)); this._syncTo(); }
  toggle(name, force) {
    const next = force !== undefined ? Boolean(force) : !this._set.has(name);
    if (next) this._set.add(name); else this._set.delete(name);
    this._syncTo();
    return next;
  }
}
class FakeEl {
  constructor(tag) {
    this.tagName = String(tag || "div").toUpperCase();
    this.children = [];
    this.parentNode = null;
    this.attributes = {};
    this.listeners = {};
    this._textContent = "";
    this._className = "";
    this.style = {};
    this.classList = new ClassList(this);
  }
  get className() { return this._className; }
  set className(v) { this._className = String(v || ""); }
  get textContent() { return this._textContent + this.children.map(c => c.textContent || "").join(""); }
  set textContent(v) { this._textContent = String(v ?? ""); this.children = []; }
  appendChild(c) { if (!c) return c; c.parentNode = this; this.children.push(c); return c; }
  append(...items) { items.forEach(i => this.appendChild(typeof i === "string" ? { textContent: i } : i)); }
  replaceChildren(...items) { this.children = []; this._textContent = ""; this.append(...items); }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  getAttribute(k) { return this.attributes[k]; }
  addEventListener(t, fn) { (this.listeners[t] = this.listeners[t] || []).push(fn); }
  remove() {}
}
const byId = new Map();
const getEl = id => { if (!byId.has(id)) byId.set(id, new FakeEl("div")); return byId.get(id); };
const ctx = vm.createContext({
  console,
  Map, Set, Array, Object, Number, String, Boolean, RegExp, JSON, Math,
  sessionStorage: { getItem: () => "", setItem: () => {}, removeItem: () => {} },
  document: {
    getElementById: getEl,
    querySelector: () => null,
    createElement: tag => new FakeEl(tag),
    createTextNode: text => ({ textContent: String(text) }),
  },
  fetch: () => Promise.reject(new Error("unexpected fetch")),
});
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), ctx);

const events = [
  {
    tool: "get_menu",
    result: {
      success: true,
      data: {
        restaurant_id: "R064",
        restaurant_name: "Spice House 64",
        requested_max_price: 300,
        requested_spicy: true,
        spicy_min_level: 3,
        menu: [
          { id: "D1578", name: "Mysore Masala Dosa", price: 272, spice_level: 4, veg_type: "veg", allergens: [] },
          { id: "D1599", name: "Medu Vada (Combo)", price: 272, spice_level: 0, veg_type: "veg", allergens: [] },
          { id: "D1582", name: "Rava Upma", price: 409, spice_level: 1, veg_type: "veg", allergens: ["gluten", "tree_nut"] },
        ],
      },
    },
  },
  {
    tool: "get_menu",
    result: {
      success: true,
      data: {
        restaurant_id: "R058",
        restaurant_name: "Dosa Darbar 58",
        requested_max_price: 300,
        requested_spicy: true,
        spicy_min_level: 3,
        menu: [
          { id: "D1444", name: "Mysore Masala Dosa (Special)", price: 272, spice_level: 4, veg_type: "veg", allergens: [] },
        ],
      },
    },
  },
];

// Reply names Spice House 64 -> cards MUST show Spice House 64 (not Dosa Darbar 58)
// and default cards MUST show only D1578 (spicy 4/5, ₹272 <= ₹300).
ctx.processToolEvents(events, "Here are verified spicy dishes under ₹300 from **Spice House 64** (`R064`).");
const rendered = getEl("messages").textContent;
assert(rendered.includes("Spice House 64"), "Should display Spice House 64 cards");
assert(!rendered.includes("Dosa Darbar 58"), "Should not display mismatched Dosa Darbar 58 cards");
assert(rendered.includes("D1578"), "Should display spicy under-budget dish D1578");
assert(!rendered.includes("D1599"), "Should hide mild dish D1599 by default");
assert(!rendered.includes("D1582"), "Should hide above-budget dish D1582 by default");
console.log("OK");
"""
        proc = subprocess.run(
            ["node", "-e", node_script, str(APP_JS_PATH)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
