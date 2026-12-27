import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import httpx
from fastapi.testclient import TestClient

from app.main import app
from app.routes import agent as agent_route
from app.services import genie_agent, llm_client


def _make_rate_limit_error(rate_limit_type: str = "RPM", is_daily: bool = False) -> llm_client.LLMRateLimitError:
    return llm_client.LLMRateLimitError(
        f"Groq rate limit ({rate_limit_type}).",
        status_code=429,
        rate_limit_type=rate_limit_type,
        is_daily_quota_exhausted=is_daily,
        retry_after_seconds=3600.0 if is_daily else 2.0,
        headers={"x-ratelimit-remaining-requests": "0"},
        attempts=1 if is_daily else 3,
    )


class TestOllamaFallback(unittest.TestCase):
    def test_groq_success_uses_groq_without_ollama(self):
        fake_groq_resp = SimpleNamespace(
            model="openai/gpt-oss-120b",
            usage=SimpleNamespace(prompt_tokens=40, completion_tokens=15, total_tokens=55),
            choices=[SimpleNamespace(message=SimpleNamespace(content="Hi from Groq!", tool_calls=None))],
        )
        with (
            patch.dict(os.environ, {"LLM_PROVIDER": "groq", "LLM_FALLBACK_PROVIDER": "ollama"}),
            patch.object(llm_client, "_execute_groq_call", return_value=fake_groq_resp) as mock_groq,
            patch.object(llm_client, "_call_ollama_chat") as mock_ollama,
        ):
            resp = llm_client.chat_completion([{"role": "user", "content": "hi"}])

        mock_groq.assert_called_once()
        mock_ollama.assert_not_called()
        info = llm_client.extract_provider_info(resp)
        self.assertEqual(info["provider"], "groq")
        self.assertEqual(info["model"], "openai/gpt-oss-120b")
        self.assertFalse(info["fallback_used"])

    def test_groq_rpm_limit_switches_to_ollama(self):
        ollama_resp = llm_client.parse_ollama_response(
            {
                "model": "qwen2.5:3b",
                "message": {"role": "assistant", "content": "Hi from local Ollama!"},
                "prompt_eval_count": 25,
                "eval_count": 10,
            },
            fallback_used=True,
            fallback_reason="RPM",
        )
        with (
            patch.dict(os.environ, {"LLM_PROVIDER": "groq", "LLM_FALLBACK_PROVIDER": "ollama", "OLLAMA_MODEL": "qwen2.5:3b"}),
            patch.object(llm_client, "_execute_groq_call", side_effect=_make_rate_limit_error("RPM", False)),
            patch.object(llm_client, "_call_ollama_chat", return_value=ollama_resp) as mock_ollama,
        ):
            resp = llm_client.chat_completion([{"role": "user", "content": "hi"}], tools=genie_agent.TOOLS)

        mock_ollama.assert_called_once()
        self.assertEqual(resp.provider, "ollama")
        self.assertEqual(resp.model, "qwen2.5:3b")
        self.assertTrue(resp.fallback_used)
        usage = llm_client.extract_usage(resp)
        self.assertEqual(usage["provider"], "ollama")
        self.assertEqual(usage["prompt_tokens"], 25)
        self.assertEqual(usage["completion_tokens"], 10)
        self.assertEqual(usage["total_tokens"], 35)
        self.assertEqual(usage["api_cost_inr"], 0.0)

    def test_groq_daily_quota_switches_to_ollama_immediately(self):
        daily_rl = _make_rate_limit_error("TPD", True)
        ollama_resp = llm_client.parse_ollama_response(
            {
                "model": "qwen2.5:3b",
                "message": {"role": "assistant", "content": "Handled locally."},
                "prompt_eval_count": 30,
                "eval_count": 8,
            },
            fallback_used=True,
            fallback_reason="TPD",
        )
        with (
            patch.dict(os.environ, {"LLM_PROVIDER": "groq", "LLM_FALLBACK_PROVIDER": "ollama"}),
            patch.object(llm_client, "_execute_groq_call", side_effect=daily_rl) as mock_groq,
            patch.object(llm_client, "_call_ollama_chat", return_value=ollama_resp) as mock_ollama,
            patch.object(llm_client.time, "sleep") as mock_sleep,
        ):
            resp = llm_client.chat_completion([{"role": "user", "content": "find veg food"}])

        mock_groq.assert_called_once()
        mock_ollama.assert_called_once()
        mock_sleep.assert_not_called()
        self.assertEqual(resp.provider, "ollama")
        self.assertTrue(resp.fallback_used)

    def test_parse_ollama_response_with_tool_calls(self):
        payload = {
            "model": "qwen2.5:3b",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "search_restaurants",
                            "arguments": {"city": "Bengaluru", "cuisine": "Desserts", "min_rating": 0, "max_price_band": 5},
                        }
                    }
                ],
            },
            "prompt_eval_count": 120,
            "eval_count": 24,
        }
        resp = llm_client.parse_ollama_response(payload, fallback_used=True, fallback_reason="RPM")
        msg = resp.choices[0].message
        self.assertEqual(len(msg.tool_calls), 1)
        tc = msg.tool_calls[0]
        self.assertEqual(tc.function.name, "search_restaurants")
        self.assertEqual(json.loads(tc.function.arguments)["city"], "Bengaluru")
        dumped = msg.model_dump(exclude_none=True)
        self.assertEqual(dumped["role"], "assistant")
        self.assertEqual(dumped["tool_calls"][0]["function"]["name"], "search_restaurants")
        self.assertEqual(resp.usage.total_tokens, 144)

    def test_ollama_tool_calls_execute_through_mcp_and_track_separate_usage(self):
        groq_first = SimpleNamespace(
            provider="groq",
            model="openai/gpt-oss-120b",
            fallback_used=False,
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20, total_tokens=120),
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                id="call_groq_1",
                                function=SimpleNamespace(name="view_cart", arguments="{}"),
                            )
                        ],
                        model_dump=lambda exclude_none=True: {
                            "role": "assistant",
                            "tool_calls": [{"id": "call_groq_1", "type": "function", "function": {"name": "view_cart", "arguments": "{}"}}],
                        },
                    )
                )
            ],
        )
        ollama_second = llm_client.parse_ollama_response(
            {
                "model": "qwen2.5:3b",
                "message": {"role": "assistant", "content": "Your cart is empty right now."},
                "prompt_eval_count": 80,
                "eval_count": 12,
            },
            fallback_used=True,
            fallback_reason="TPM",
        )
        user = SimpleNamespace(id="u-ollama", city="Bengaluru", diet="veg", allergens=[], budget=500)

        with (
            patch.object(genie_agent, "chat_completion", side_effect=[groq_first, ollama_second]),
            patch.object(genie_agent, "execute_tool", return_value={"items": [], "total": 0}) as mock_exec,
        ):
            out = genie_agent.run_agent(user, "tok", [], "show my cart")

        mock_exec.assert_called_once()
        self.assertEqual(out["provider"], "ollama")
        self.assertEqual(out["model"], "qwen2.5:3b")
        self.assertTrue(out["fallback_used"])
        self.assertEqual(out["usage"]["api_cost_inr"], 0.0)
        # Verify Groq and Ollama token usage are tracked separately, not mixed.
        self.assertEqual(out["usage"]["by_provider"]["groq"]["total_tokens"], 120)
        self.assertEqual(out["usage"]["by_provider"]["ollama"]["total_tokens"], 92)
        self.assertEqual(out["usage"]["by_provider"]["ollama"]["api_cost_inr"], 0.0)

    def test_both_providers_unavailable_returns_friendly_error(self):
        fake_key = "synthetic-test-credential-not-a-real-key"
        with (
            patch.dict(os.environ, {"GROQ_API_KEY": fake_key, "LLM_PROVIDER": "groq", "LLM_FALLBACK_PROVIDER": "ollama"}),
            patch.object(llm_client, "_execute_groq_call", side_effect=_make_rate_limit_error("RPD", True)),
            patch.object(llm_client.httpx, "post", side_effect=httpx.ConnectError("Connection refused")),
        ):
            with self.assertRaises(llm_client.LLMRequestError) as ctx:
                llm_client.chat_completion([{"role": "user", "content": "hi"}])

        err = ctx.exception
        self.assertEqual(err.status_code, 503)
        self.assertEqual(err.provider_code, "BOTH_PROVIDERS_UNAVAILABLE")
        self.assertIn("Both AI services", err.message)
        self.assertNotIn(fake_key, err.message)

    def test_non_rate_limit_error_does_not_fallback_to_ollama(self):
        auth_err = llm_client.LLMRequestError("Groq authentication failed. Check your API key.", status_code=401)
        with (
            patch.dict(os.environ, {"LLM_PROVIDER": "groq", "LLM_FALLBACK_PROVIDER": "ollama"}),
            patch.object(llm_client, "_execute_groq_call", side_effect=auth_err),
            patch.object(llm_client, "_call_ollama_chat") as mock_ollama,
        ):
            with self.assertRaises(llm_client.LLMRequestError) as ctx:
                llm_client.chat_completion([{"role": "user", "content": "hi"}])

        self.assertEqual(ctx.exception.status_code, 401)
        mock_ollama.assert_not_called()

    def test_order_confirmation_safeguards_enforced_with_ollama(self):
        user = SimpleNamespace(id="u-safe", city="Pune", diet="veg", allergens=[], budget=5000)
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

    def test_agent_route_exposes_provider_metadata(self):
        fake_user = SimpleNamespace(id="u1", city="Bengaluru", diet="veg", allergens=[], budget=500)
        client = TestClient(app)
        with (
            patch.object(agent_route, "SessionLocal", return_value=MagicMock()),
            patch.object(agent_route, "get_authenticated_user", return_value=fake_user),
            patch.object(
                agent_route,
                "run_agent",
                return_value={
                    "response": "Hello locally!",
                    "tool_events": [],
                    "iterations": 1,
                    "usage": {"provider": "ollama", "api_cost_inr": 0.0, "total_tokens": 30},
                    "provider": "ollama",
                    "model": "qwen2.5:3b",
                    "fallback_used": True,
                    "fallback_reason": "TPM",
                },
            ),
        ):
            resp = client.post(
                "/api/agent/chat",
                headers={"Authorization": "Bearer test-token"},
                json={"message": "hi", "conversation_history": []},
            )

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["provider"], "ollama")
        self.assertEqual(body["model"], "qwen2.5:3b")
        self.assertTrue(body["fallback_used"])
        self.assertEqual(body["fallback_reason"], "TPM")

    def test_groq_tpm_limit_switches_to_ollama(self):
        ollama_resp = llm_client.parse_ollama_response(
            {"model": "qwen2.5:3b", "message": {"role": "assistant", "content": "OK locally."}, "prompt_eval_count": 20, "eval_count": 5},
            fallback_used=True,
            fallback_reason="TPM",
        )
        with (
            patch.dict(os.environ, {"LLM_PROVIDER": "groq", "LLM_FALLBACK_PROVIDER": "ollama"}),
            patch.object(llm_client, "_execute_groq_call", side_effect=_make_rate_limit_error("TPM", False)),
            patch.object(llm_client, "_call_ollama_chat", return_value=ollama_resp) as mock_ollama,
        ):
            resp = llm_client.chat_completion([{"role": "user", "content": "search veg"}])
        mock_ollama.assert_called_once()
        self.assertEqual(resp.provider, "ollama")
        self.assertEqual(resp.fallback_reason, "TPM")

    def test_groq_413_compacts_prompt_and_falls_back_to_ollama(self):
        err_413 = llm_client.LLMRequestError(
            "Groq API error (413): Request too large for model on tokens per minute (TPM): Limit 8000, Requested 8918",
            status_code=413,
            provider_message="Request too large for model on tokens per minute (TPM): Limit 8000, Requested 8918",
        )
        long_history = [{"role": "system", "content": "sys"}]
        conf_id = str(uuid4())
        long_history.append({"role": "assistant", "content": f"Confirmation reference: {conf_id}"})
        for i in range(18):
            long_history.append({"role": "user", "content": f"old message {i} " + ("x" * 400)})
        long_history.append({"role": "user", "content": "Latest request: confirm?"})

        ollama_resp = llm_client.parse_ollama_response(
            {"model": "qwen2.5:3b", "message": {"role": "assistant", "content": "Got it!"}, "prompt_eval_count": 50, "eval_count": 5},
            fallback_used=True,
            fallback_reason="HTTP_413_TPM_EXCEEDED",
        )
        seen_calls = []

        def groq_side_effect(req, **kwargs):
            seen_calls.append(len(req["messages"]))
            raise err_413

        with (
            patch.dict(os.environ, {"LLM_PROVIDER": "groq", "LLM_FALLBACK_PROVIDER": "ollama", "LLM_MAX_HISTORY_MESSAGES": "10"}),
            patch.object(llm_client, "_execute_groq_call", side_effect=groq_side_effect),
            patch.object(llm_client, "_call_ollama_chat", return_value=ollama_resp) as mock_ollama,
        ):
            resp = llm_client.chat_completion(long_history)

        # First call had full list; second call was compacted; then fell back to Ollama.
        self.assertEqual(len(seen_calls), 2)
        self.assertLess(seen_calls[1], seen_calls[0])
        mock_ollama.assert_called_once()
        self.assertEqual(resp.provider, "ollama")
        # Confirmation reference must survive compaction!
        compacted_check = llm_client.compact_messages_for_prompt(long_history, max_history_messages=6)
        self.assertTrue(any(conf_id in str(m.get("content", "")) for m in compacted_check))
        self.assertIn("Latest request: confirm?", str(compacted_check[-1].get("content", "")))

    def test_groq_recovery_on_subsequent_request_and_sticky_within_single_turn(self):
        ollama_tc = llm_client.parse_ollama_response(
            {
                "model": "qwen2.5:3b",
                "message": {
                    "role": "assistant",
                    "content": '```json\n{"name": "view_cart", "arguments": {}}\n```',
                },
                "prompt_eval_count": 40,
                "eval_count": 10,
            },
            allowed_tool_names=set(genie_agent._TOOL_SCHEMAS.keys()),
            fallback_used=True,
            fallback_reason="RPM",
        )
        ollama_final = llm_client.parse_ollama_response(
            {"model": "qwen2.5:3b", "message": {"role": "assistant", "content": "Cart checked locally."}, "prompt_eval_count": 45, "eval_count": 8},
            fallback_used=True,
            fallback_reason="RPM",
        )
        groq_recovered = SimpleNamespace(
            provider="groq",
            model="openai/gpt-oss-120b",
            fallback_used=False,
            fallback_reason=None,
            usage=SimpleNamespace(prompt_tokens=30, completion_tokens=10, total_tokens=40),
            choices=[SimpleNamespace(message=SimpleNamespace(content="Back on Groq!", tool_calls=None))],
        )
        user = SimpleNamespace(id="u-rec", city="Bengaluru", diet="veg", allergens=[], budget=500)

        # Turn 1: fallback happens on iter 0, iter 1 stays pinned to ollama (no flapping!)
        seen_force = []

        def turn1_chat(**kwargs):
            seen_force.append(kwargs.get("force_provider"))
            return ollama_tc if len(seen_force) == 1 else ollama_final

        with (
            patch.object(genie_agent, "chat_completion", side_effect=turn1_chat),
            patch.object(genie_agent, "execute_tool", return_value={"items": [], "total": 0}),
        ):
            out1 = genie_agent.run_agent(user, "tok", [], "show my cart")
        self.assertEqual(out1["provider"], "ollama")
        self.assertTrue(out1["fallback_used"])
        self.assertEqual(seen_force, [None, "ollama"])
        self.assertEqual(out1["usage"]["groq_failures"], 1)

        # Turn 2: Groq is available again -> recovers automatically!
        with patch.object(genie_agent, "chat_completion", return_value=groq_recovered):
            out2 = genie_agent.run_agent(user, "tok", [{"role": "user", "content": "show my cart"}], "thanks")
        self.assertEqual(out2["provider"], "groq")
        self.assertFalse(out2["fallback_used"])

    def test_json_tool_call_adapter_and_schema_validation(self):
        # Valid JSON tool call emitted in content is adapted properly.
        resp = llm_client.parse_ollama_response(
            {
                "model": "qwen2.5:3b",
                "message": {"role": "assistant", "content": '{"name": "get_menu", "arguments": {"restaurant_id": "R103"}}'},
            },
            allowed_tool_names=set(genie_agent._TOOL_SCHEMAS.keys()),
        )
        self.assertEqual(resp.choices[0].message.tool_calls[0].function.name, "get_menu")

        # Unknown tool name is ignored by adapter and rejected by validator.
        bad_resp = llm_client.parse_ollama_response(
            {
                "model": "qwen2.5:3b",
                "message": {"role": "assistant", "content": '{"name": "delete_database", "arguments": {}}'},
            },
            allowed_tool_names=set(genie_agent._TOOL_SCHEMAS.keys()),
        )
        self.assertIsNone(bad_resp.choices[0].message.tool_calls)
        with self.assertRaisesRegex(ValueError, "Unknown tool"):
            genie_agent._validate_tool_call_against_schema("delete_database", {})
        with self.assertRaisesRegex(ValueError, "Missing required"):
            genie_agent._validate_tool_call_against_schema("add_to_cart", {"dish_id": "D1"})
        with self.assertRaisesRegex(ValueError, "Invalid integer"):
            genie_agent._validate_tool_call_against_schema("add_to_cart", {"dish_id": "D1", "quantity": True})

    def test_context_preserved_when_switching_providers_mid_conversation(self):
        user = SimpleNamespace(id="u-ctx", city="Hyderabad", diet="veg", allergens=[], budget=500)
        history = [
            {"role": "user", "content": "Find desserts in Chennai"},
            {"role": "assistant", "content": "No dessert spots in Chennai — want South Indian instead?"},
            {"role": "user", "content": "Actually I'm allergic to milk"},
        ]
        captured_prompts = []

        def fake_chat(**kwargs):
            captured_prompts.append(kwargs["messages"][0]["content"])
            return llm_client.parse_ollama_response(
                {"model": "qwen2.5:3b", "message": {"role": "assistant", "content": "Got it, avoiding dairy in Chennai!"}, "prompt_eval_count": 50, "eval_count": 9},
                fallback_used=True,
                fallback_reason="RPM",
            )

        with patch.object(genie_agent, "chat_completion", side_effect=fake_chat):
            out = genie_agent.run_agent(user, "tok", history, "show options")
        self.assertEqual(out["provider"], "ollama")
        self.assertIn("Chennai", captured_prompts[0])
        self.assertIn("dairy", captured_prompts[0])


if __name__ == "__main__":
    unittest.main()
