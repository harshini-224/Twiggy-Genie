import os
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app import mcp_server
from app.database.connection import engine
from app.main import app
from app.routes import eval as eval_route
from scripts import run_evals


class _NonClosingSession:
    """Wrap a savepoint-scoped session so endpoints/MCP tools do not close or commit it."""

    def __init__(self, session):
        self._session = session

    def close(self):
        pass

    def __getattr__(self, name):
        return getattr(self._session, name)


class TestEvalEndpointPolicy(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.payload = {
            "diet": "veg",
            "allergens": [],
            "city": "Pune",
            "budget": 500,
        }

    def test_enabled_in_development_and_test_creates_user_and_preserves_response(self):
        for env_name in ("development", "local", "test", "testing", "eval", "evaluation"):
            with self.subTest(app_env=env_name):
                mock_db = MagicMock()
                with (
                    patch.dict(os.environ, {"APP_ENV": env_name}, clear=False),
                    patch.dict(os.environ, {}, clear=False) as env_patch,
                    patch.object(eval_route, "SessionLocal", return_value=mock_db),
                ):
                    env_patch.pop("ENABLE_EVAL_ENDPOINT", None)
                    env_patch.pop("ENVIRONMENT", None)

                    self.assertTrue(eval_route.is_eval_endpoint_enabled())
                    resp = self.client.post("/api/eval/token", json=self.payload)

                self.assertEqual(resp.status_code, 200)
                data = resp.json()
                self.assertEqual(
                    set(data.keys()),
                    {"user_id", "token", "access_token", "token_type", "expires_at"},
                )
                self.assertEqual(data["token_type"], "bearer")
                self.assertTrue(data["user_id"])
                self.assertTrue(data["token"])
                self.assertEqual(data["token"], data["access_token"])
                self.assertEqual(mock_db.add.call_count, 2)
                mock_db.commit.assert_called_once()
                mock_db.close.assert_called_once()

    def test_returned_token_authenticates_with_mcp_and_eval_script_compatibility(self):
        conn = engine.connect()
        tx = conn.begin()
        db = Session(bind=conn, join_transaction_mode="create_savepoint")
        proxy_db = _NonClosingSession(db)

        try:
            with (
                patch.dict(os.environ, {"APP_ENV": "development"}, clear=False) as env_patch,
                patch.object(eval_route, "SessionLocal", return_value=proxy_db),
                patch.object(mcp_server, "SessionLocal", return_value=proxy_db),
            ):
                env_patch.pop("ENABLE_EVAL_ENDPOINT", None)
                env_patch.pop("ENVIRONMENT", None)

                resp = self.client.post("/api/eval/token", json=self.payload)
                self.assertEqual(resp.status_code, 200)
                data = resp.json()
                self.assertEqual(data["token"], data["access_token"])

                # Authenticate directly through the MCP tool using `token`.
                cart = mcp_server.view_cart(access_token=data["token"])
                self.assertEqual(cart["items"], [])
                self.assertEqual(cart["total"], 0)
                self.assertEqual(cart["budget"], self.payload["budget"])

                # Verify existing eval script helper continues reading `access_token`.
                http_resp = MagicMock(status_code=200)
                http_resp.json.return_value = data
                http_resp.raise_for_status.return_value = None
                with patch.object(run_evals.requests, "post", return_value=http_resp):
                    token_data = run_evals.create_eval_user_http(
                        "http://127.0.0.1:8000",
                        self.payload,
                    )
                self.assertEqual(token_data["access_token"], data["token"])
                self.assertEqual(token_data["token"], data["access_token"])
                self.assertEqual(token_data["user_id"], data["user_id"])
        finally:
            db.close()
            tx.rollback()
            conn.close()

    def test_explicit_disable_refuses_access_and_creates_no_db_user(self):
        with (
            patch.dict(
                os.environ,
                {"APP_ENV": "development", "ENABLE_EVAL_ENDPOINT": "false"},
                clear=False,
            ),
            patch.object(
                eval_route,
                "SessionLocal",
                side_effect=AssertionError("DB must not be opened when disabled"),
            ),
        ):
            self.assertFalse(eval_route.is_eval_endpoint_enabled())
            resp = self.client.post("/api/eval/token", json=self.payload)

        self.assertEqual(resp.status_code, 404)
        self.assertEqual(resp.json()["detail"], "Evaluation endpoint is disabled.")

    def test_production_mode_disabled_by_default_and_even_with_override(self):
        for prod_env in ("production", "prod"):
            for explicit_val in (None, "false", "true", "1"):
                with self.subTest(app_env=prod_env, enable=explicit_val):
                    overrides = {"APP_ENV": prod_env}
                    with (
                        patch.dict(os.environ, overrides, clear=False) as env_patch,
                        patch.object(
                            eval_route,
                            "SessionLocal",
                            side_effect=AssertionError("DB must not be opened in production"),
                        ),
                    ):
                        env_patch.pop("ENVIRONMENT", None)
                        if explicit_val is None:
                            env_patch.pop("ENABLE_EVAL_ENDPOINT", None)
                        else:
                            env_patch["ENABLE_EVAL_ENDPOINT"] = explicit_val

                        self.assertFalse(eval_route.is_eval_endpoint_enabled())
                        resp = self.client.post("/api/eval/token", json=self.payload)

                    self.assertEqual(resp.status_code, 404)

    def test_staging_and_unknown_env_fail_closed_unless_explicitly_enabled(self):
        for env_name in ("staging", "custom_env"):
            with self.subTest(app_env=env_name, explicit=None):
                with (
                    patch.dict(os.environ, {"APP_ENV": env_name}, clear=False) as env_patch,
                    patch.object(
                        eval_route,
                        "SessionLocal",
                        side_effect=AssertionError("DB must not be opened when disabled"),
                    ),
                ):
                    env_patch.pop("ENABLE_EVAL_ENDPOINT", None)
                    env_patch.pop("ENVIRONMENT", None)
                    self.assertFalse(eval_route.is_eval_endpoint_enabled())
                    resp = self.client.post("/api/eval/token", json=self.payload)
                self.assertEqual(resp.status_code, 404)

        mock_db = MagicMock()
        with (
            patch.dict(
                os.environ,
                {"APP_ENV": "staging", "ENABLE_EVAL_ENDPOINT": "true"},
                clear=False,
            ),
            patch.object(eval_route, "SessionLocal", return_value=mock_db),
        ):
            self.assertTrue(eval_route.is_eval_endpoint_enabled())
            resp = self.client.post("/api/eval/token", json=self.payload)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(mock_db.add.call_count, 2)

    def test_unrecognized_enable_flag_fails_closed(self):
        with (
            patch.dict(
                os.environ,
                {"APP_ENV": "development", "ENABLE_EVAL_ENDPOINT": "maybe"},
                clear=False,
            ),
            patch.object(
                eval_route,
                "SessionLocal",
                side_effect=AssertionError("DB must not be opened on invalid flag"),
            ),
        ):
            self.assertFalse(eval_route.is_eval_endpoint_enabled())
            resp = self.client.post("/api/eval/token", json=self.payload)
        self.assertEqual(resp.status_code, 404)

    def test_environment_variable_alias_supported(self):
        with (
            patch.dict(os.environ, {"ENVIRONMENT": "production"}, clear=False) as env_patch,
            patch.object(
                eval_route,
                "SessionLocal",
                side_effect=AssertionError("DB must not be opened in production"),
            ),
        ):
            env_patch.pop("APP_ENV", None)
            env_patch.pop("ENABLE_EVAL_ENDPOINT", None)
            self.assertFalse(eval_route.is_eval_endpoint_enabled())
            resp = self.client.post("/api/eval/token", json=self.payload)
        self.assertEqual(resp.status_code, 404)


if __name__ == "__main__":
    unittest.main()
