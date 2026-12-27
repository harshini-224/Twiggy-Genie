import os
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app import mcp_server
from app.database.connection import engine
from app.main import app
from app.models import AuthToken, CartItem, Dish, User
from app.routes import auth as auth_route
from app.services.security import hash_password, hash_token


class _NonClosingSession:
    def __init__(self, session: Session):
        self._session = session

    def close(self):
        pass

    def __getattr__(self, name):
        return getattr(self._session, name)


class TestDemoAuthentication(unittest.TestCase):
    def setUp(self):
        self.conn = engine.connect()
        self.tx = self.conn.begin()
        self.db = Session(bind=self.conn, join_transaction_mode="create_savepoint")
        self.proxy_db = _NonClosingSession(self.db)
        self.env_patch = patch.dict(os.environ, {"DEMO_LOGIN_ENABLED": "true"})
        self.env_patch.start()
        self.session_patch = patch.object(auth_route, "SessionLocal", return_value=self.proxy_db)
        self.session_patch.start()
        self.mcp_patch = patch.object(mcp_server, "SessionLocal", return_value=self.proxy_db)
        self.mcp_patch.start()
        with auth_route._demo_login_lock:
            auth_route._demo_login_attempts.clear()
        app.dependency_overrides.clear()
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()
        with auth_route._demo_login_lock:
            auth_route._demo_login_attempts.clear()
        self.mcp_patch.stop()
        self.session_patch.stop()
        self.env_patch.stop()
        self.db.close()
        self.tx.rollback()
        self.conn.close()

    def _demo_login(self):
        return self.client.post("/api/auth/demo")

    def test_demo_login_issues_existing_bearer_token_and_profile(self):
        response = self._demo_login()
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["token_type"], "bearer")
        self.assertTrue(data["access_token"])

        user = self.db.query(User).filter(User.id == data["user_id"]).one()
        self.assertEqual(user.city, "Hyderabad")
        self.assertEqual(user.diet, "veg")
        self.assertEqual(user.allergens, ["peanut"])
        self.assertEqual(user.budget, 500)
        token_record = self.db.query(AuthToken).filter(AuthToken.user_id == user.id).one()
        self.assertEqual(token_record.token_hash, hash_token(data["access_token"]))
        self.assertNotEqual(token_record.token_hash, data["access_token"])

        profile = self.client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {data['access_token']}"},
        )
        self.assertEqual(profile.status_code, 200)
        self.assertEqual(profile.json()["user_id"], user.id)

    def test_demo_login_is_disabled_by_default_or_invalid_flag(self):
        with patch.dict(os.environ, {}, clear=True):
            response = self._demo_login()
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "Demo login is disabled.")

        with patch.dict(os.environ, {"DEMO_LOGIN_ENABLED": "tru"}, clear=True):
            response = self._demo_login()
        self.assertEqual(response.status_code, 404)

    def test_invalid_method_is_rejected(self):
        response = self.client.get("/api/auth/demo")
        # The root MCP mount returns 404 for methods not registered by the API router.
        self.assertEqual(response.status_code, 404)
        self.assertNotIn("access_token", response.text)

    def test_demo_users_have_isolated_carts_and_authenticated_identity(self):
        first = self._demo_login().json()
        second = self._demo_login().json()
        self.assertNotEqual(first["user_id"], second["user_id"])

        first_profile = self.client.get(
            "/api/auth/me", headers={"Authorization": f"Bearer {first['access_token']}"}
        )
        second_profile = self.client.get(
            "/api/auth/me", headers={"Authorization": f"Bearer {second['access_token']}"}
        )
        self.assertEqual(first_profile.json()["user_id"], first["user_id"])
        self.assertEqual(second_profile.json()["user_id"], second["user_id"])

        dish = self.db.query(Dish).first()
        self.assertIsNotNone(dish, "The test database needs a dish to verify cart isolation")
        self.db.add(CartItem(user_id=first["user_id"], dish_id=dish.id, quantity=1))
        self.db.flush()

        first_cart = mcp_server.view_cart(access_token=first["access_token"])
        second_cart = mcp_server.view_cart(access_token=second["access_token"])
        self.assertEqual(len(first_cart["items"]), 1)
        self.assertEqual(second_cart["items"], [])

    def test_demo_login_rate_limit_blocks_sixth_request_per_minute(self):
        for _ in range(auth_route._DEMO_LOGIN_MAX_REQUESTS):
            self.assertEqual(self._demo_login().status_code, 200)
        response = self._demo_login()
        self.assertEqual(response.status_code, 429)
        self.assertIn("Retry-After", response.headers)

    def test_existing_password_login_and_bearer_authentication_still_work(self):
        user_id = str(uuid4())
        user = User(
            id=user_id,
            name="Existing Auth User",
            email=f"existing-auth-{user_id}@twiggy.local",
            password_hash=hash_password("ValidPass123!"),
            city="Pune",
            address=None,
            diet="veg",
            allergens=[],
            budget=700,
        )
        self.db.add(user)
        self.db.flush()

        response = self.client.post(
            "/api/auth/login",
            json={"email": user.email, "password": "ValidPass123!"},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        profile = self.client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {data['access_token']}"},
        )
        self.assertEqual(profile.status_code, 200)
        self.assertEqual(profile.json()["user_id"], user_id)


if __name__ == "__main__":
    unittest.main()
