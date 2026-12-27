import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.database.connection import engine
from app.main import app
from app import mcp_server
from app.models import (
    AuthToken,
    CartItem,
    Dish,
    FoodOrder,
    OrderItem,
    OrderPreview,
    Restaurant,
    User,
)
from app.routes.auth import get_current_user
from app.routes.orders import get_db as orders_get_db
from app.services.security import create_bearer_token, hash_password


class _NonClosingSession:
    """Delegate to a savepoint-scoped SQLAlchemy session without closing it."""

    def __init__(self, session: Session):
        self._session = session

    def close(self):
        pass

    def __getattr__(self, name):
        return getattr(self._session, name)


class TestCartSnapshotCompatibility(unittest.TestCase):
    def setUp(self):
        self.conn = engine.connect()
        self.tx = self.conn.begin()
        self.db = Session(bind=self.conn, join_transaction_mode="create_savepoint")
        self.proxy_db = _NonClosingSession(self.db)

        # Pick an existing open restaurant and a veg dish from it (prefer R001 / D0001).
        self.dish = (
            self.db.query(Dish)
            .join(Restaurant, Dish.restaurant_id == Restaurant.id)
            .filter(
                Restaurant.is_open == True,
                Dish.id == "D0001",
            )
            .first()
        )
        if not self.dish:
            self.dish = (
                self.db.query(Dish)
                .join(Restaurant, Dish.restaurant_id == Restaurant.id)
                .filter(
                    Restaurant.is_open == True,
                    Dish.veg_type == "veg",
                )
                .first()
            )
        self.assertIsNotNone(self.dish, "Need an open restaurant dish to run tests")
        self.restaurant = self.db.query(Restaurant).filter(
            Restaurant.id == self.dish.restaurant_id
        ).first()

        # Temporary user with high budget and no allergens so standard dish passes guardrails.
        self.user_id = str(uuid4())
        self.user = User(
            id=self.user_id,
            name="Snapshot Test User",
            email=f"snapshot-test-{self.user_id}@twiggy.local",
            password_hash=hash_password("TestPass123!"),
            city="Bengaluru",
            address=None,
            diet="nonveg",
            allergens=[],
            budget=10000,
        )
        self.db.add(self.user)
        self.db.flush()

        self.token, token_hash, expires_at = create_bearer_token()
        self.auth_token = AuthToken(
            user_id=self.user_id,
            token_hash=token_hash,
            expires_at=expires_at,
            revoked=False,
        )
        self.db.add(self.auth_token)
        self.db.flush()

        # Override FastAPI dependencies and MCP SessionLocal to share the rolled-back tx.
        def _override_get_db():
            yield self.proxy_db

        app.dependency_overrides[orders_get_db] = _override_get_db
        app.dependency_overrides[get_current_user] = lambda: self.user
        self.mcp_patch = patch.object(
            mcp_server, "SessionLocal", return_value=self.proxy_db
        )
        self.mcp_patch.start()
        self.client = TestClient(app)

    def tearDown(self):
        self.mcp_patch.stop()
        app.dependency_overrides.clear()
        self.db.close()
        self.tx.rollback()
        self.conn.close()

    def _add_cart_item(self, dish_id=None, quantity=1):
        item = CartItem(
            user_id=self.user_id,
            dish_id=dish_id or self.dish.id,
            quantity=quantity,
        )
        self.db.add(item)
        self.db.flush()
        return item

    def _assert_canonical_snapshot(self, snapshot, quantity=1):
        self.assertIsInstance(snapshot, dict)
        self.assertEqual(
            set(snapshot.keys()),
            {"restaurant_id", "restaurant_name", "items", "total"},
        )
        self.assertEqual(snapshot["restaurant_id"], self.restaurant.id)
        self.assertEqual(snapshot["restaurant_name"], self.restaurant.name)
        expected_total = self.dish.price * quantity
        self.assertEqual(snapshot["total"], expected_total)
        self.assertEqual(len(snapshot["items"]), 1)
        self.assertEqual(
            snapshot["items"][0],
            {
                "dish_id": self.dish.id,
                "dish_name": self.dish.name,
                "quantity": quantity,
                "unit_price": self.dish.price,
                "subtotal": expected_total,
            },
        )

    def test_rest_preview_and_mcp_preview_produce_identical_snapshot(self):
        self._add_cart_item(quantity=1)

        rest_resp = self.client.post("/api/orders/preview")
        self.assertEqual(rest_resp.status_code, 200)
        rest_confirmation_id = rest_resp.json()["confirmation_id"]

        mcp_resp = mcp_server.preview_order(access_token=self.token)
        mcp_confirmation_id = mcp_resp["confirmation_id"]

        rest_preview = self.db.query(OrderPreview).filter(
            OrderPreview.confirmation_id == rest_confirmation_id
        ).first()
        mcp_preview = self.db.query(OrderPreview).filter(
            OrderPreview.confirmation_id == mcp_confirmation_id
        ).first()

        self._assert_canonical_snapshot(rest_preview.cart_snapshot, quantity=1)
        self._assert_canonical_snapshot(mcp_preview.cart_snapshot, quantity=1)
        self.assertEqual(rest_preview.cart_snapshot, mcp_preview.cart_snapshot)

    def test_rest_preview_to_mcp_place_order(self):
        self._add_cart_item(quantity=1)

        preview_resp = self.client.post("/api/orders/preview")
        self.assertEqual(preview_resp.status_code, 200)
        confirmation_id = preview_resp.json()["confirmation_id"]

        place_resp = mcp_server.place_order(
            access_token=self.token,
            confirmation_id=confirmation_id,
            confirm_order=True,
        )
        self.assertEqual(place_resp["status"], "PLACED")
        self.assertEqual(place_resp["total"], self.dish.price)

        order = self.db.query(FoodOrder).filter(
            FoodOrder.id == place_resp["order_id"]
        ).first()
        self.assertIsNotNone(order)
        self.assertEqual(order.user_id, self.user_id)
        order_items = self.db.query(OrderItem).filter(
            OrderItem.order_id == order.id
        ).all()
        self.assertEqual(len(order_items), 1)
        self.assertEqual(order_items[0].dish_id, self.dish.id)

        preview = self.db.query(OrderPreview).filter(
            OrderPreview.confirmation_id == confirmation_id
        ).first()
        self.assertEqual(preview.used, 1)
        remaining_cart = self.db.query(CartItem).filter(
            CartItem.user_id == self.user_id
        ).count()
        self.assertEqual(remaining_cart, 0)

    def test_mcp_preview_to_rest_place_order(self):
        self._add_cart_item(quantity=1)

        preview_resp = mcp_server.preview_order(access_token=self.token)
        confirmation_id = preview_resp["confirmation_id"]

        place_resp = self.client.post(
            "/api/orders/place",
            params={"confirmation_id": confirmation_id},
        )
        self.assertEqual(place_resp.status_code, 200)
        body = place_resp.json()
        self.assertEqual(body["status"], "PLACED")
        self.assertEqual(body["total"], self.dish.price)

        order = self.db.query(FoodOrder).filter(
            FoodOrder.id == body["order_id"]
        ).first()
        self.assertIsNotNone(order)
        self.assertEqual(order.user_id, self.user_id)
        order_items = self.db.query(OrderItem).filter(
            OrderItem.order_id == order.id
        ).all()
        self.assertEqual(len(order_items), 1)
        self.assertEqual(order_items[0].dish_id, self.dish.id)

        preview = self.db.query(OrderPreview).filter(
            OrderPreview.confirmation_id == confirmation_id
        ).first()
        self.assertEqual(preview.used, 1)
        remaining_cart = self.db.query(CartItem).filter(
            CartItem.user_id == self.user_id
        ).count()
        self.assertEqual(remaining_cart, 0)

    def test_invalid_confirmation_id_rejected(self):
        self._add_cart_item(quantity=1)

        rest_resp = self.client.post(
            "/api/orders/place",
            params={"confirmation_id": "non-existent-confirmation-id"},
        )
        self.assertEqual(rest_resp.status_code, 404)

        with self.assertRaisesRegex(ValueError, "Invalid order confirmation ID"):
            mcp_server.place_order(
                access_token=self.token,
                confirmation_id="non-existent-confirmation-id",
                confirm_order=True,
            )

    def test_expired_confirmation_id_rejected(self):
        self._add_cart_item(quantity=1)

        # REST preview -> expire -> MCP place
        rest_conf = self.client.post("/api/orders/preview").json()["confirmation_id"]
        rest_preview = self.db.query(OrderPreview).filter(
            OrderPreview.confirmation_id == rest_conf
        ).first()
        rest_preview.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        self.db.flush()

        with self.assertRaisesRegex(ValueError, "expired"):
            mcp_server.place_order(
                access_token=self.token,
                confirmation_id=rest_conf,
                confirm_order=True,
            )

        # MCP preview -> expire -> REST place
        mcp_conf = mcp_server.preview_order(access_token=self.token)["confirmation_id"]
        mcp_preview = self.db.query(OrderPreview).filter(
            OrderPreview.confirmation_id == mcp_conf
        ).first()
        mcp_preview.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        self.db.flush()

        rest_place = self.client.post(
            "/api/orders/place",
            params={"confirmation_id": mcp_conf},
        )
        self.assertEqual(rest_place.status_code, 400)
        self.assertIn("expired", rest_place.json()["detail"].lower())

    def test_reusing_used_confirmation_id_rejected(self):
        self._add_cart_item(quantity=1)

        # REST preview -> MCP place -> retry on both REST and MCP
        confirmation_id = self.client.post("/api/orders/preview").json()["confirmation_id"]
        mcp_server.place_order(
            access_token=self.token,
            confirmation_id=confirmation_id,
            confirm_order=True,
        )

        # Re-add item so cart isn't empty; reuse must still fail on preview.used check.
        self._add_cart_item(quantity=1)

        rest_retry = self.client.post(
            "/api/orders/place",
            params={"confirmation_id": confirmation_id},
        )
        self.assertEqual(rest_retry.status_code, 400)
        self.assertIn("already been used", rest_retry.json()["detail"])

        with self.assertRaisesRegex(ValueError, "already been used"):
            mcp_server.place_order(
                access_token=self.token,
                confirmation_id=confirmation_id,
                confirm_order=True,
            )

    def test_cart_modified_after_preview_rejected(self):
        item = self._add_cart_item(quantity=1)

        rest_conf = self.client.post("/api/orders/preview").json()["confirmation_id"]
        mcp_conf = mcp_server.preview_order(access_token=self.token)["confirmation_id"]

        # Modify cart quantity after preview and commit to the outer test tx
        # so the failed MCP call's savepoint rollback doesn't undo the change.
        item.quantity = 2
        self.db.commit()

        with self.assertRaisesRegex(ValueError, "cart has changed"):
            mcp_server.place_order(
                access_token=self.token,
                confirmation_id=rest_conf,
                confirm_order=True,
            )

        rest_place = self.client.post(
            "/api/orders/place",
            params={"confirmation_id": mcp_conf},
        )
        self.assertEqual(rest_place.status_code, 409)
        self.assertIn("Cart changed", rest_place.json()["detail"])

    def test_high_value_order_requires_extra_confirmation_cross_interface(self):
        # Compute quantity so total > 2000 INR.
        qty = (2000 // self.dish.price) + 1
        self._add_cart_item(quantity=qty)

        rest_conf = self.client.post("/api/orders/preview").json()["confirmation_id"]
        with self.assertRaisesRegex(ValueError, "2000"):
            mcp_server.place_order(
                access_token=self.token,
                confirmation_id=rest_conf,
                confirm_order=True,
                confirm_high_value=False,
            )

        mcp_conf = mcp_server.preview_order(access_token=self.token)["confirmation_id"]
        rest_place = self.client.post(
            "/api/orders/place",
            params={"confirmation_id": mcp_conf, "confirm_high_value": False},
        )
        self.assertEqual(rest_place.status_code, 409)
        self.assertIn("2,000", rest_place.json()["detail"])

        # Succeeds once explicit high-value confirmation is supplied.
        rest_place_ok = self.client.post(
            "/api/orders/place",
            params={"confirmation_id": mcp_conf, "confirm_high_value": True},
        )
        self.assertEqual(rest_place_ok.status_code, 200)
        self.assertEqual(rest_place_ok.json()["status"], "PLACED")

    def test_legacy_list_snapshot_safely_rejected(self):
        self._add_cart_item(quantity=1)
        legacy_conf = str(uuid4())
        legacy_preview = OrderPreview(
            user_id=self.user_id,
            confirmation_id=legacy_conf,
            restaurant_id=self.restaurant.id,
            cart_snapshot=[
                {
                    "dish_id": self.dish.id,
                    "dish_name": self.dish.name,
                    "quantity": 1,
                    "unit_price": self.dish.price,
                    "subtotal": self.dish.price,
                }
            ],
            total=self.dish.price,
            expires_at=datetime.now(timezone.utc) + timedelta(minutes=10),
            used=0,
        )
        self.db.add(legacy_preview)
        self.db.flush()

        rest_place = self.client.post(
            "/api/orders/place",
            params={"confirmation_id": legacy_conf},
        )
        self.assertEqual(rest_place.status_code, 409)

        with self.assertRaisesRegex(ValueError, "cart has changed"):
            mcp_server.place_order(
                access_token=self.token,
                confirmation_id=legacy_conf,
                confirm_order=True,
            )


if __name__ == "__main__":
    unittest.main()
