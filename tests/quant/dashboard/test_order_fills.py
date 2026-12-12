"""Contract tests for per-fill order execution and realtime publishing."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi", reason="dashboard tests need fastapi")
pytest.importorskip("sqlalchemy", reason="dashboard tests need sqlalchemy")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

BACKEND_ROOT = Path(__file__).resolve().parents[3] / "dashboard" / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.api.v1.endpoints import orders  # noqa: E402
from app.api.v1.endpoints.auth import get_current_active_user  # noqa: E402
from app.core.database import Base, get_db  # noqa: E402
from app.models.account import Account  # noqa: E402
from app.models.order import Order  # noqa: E402
from app.models.user import User, UserRole  # noqa: E402


@pytest.fixture()
def order_env(monkeypatch):
    # Keep the hash-chained audit log out of the repo during unrelated tests.
    monkeypatch.setenv("VIBE_AUDIT_DISABLED", "1")
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    db = TestingSession()

    user = User(
        username="fill-tester",
        email="fill@example.com",
        hashed_password="x",
        role=UserRole.TRADER,
        is_active=True,
    )
    db.add(user)
    db.flush()
    account = Account(
        name="Paper",
        broker="mock",
        owner_id=user.id,
        is_default=True,
    )
    db.add(account)
    db.flush()
    order = Order(
        account_id=account.id,
        symbol="600519",
        side="buy",
        order_type="limit",
        quantity=200,
        price=1500.0,
        status="submitted",
    )
    db.add(order)
    db.commit()
    db.refresh(order)

    def override_get_db():
        yield db

    app = FastAPI()
    app.include_router(orders.router, prefix="/api/v1/orders")
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_active_user] = lambda: user

    with TestClient(app) as client:
        yield {"client": client, "order_id": order.id}

    db.close()
    engine.dispose()


def test_partial_then_full_fill_updates_order(order_env):
    client = order_env["client"]
    order_id = order_env["order_id"]

    first = client.post(
        f"/api/v1/orders/{order_id}/fill",
        json={"quantity": 80, "price": 1500.0, "commission": 12.0},
    )
    assert first.status_code == 200, first.text

    listed = client.get(f"/api/v1/orders/{order_id}")
    assert listed.status_code == 200, listed.text
    partial = listed.json()
    assert partial["status"] == "partial"
    assert partial["filled_qty"] == pytest.approx(80.0)
    assert partial["avg_fill_price"] == pytest.approx(1500.0)

    second = client.post(
        f"/api/v1/orders/{order_id}/fill",
        json={"quantity": 120, "price": 1520.0},
    )
    assert second.status_code == 200, second.text

    filled = client.get(f"/api/v1/orders/{order_id}").json()
    assert filled["status"] == "filled"
    assert filled["filled_qty"] == pytest.approx(200.0)
    # (80 * 1500 + 120 * 1520) / 200
    assert filled["avg_fill_price"] == pytest.approx(1512.0)
    assert filled["filled_at"]

    fills = client.get(f"/api/v1/orders/{order_id}/fills").json()
    assert [f["quantity"] for f in fills] == [80.0, 120.0]


def test_overfill_is_rejected(order_env):
    response = order_env["client"].post(
        f"/api/v1/orders/{order_env['order_id']}/fill",
        json={"quantity": 300, "price": 1500.0},
    )
    assert response.status_code == 400
    assert "exceeds remaining" in response.json()["detail"]


def test_filled_order_rejects_more_fills(order_env):
    client = order_env["client"]
    order_id = order_env["order_id"]
    assert client.post(
        f"/api/v1/orders/{order_id}/fill", json={"quantity": 200, "price": 1500.0}
    ).status_code == 200

    response = client.post(
        f"/api/v1/orders/{order_id}/fill", json={"quantity": 1, "price": 1500.0}
    )
    assert response.status_code == 400
    assert "not open for fills" in response.json()["detail"]


def test_fills_are_published_to_realtime_bus(order_env):
    from app.realtime import bus

    from quant.services.realtime import EventTopics

    client = order_env["client"]
    order_id = order_env["order_id"]
    assert client.post(
        f"/api/v1/orders/{order_id}/fill",
        json={
            "quantity": 50,
            "price": 1499.0,
            "commission": 5.0,
            "broker_fill_id": "test-realtime-fill-1",
        },
    ).status_code == 200

    fills = [
        e for e in bus.history(EventTopics.FILL, limit=50)
        if e.payload.get("broker_fill_id") == "test-realtime-fill-1"
    ]
    assert len(fills) == 1
    payload = fills[0].payload
    assert payload["symbol"] == "600519"
    assert payload["side"] == "buy"
    assert payload["quantity"] == pytest.approx(50.0)
    assert payload["price"] == pytest.approx(1499.0)
    assert payload["filled_qty"] == pytest.approx(50.0)
    assert payload["order_status"] == "partial"

    order_events = [
        e for e in bus.history(EventTopics.ORDER, limit=50)
        if e.payload.get("order_id") == str(order_id)
    ]
    assert order_events
    assert order_events[-1].payload["filled_qty"] == pytest.approx(50.0)


def test_fill_appends_to_the_hash_chained_audit_log(order_env, monkeypatch):
    """Plan 7.3 / 3.5 F4: live fills must grow the tamper-evident chain."""
    from quant.ledger.audit import AuditLog, verify_chain

    client = order_env["client"]
    order_id = order_env["order_id"]
    work = Path(__file__).resolve().parent / "_order_audit_tmp"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        audit_path = work / "audit.jsonl"
        monkeypatch.setenv("VIBE_AUDIT_DISABLED", "0")
        monkeypatch.setenv("VIBE_AUDIT_LOG", str(audit_path))

        response = client.post(
            f"/api/v1/orders/{order_id}/fill",
            json={"quantity": 40, "price": 1500.0, "commission": 6.0},
        )
        assert response.status_code == 200, response.text

        entries = AuditLog(audit_path).entries()
        assert len(entries) == 1
        assert entries[0].action == "fill"
        assert entries[0].subject == "600519"
        assert entries[0].payload["quantity"] == pytest.approx(40.0)
        assert verify_chain(entries) == []
    finally:
        shutil.rmtree(work, ignore_errors=True)
