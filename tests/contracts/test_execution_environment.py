"""Execution environments must not disguise simulated fills as broker fills."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from quant.execution.brokers import (
    CTPBroker,
    MockBroker,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    YishengBroker,
)


def _order() -> Order:
    return Order(
        symbol="600519",
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        quantity=100,
        price=100.0,
    )


def test_mock_broker_declares_paper_simulated_fills():
    broker = MockBroker()
    broker.connect()
    broker.set_market_price("600519", 100.0)

    report = broker.place_order(_order())

    assert broker.environment == "paper"
    assert broker.capability() == {
        "live_ready": False,
        "order_routing": "simulated",
        "fills": "simulated",
    }
    assert report.environment == "paper"
    assert report.capability == broker.capability()


@pytest.mark.parametrize("broker_type", [CTPBroker, YishengBroker])
def test_unimplemented_brokers_reject_instead_of_faking_fills(broker_type):
    broker = broker_type({"user_id": "test", "password": "test"})
    broker._connected = True
    broker._logged_in = True
    order = _order()

    report = broker.place_order(order)

    assert report.status == OrderStatus.REJECTED
    assert report.environment == "simulated"
    assert report.capability["live_ready"] is False
    assert report.capability["order_routing"] == "disabled"
    assert order.filled_qty == 0
    assert order.status == OrderStatus.REJECTED
    assert "not implemented" in report.message


fastapi = pytest.importorskip("fastapi", reason="execution HTTP contracts need fastapi")
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

BACKEND_ROOT = Path(__file__).resolve().parents[2] / "dashboard" / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.api.v1.endpoints import execution  # noqa: E402
from app.api.v1.endpoints.auth import get_current_active_user  # noqa: E402
from app.core.database import Base, get_db  # noqa: E402


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setenv("VIBE_AUDIT_DISABLED", "1")
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine, autoflush=False, autocommit=False)()

    def override_get_db():
        yield session

    app = FastAPI()
    app.include_router(execution.router, prefix="/api/v1/execution")
    app.dependency_overrides[get_current_active_user] = lambda: object()
    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    session.close()
    engine.dispose()


def test_execute_requires_explicit_price_and_declares_paper_environment(client):
    body = {
        "algorithm": "pov",
        "symbol": "600519",
        "side": "buy",
        "total_quantity": 1000,
    }
    assert client.post("/api/v1/execution/execute", json=body).status_code == 422

    response = client.post(
        "/api/v1/execution/execute", json={**body, "simulated_price": 123.45}
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["environment"] == "paper"
    assert payload["capability"]["order_routing"] == "simulated"
    assert payload["capability"]["live_ready"] is False
    assert payload["metadata"]["arrival_price"] == pytest.approx(123.45)
    assert payload["tca"]["arrival_price"] == pytest.approx(123.45)


def test_smart_order_uses_request_order_and_explicit_price(client):
    response = client.post(
        "/api/v1/execution/smart-order",
        params={
            "symbol": "000001",
            "side": "sell",
            "quantity": 200,
            "urgency": 0.1,
            "simulated_price": 88.5,
        },
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["environment"] == "paper"
    assert payload["capability"]["order_routing"] == "simulated"
    assert payload["result"]["symbol"] == "000001"
    assert payload["result"]["side"] == "sell"
    assert payload["result"]["target_quantity"] == pytest.approx(200)
    assert payload["result"]["filled_quantity"] == pytest.approx(200)
    assert payload["result"]["avg_price"] == pytest.approx(88.45575)


def test_broker_endpoint_exposes_disabled_live_capabilities(client):
    response = client.get("/api/v1/execution/brokers")

    assert response.status_code == 200
    capabilities = {item["broker"]: item for item in response.json()}
    assert capabilities["mock"]["environment"] == "paper"
    assert capabilities["mock"]["capability"]["order_routing"] == "simulated"
    assert capabilities["ctp"]["capability"]["live_ready"] is False
    assert capabilities["ctp"]["capability"]["order_routing"] == "disabled"
    assert capabilities["yisheng"]["capability"]["order_routing"] == "disabled"
    assert capabilities["commission_bao"]["environment"] == "live"
    assert capabilities["commission_bao"]["capability"]["order_routing"] == "disabled"
