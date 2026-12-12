"""WebSocket gateway test: bus events reach topic subscribers."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi", reason="dashboard tests need fastapi")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

BACKEND_ROOT = Path(__file__).resolve().parents[3] / "dashboard" / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.realtime import bus, create_realtime_router  # noqa: E402

from quant.services.realtime import EventTopics  # noqa: E402


def test_websocket_replays_and_streams_fill_events():
    app = FastAPI()
    app.include_router(create_realtime_router(), prefix="/api/v1/realtime")

    marker = "ws-fill-marker"
    bus.publish(
        EventTopics.FILL,
        {"order_id": marker, "symbol": "600519", "quantity": 10.0, "price": 100.0},
    )

    with TestClient(app) as client:
        with client.websocket_connect("/api/v1/realtime/ws/fill") as ws:
            found = None
            for _ in range(25):  # history replay is capped at 20 events
                frame = ws.receive_json()
                if frame["payload"].get("order_id") == marker:
                    found = frame
                    break

    assert found is not None
    assert found["topic"] == "fill"
    assert found["payload"]["symbol"] == "600519"
    assert "timestamp" in found
