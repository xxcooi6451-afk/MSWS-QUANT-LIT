"""GET /factors/attribution serves the persisted ML attribution report."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi", reason="dashboard tests need fastapi")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

BACKEND_ROOT = Path(__file__).resolve().parents[3] / "dashboard" / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.api.v1.endpoints import factors  # noqa: E402
from app.api.v1.endpoints.auth import get_current_active_user  # noqa: E402


@pytest.fixture()
def report_root(monkeypatch):
    root = Path(__file__).resolve().parent / "_factor_attribution_tmp"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    monkeypatch.setenv("QUANT_FACTOR_ROOT", str(root))
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(factors.router, prefix="/api/v1/factors")
    app.dependency_overrides[get_current_active_user] = lambda: object()
    return TestClient(app)


def test_attribution_endpoint_empty_when_missing(report_root):
    with _client() as client:
        response = client.get("/api/v1/factors/attribution")
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["items"] == []
    assert payload["method"] is None


def test_attribution_endpoint_returns_report(report_root):
    (report_root / "attribution.json").write_text(
        json.dumps(
            {
                "generated_at": "2026-11-08T09:00:00",
                "method": "permutation",
                "n_samples": 400,
                "n_features": 3,
                "score": 0.81,
                "items": [
                    {"feature": "mom_20", "importance": 0.42, "std": 0.01},
                    {"feature": "vol_20", "importance": 0.11, "std": 0.02},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with _client() as client:
        response = client.get("/api/v1/factors/attribution")
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["method"] == "permutation"
    assert payload["items"][0]["feature"] == "mom_20"


def test_attribution_endpoint_survives_corrupt_report(report_root):
    (report_root / "attribution.json").write_text("{broken", encoding="utf-8")
    with _client() as client:
        response = client.get("/api/v1/factors/attribution")
    assert response.status_code == 200
    assert response.json()["items"] == []
