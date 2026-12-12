"""GET /factors/clusters serves the persisted semantic cluster report."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi", reason="dashboard tests need fastapi")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

BACKEND_ROOT = Path(__file__).resolve().parents[3] / "dashboard" / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.api.v1.endpoints import factors  # noqa: E402
from app.api.v1.endpoints.auth import get_current_active_user  # noqa: E402
from app.core.database import Base, get_db  # noqa: E402
from app.models.factor import Factor  # noqa: E402


@pytest.fixture()
def cluster_root(monkeypatch):
    root = Path(__file__).resolve().parent / "_factor_cluster_tmp"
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


def test_clusters_endpoint_empty_when_report_missing(cluster_root):
    with _client() as client:
        response = client.get("/api/v1/factors/clusters")
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["clusters"] == []
    assert payload["generated_at"] is None


def test_clusters_endpoint_returns_report(cluster_root):
    (cluster_root / "clusters.json").write_text(
        json.dumps(
            {
                "generated_at": "2026-11-07T10:00:00",
                "source": "llm",
                "clusters": [
                    {
                        "cluster_id": 0,
                        "name": "波动率",
                        "explanation": "滚动标准差主导",
                        "size": 2,
                        "representative": "ts_std(close, 20)",
                        "members": ["ts_std(close, 20)"],
                        "source": "llm",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with _client() as client:
        response = client.get("/api/v1/factors/clusters")
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["source"] == "llm"
    assert payload["generated_at"] == "2026-11-07T10:00:00"
    assert payload["clusters"][0]["name"] == "波动率"


def _write_report(root: Path, member: str, name: str) -> None:
    (root / "clusters.json").write_text(
        json.dumps(
            {
                "generated_at": "2026-11-07T10:00:00",
                "source": "heuristic",
                "clusters": [
                    {
                        "cluster_id": 0,
                        "name": name,
                        "explanation": "test cluster",
                        "size": 1,
                        "representative": member,
                        "members": [member],
                        "source": "heuristic",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


@pytest.fixture()
def db_client(cluster_root):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    db = TestingSession()
    db.add_all(
        [
            Factor(
                factor_id="generated/trend_a",
                name="趋势A",
                category="momentum",
                formula="ts_mean(close, 5)",
                params=json.dumps({"owner": "test"}, ensure_ascii=False),
            ),
            Factor(
                factor_id="generated/other_b",
                name="其他B",
                category="volatility",
                formula="ts_std(close, 20)",
            ),
        ]
    )
    db.commit()

    def override_get_db():
        yield db

    app = FastAPI()
    app.include_router(factors.router, prefix="/api/v1/factors")
    app.dependency_overrides[get_current_active_user] = lambda: object()
    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as client:
        yield client, db

    db.close()
    engine.dispose()


def test_sync_writes_cluster_into_factor_params(db_client, cluster_root):
    client, db = db_client
    _write_report(cluster_root, "ts_mean(close, 5)", "趋势动量")

    response = client.post("/api/v1/factors/clusters/sync")
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["updated"] == 1
    assert payload["factor_ids"] == ["generated/trend_a"]

    listed = client.get("/api/v1/factors/").json()
    by_id = {row["factor_id"]: row for row in listed}
    assert by_id["generated/trend_a"]["cluster"]["name"] == "趋势动量"
    assert by_id["generated/other_b"]["cluster"] is None

    # unrelated params content survives the sync
    stored = db.query(Factor).filter(Factor.factor_id == "generated/trend_a").one()
    assert json.loads(stored.params)["owner"] == "test"


def test_sync_is_authoritative_and_clears_stale_clusters(db_client, cluster_root):
    client, _ = db_client
    _write_report(cluster_root, "ts_mean(close, 5)", "趋势动量")
    assert client.post("/api/v1/factors/clusters/sync").json()["updated"] == 1

    # move the cluster to the other factor: the first must lose its label
    _write_report(cluster_root, "ts_std(close, 20)", "波动率")
    second = client.post("/api/v1/factors/clusters/sync").json()
    assert second["updated"] == 1
    assert second["cleared"] == 1

    listed = client.get("/api/v1/factors/").json()
    by_id = {row["factor_id"]: row for row in listed}
    assert by_id["generated/trend_a"]["cluster"] is None
    assert by_id["generated/other_b"]["cluster"]["name"] == "波动率"


def test_sync_without_report_is_noop(db_client):
    client, _ = db_client
    response = client.post("/api/v1/factors/clusters/sync")
    assert response.status_code == 200
    payload = response.json()
    assert payload["updated"] == 0
    assert payload["clusters"] == 0
