"""Execution endpoint TCA block + persisted TCA summary (plan 6.2)."""
from __future__ import annotations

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

from app.api.v1.endpoints import execution  # noqa: E402
from app.api.v1.endpoints.auth import get_current_active_user  # noqa: E402
from app.core.database import Base, get_db  # noqa: E402
from app.models.execution_tca import ExecutionTCARecord  # noqa: E402


@pytest.fixture()
def exec_env(monkeypatch):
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

    def override_get_db():
        yield db

    app = FastAPI()
    app.include_router(execution.router, prefix="/api/v1/execution")
    app.dependency_overrides[get_current_active_user] = lambda: object()
    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as client:
        yield client, db

    db.close()
    engine.dispose()


def _execute(client: TestClient, *, symbol: str = "600519", quantity: float = 1000.0):
    return client.post(
        "/api/v1/execution/execute",
        json={
            "algorithm": "pov",
            "symbol": symbol,
            "side": "buy",
            "total_quantity": quantity,
            "simulated_price": 150.0,
        },
    )


def test_execute_returns_tca_block_and_persists_record(exec_env):
    client, db = exec_env
    response = _execute(client)
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["filled_quantity"] > 0
    assert payload["algorithm"] == "pov"

    tca = payload["tca"]
    assert isinstance(tca, dict)
    assert tca["symbol"] == "600519"
    assert tca["side"] == "buy"
    assert tca["target_quantity"] == pytest.approx(1000.0)
    assert 0.0 < tca["fill_rate"] <= 1.0
    assert tca["implementation_shortfall_bps"] > 0
    assert tca["arrival_price"] == pytest.approx(150.0)
    assert any("聚合" in note for note in tca["notes"])

    stored = db.query(ExecutionTCARecord).all()
    assert len(stored) == 1
    assert stored[0].symbol == "600519"
    assert stored[0].algorithm == "pov"
    assert stored[0].implementation_shortfall_bps == pytest.approx(
        tca["implementation_shortfall_bps"]
    )


def test_execute_still_succeeds_when_tca_unavailable(exec_env):
    client, db = exec_env
    response = _execute(client, quantity=0.0)
    assert response.status_code == 200, response.text
    assert response.json()["tca"] is None
    assert db.query(ExecutionTCARecord).count() == 0


def test_tca_summary_aggregates_recent_executions(exec_env):
    client, _ = exec_env
    assert _execute(client, symbol="600519", quantity=1000.0).status_code == 200
    assert _execute(client, symbol="000001", quantity=2000.0).status_code == 200

    response = client.get("/api/v1/execution/tca/summary", params={"days": 7})
    assert response.status_code == 200, response.text
    summary = response.json()
    assert summary["count"] == 2
    assert summary["window_days"] == 7
    assert summary["implementation_shortfall_bps"] > 0
    assert 0.0 < summary["fill_rate"] <= 1.0
    assert summary["incomplete_count"] >= 0
    assert len(summary["by_algorithm"]) == 1
    assert summary["by_algorithm"][0]["algorithm"] == "pov"
    assert len(summary["recent"]) == 2
    assert {item["symbol"] for item in summary["recent"]} == {"600519", "000001"}


def test_tca_summary_filters_by_symbol(exec_env):
    client, _ = exec_env
    _execute(client, symbol="600519")
    _execute(client, symbol="000001")

    filtered = client.get(
        "/api/v1/execution/tca/summary", params={"symbol": "600519"}
    ).json()
    assert filtered["count"] == 1
    assert filtered["recent"][0]["symbol"] == "600519"


def test_tca_summary_empty_when_no_records(exec_env):
    client, _ = exec_env
    summary = client.get("/api/v1/execution/tca/summary").json()
    assert summary["count"] == 0
    assert summary["by_algorithm"] == []
    assert summary["daily"] == []
    assert summary["recent"] == []
    assert summary["implementation_shortfall_bps"] == 0.0


def test_tca_summary_includes_daily_series(exec_env):
    client, _ = exec_env
    assert _execute(client, symbol="600519", quantity=1000.0).status_code == 200
    assert _execute(client, symbol="000001", quantity=2000.0).status_code == 200

    summary = client.get("/api/v1/execution/tca/summary").json()
    daily = summary["daily"]
    assert len(daily) == 1
    bucket = daily[0]
    assert bucket["count"] == 2
    # Two same-day executions collapse into a single notional-weighted bucket.
    assert bucket["implementation_shortfall_bps"] > 0
    assert 0.0 < bucket["fill_rate"] <= 1.0
    assert bucket["date"] == summary["recent"][0]["created_at"][:10]


def test_tca_export_csv_streams_attachment(exec_env):
    client, _ = exec_env
    _execute(client, symbol="600519", quantity=1000.0)
    _execute(client, symbol="000001", quantity=2000.0)

    response = client.get("/api/v1/execution/tca/export.csv")
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/csv")
    assert "attachment" in response.headers["content-disposition"]
    assert "tca_export.csv" in response.headers["content-disposition"]

    lines = [line for line in response.text.strip().splitlines() if line]
    assert lines[0].startswith("created_at,symbol,side,algorithm")
    assert "implementation_shortfall_bps" in lines[0]
    assert len(lines) == 3  # header + two rows
    assert lines[1].split(",")[1] == "600519"  # ascending by created_at
    assert lines[2].split(",")[1] == "000001"


def test_tca_export_csv_filters_by_symbol(exec_env):
    client, _ = exec_env
    _execute(client, symbol="600519", quantity=1000.0)
    _execute(client, symbol="000001", quantity=2000.0)

    response = client.get(
        "/api/v1/execution/tca/export.csv", params={"symbol": "600519"}
    )
    lines = [line for line in response.text.strip().splitlines() if line]
    assert len(lines) == 2  # header + one row
    assert lines[1].split(",")[1] == "600519"


def _execute_payload(client: TestClient, **payload):
    body = {
        "algorithm": "pov",
        "symbol": "600519",
        "side": "buy",
        "total_quantity": 1000.0,
        "simulated_price": 150.0,
    }
    body.update(payload)
    return client.post("/api/v1/execution/execute", json=body)


def test_execute_futures_records_multiplier_notional_and_spread(exec_env):
    client, db = exec_env
    response = _execute_payload(
        client,
        symbol="IF2406",
        asset_type="futures",
        multiplier=300.0,
        bid=149.9,
        ask=150.1,
    )
    assert response.status_code == 200, response.text
    tca = response.json()["tca"]
    assert tca["asset_type"] == "futures"
    assert tca["multiplier"] == 300.0
    assert tca["notional"] == pytest.approx(150.0 * 1000.0 * 300.0)
    # mock arrival price is 150.0; half-spread (0.2/2)/150 in bps
    assert tca["spread_cost_bps"] == pytest.approx(0.1 / 150.0 * 1e4, rel=1e-6)

    stored = db.query(ExecutionTCARecord).all()
    assert len(stored) == 1
    assert stored[0].asset_type == "futures"
    assert stored[0].multiplier == pytest.approx(300.0)
    assert stored[0].notional == pytest.approx(150.0 * 1000.0 * 300.0)
    assert stored[0].spread_cost_bps == pytest.approx(0.1 / 150.0 * 1e4, rel=1e-6)


def test_unknown_asset_type_still_executes(exec_env):
    client, _ = exec_env
    response = _execute_payload(client, asset_type="warrant", multiplier=1.0)
    assert response.status_code == 200, response.text
    tca = response.json()["tca"]
    assert tca["commission"] == 0.0  # no preset -> no fee model applied


def test_tca_summary_notional_weights_by_multiplier(exec_env):
    client, _ = exec_env
    _execute_payload(client, symbol="IF2406", asset_type="futures", multiplier=300.0)
    _execute_payload(client, symbol="600519", multiplier=1.0)

    summary = client.get("/api/v1/execution/tca/summary").json()
    expected = 150.0 * 1000.0 * 300.0 + 150.0 * 1000.0 * 1.0
    assert summary["total_notional"] == pytest.approx(expected, rel=1e-6)
    assert {item["asset_type"] for item in summary["recent"]} == {"futures", "stock"}
    multipliers = {item["symbol"]: item["multiplier"] for item in summary["recent"]}
    assert multipliers["IF2406"] == pytest.approx(300.0)
    assert multipliers["600519"] == pytest.approx(1.0)


def test_tca_export_csv_has_multi_asset_columns(exec_env):
    client, _ = exec_env
    _execute_payload(client, asset_type="futures", multiplier=300.0)
    lines = [
        line
        for line in client.get("/api/v1/execution/tca/export.csv").text.strip().splitlines()
        if line
    ]
    header = lines[0].split(",")
    for column in ("asset_type", "multiplier", "notional", "spread_cost_bps"):
        assert column in header
    assert len(lines[1].split(",")) == len(header)


def test_additive_columns_migration_backfills_legacy_table():
    from app.core import database as dbmod
    from sqlalchemy import create_engine, inspect, text
    from sqlalchemy.pool import StaticPool

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE execution_tca_records "
                "(id INTEGER PRIMARY KEY, symbol VARCHAR(20))"
            )
        )

    original = dbmod.engine
    dbmod.engine = engine
    try:
        dbmod._ensure_additive_columns()
        dbmod._ensure_additive_columns()  # idempotent
        columns = {
            col["name"]
            for col in inspect(engine).get_columns("execution_tca_records")
        }
    finally:
        dbmod.engine = original
        engine.dispose()

    assert {"asset_type", "multiplier", "notional", "spread_cost_bps"} <= columns


def test_execution_appends_to_the_hash_chained_audit_log(exec_env, monkeypatch):
    """Plan 7.3 / 3.5 F4: algorithmic executions must grow the chain too."""
    from quant.ledger.audit import AuditLog, verify_chain

    client, _ = exec_env
    work = Path(__file__).resolve().parent / "_exec_audit_tmp"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        audit_path = work / "audit.jsonl"
        monkeypatch.setenv("VIBE_AUDIT_DISABLED", "0")
        monkeypatch.setenv("VIBE_AUDIT_LOG", str(audit_path))

        assert _execute(client, symbol="600519", quantity=1000.0).status_code == 200

        entries = AuditLog(audit_path).entries()
        assert len(entries) == 1
        assert entries[0].action == "algorithmic_execution"
        assert entries[0].subject == "600519"
        assert entries[0].payload["algorithm"] == "pov"
        assert verify_chain(entries) == []
    finally:
        shutil.rmtree(work, ignore_errors=True)
