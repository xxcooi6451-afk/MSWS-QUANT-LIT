"""Contract tests for the dashboard NAV endpoint."""
from __future__ import annotations

import sys
from datetime import date, timedelta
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

from app.api.v1.endpoints import portfolio  # noqa: E402
from app.api.v1.endpoints.auth import get_current_active_user  # noqa: E402
from app.core.database import Base, get_db  # noqa: E402
from app.models.account import Account  # noqa: E402
from app.models.portfolio_nav import PortfolioNavSnapshot  # noqa: E402
from app.models.position import Position  # noqa: E402
from app.models.user import User, UserRole  # noqa: E402


@pytest.fixture()
def nav_env():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    db = TestingSession()
    user = User(
        username="nav-tester",
        email="nav@example.com",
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
    other_account = Account(
        name="Second",
        broker="mock",
        owner_id=user.id,
        is_default=False,
    )
    db.add_all([account, other_account])
    db.flush()

    db.add_all(
        [
            Position(
                account_id=account.id,
                symbol="600519",
                quantity=100,
                avg_cost=900.0,
                market_value=100_000.0,
                unrealized_pnl=10_000.0,
                realized_pnl=0.0,
            ),
            Position(
                account_id=account.id,
                symbol="000001",
                quantity=5_000,
                avg_cost=6.0,
                market_value=33_500.0,
                unrealized_pnl=-1_500.0,
                realized_pnl=500.0,
            ),
        ]
    )
    db.commit()

    def override_get_db():
        try:
            yield db
        finally:
            pass

    app = FastAPI()
    app.include_router(portfolio.router, prefix="/api/v1/portfolio")
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_active_user] = lambda: user

    with TestClient(app) as client:
        yield {
            "client": client,
            "db": db,
            "user": user,
            "account_id": account.id,
            "other_account_id": other_account.id,
            "TestingSession": TestingSession,
        }

    db.close()
    engine.dispose()


def test_refresh_records_today_snapshot(nav_env):
    response = nav_env["client"].get("/api/v1/portfolio/nav", params={"refresh": True})
    assert response.status_code == 200
    payload = response.json()

    assert payload["account_id"] == nav_env["account_id"]
    assert len(payload["points"]) == 1
    point = payload["points"][0]
    assert point["date"] == date.today().isoformat()
    assert point["cash"] == 0.0
    assert point["market_value"] == pytest.approx(133_500.0)
    assert point["value"] == pytest.approx(133_500.0)
    assert point["total_pnl"] == pytest.approx(9_000.0)
    assert point["positions_count"] == 2
    assert payload["latest"] == point


def test_snapshot_is_idempotent_and_cash_carries_forward(nav_env):
    client = nav_env["client"]
    first = client.post(
        "/api/v1/portfolio/nav/snapshot",
        json={"cash": 50_000.0},
    )
    assert first.status_code == 200
    assert first.json()["value"] == pytest.approx(183_500.0)

    # A refresh without cash must keep the recorded cash and overwrite the row.
    refreshed = client.get("/api/v1/portfolio/nav", params={"refresh": True})
    assert refreshed.status_code == 200
    points = refreshed.json()["points"]
    assert len(points) == 1
    assert points[0]["cash"] == pytest.approx(50_000.0)
    assert points[0]["value"] == pytest.approx(183_500.0)


def test_nav_history_filters_by_date_and_limit(nav_env):
    db = nav_env["db"]
    today = date.today()
    for offset, nav in ((3, 100.0), (2, 110.0), (1, 120.0)):
        db.add(
            PortfolioNavSnapshot(
                account_id=nav_env["account_id"],
                date=today - timedelta(days=offset),
                cash=0.0,
                market_value=nav,
                nav=nav,
                total_pnl=0.0,
                positions_count=1,
            )
        )
    db.commit()

    client = nav_env["client"]
    trimmed = client.get(
        "/api/v1/portfolio/nav",
        params={
            "start": (today - timedelta(days=2)).isoformat(),
            "end": (today - timedelta(days=1)).isoformat(),
            "limit": 1,
        },
    )
    assert trimmed.status_code == 200
    payload = trimmed.json()
    # newest-first query then reversed -> the most recent point wins the limit
    assert [p["date"] for p in payload["points"]] == [(today - timedelta(days=1)).isoformat()]
    assert payload["latest"]["value"] == pytest.approx(120.0)


def test_nav_is_scoped_per_account(nav_env):
    db = nav_env["db"]
    today = date.today()
    db.add(
        PortfolioNavSnapshot(
            account_id=nav_env["other_account_id"],
            date=today,
            cash=1_000.0,
            market_value=0.0,
            nav=1_000.0,
            total_pnl=0.0,
            positions_count=0,
        )
    )
    db.commit()

    client = nav_env["client"]
    default_view = client.get("/api/v1/portfolio/nav").json()
    other_view = client.get(
        "/api/v1/portfolio/nav",
        params={"account_id": nav_env["other_account_id"]},
    ).json()

    assert default_view["account_id"] == nav_env["account_id"]
    assert default_view["points"] == []
    assert other_view["account_id"] == nav_env["other_account_id"]
    assert other_view["latest"]["value"] == pytest.approx(1_000.0)


def test_unknown_account_returns_404(nav_env):
    response = nav_env["client"].get("/api/v1/portfolio/nav", params={"account_id": 999_999})
    assert response.status_code == 404
