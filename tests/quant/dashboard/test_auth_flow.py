"""Regression tests for the dashboard auth flow.

Covers two production-blocking bugs found while wiring the NAV endpoint:
token expiry was computed with a naive local-time ``.timestamp()`` and the
registration response declared ``created_at`` as ``str`` while the model
returns a ``datetime``.
"""
from __future__ import annotations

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

from app.api.v1.endpoints import auth  # noqa: E402
from app.core.database import Base, get_db  # noqa: E402
from app.core.security import (  # noqa: E402
    create_access_token,
    create_refresh_token,
    decode_token,
    get_password_hash,
    verify_password,
)


@pytest.fixture()
def auth_client():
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
    app.include_router(auth.router, prefix="/api/v1/auth")
    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as client:
        yield client

    db.close()
    engine.dispose()


def _register(client: TestClient) -> None:
    response = client.post(
        "/api/v1/auth/register",
        json={
            "username": "alice",
            "email": "alice@example.com",
            "password": "s3cret-pass",
        },
    )
    assert response.status_code == 201, response.text
    assert response.json()["created_at"]


def test_password_hash_roundtrip():
    hashed = get_password_hash("hunter2")
    assert verify_password("hunter2", hashed)
    assert not verify_password("hunter3", hashed)


def test_access_and_refresh_tokens_decode():
    access = decode_token(create_access_token("7", scopes=["trader"]))
    refresh = decode_token(create_refresh_token("7"))
    assert access is not None and access.type == "access"
    assert access.sub == "7" and access.scopes == ["trader"]
    assert refresh is not None and refresh.type == "refresh"


def test_tampered_token_is_rejected():
    token = create_access_token("7")
    head, payload, _ = token.split(".")
    assert decode_token(f"{head}.{payload}.deadbeef") is None


def test_register_login_me_and_refresh(auth_client: TestClient):
    _register(auth_client)

    login = auth_client.post(
        "/api/v1/auth/login",
        json={"username": "alice", "password": "s3cret-pass"},
    )
    assert login.status_code == 200, login.text
    tokens = login.json()

    me = auth_client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {tokens['access_token']}"},
    )
    assert me.status_code == 200, me.text
    assert me.json()["username"] == "alice"

    refreshed = auth_client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": tokens["refresh_token"]},
    )
    assert refreshed.status_code == 200, refreshed.text
    assert refreshed.json()["access_token"]


def test_login_rejects_bad_password(auth_client: TestClient):
    _register(auth_client)
    response = auth_client.post(
        "/api/v1/auth/login",
        json={"username": "alice", "password": "wrong"},
    )
    assert response.status_code == 401
