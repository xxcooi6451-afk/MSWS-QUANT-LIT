from __future__ import annotations

import pytest

from deploy.http_post_routes import PostRouteMixin
from quant.pool.store import PoolStore


class _StubPoolService:
    def __init__(self, store: PoolStore):
        self.store = store
        self.calls: list[tuple[object, ...]] = []

    def resolve(self, pool_id: str):
        self.calls.append(("resolve", pool_id))
        return {"members": ["sh600000"]}

    def validate(self, pool_id: str):
        self.calls.append(("validate", pool_id))
        return {"valid": True}

    def backtest(self, pool_id: str, overrides=None, refresh_members=False):
        self.calls.append(("backtest", pool_id, overrides, refresh_members))
        return {"run_id": "run-1"}

    def optimize(self, pool_id: str, grid=None, apply_best=False):
        self.calls.append(("optimize", pool_id, grid, apply_best))
        return {"best": "best-1"}

    def sync_from_backtest(
        self, pool_id: str, backtest_pool_id=None, include_members=False
    ):
        self.calls.append(("sync", pool_id, backtest_pool_id, include_members))
        return {"synced": True}


class _Runtime:
    def __init__(self, service: _StubPoolService):
        self._service = service

    def pool_service(self) -> _StubPoolService:
        return self._service


class _Handler(PostRouteMixin):
    def __init__(self, service: _StubPoolService):
        self.runtime = _Runtime(service)
        self.responses: list[tuple[int, dict]] = []

    def _runtime(self) -> _Runtime:
        return self.runtime

    def _json(self, obj, code=200):
        self.responses.append((code, obj))
        return

    def _err(self, code, msg="not found"):
        return self._json({"error": msg}, code)


@pytest.fixture
def handler(tmp_path):
    store = PoolStore(tmp_path / "pools.json")
    service = _StubPoolService(store)
    return _Handler(service), service


def _last(handler: _Handler) -> tuple[int, dict]:
    return handler.responses[-1]


def test_pool_store_actions_round_trip(handler):
    handler, service = handler

    handler.pools_api(
        {
            "action": "create",
            "kind": "backtest",
            "name": "strategy",
            "members": ["600000", "600000"],
        }
    )
    code, body = _last(handler)
    assert code == 200
    pool = body["pool"]
    assert pool["name"] == "strategy"
    assert pool["members"] == ["sh600000"]
    pool_id = pool["id"]

    handler.pools_api(
        {"action": "update", "id": pool_id, "name": "renamed", "ignored": "value"}
    )
    code, body = _last(handler)
    assert code == 200
    assert body["pool"]["name"] == "renamed"
    assert "ignored" not in body["pool"]

    handler.pools_api({"action": "add_members", "id": pool_id, "codes": ["000001"]})
    code, body = _last(handler)
    assert code == 200
    assert body["members"] == ["sh600000", "sz000001"]
    resolved = service.store.get(pool_id)["resolved"]
    assert resolved["members"] == ["sh600000", "sz000001"]
    assert resolved["member_stats_version"] == "pool_member_stats_v1"

    handler.pools_api({"action": "remove_members", "id": pool_id, "codes": ["600000"]})
    code, body = _last(handler)
    assert code == 200
    assert body["members"] == ["sz000001"]

    handler.pools_api({"action": "delete", "id": pool_id, "cascade": True})
    code, body = _last(handler)
    assert code == 200
    assert body["deleted"] == [pool_id]
    assert service.store.get(pool_id) is None


@pytest.mark.parametrize(
    ("action", "payload", "expected_call", "expected_body"),
    [
        ("run", {"id": "p1"}, ("resolve", "p1"), {"ok": True, "members": ["sh600000"]}),
        ("validate", {"id": "p1"}, ("validate", "p1"), {"valid": True}),
        (
            "backtest",
            {"id": "p1", "overrides": {"cash": 1}, "refresh": True},
            ("backtest", "p1", {"cash": 1}, True),
            {"ok": True, "run_id": "run-1"},
        ),
        (
            "optimize",
            {"id": "p1", "grid": {"window": [5]}, "apply": True},
            ("optimize", "p1", {"window": [5]}, True),
            {"ok": True, "best": "best-1"},
        ),
        (
            "sync",
            {"id": "p1", "backtest_pool_id": "p2", "include_members": True},
            ("sync", "p1", "p2", True),
            {"ok": True, "synced": True},
        ),
    ],
)
def test_pool_service_actions_dispatch_payloads(
    handler, action, payload, expected_call, expected_body
):
    handler, service = handler

    handler.pools_api({"action": action, **payload})

    assert service.calls == [expected_call]
    assert _last(handler) == (200, expected_body)


def test_validate_filter_returns_types_and_rejects_unknown_type(handler):
    handler, _ = handler

    handler.pools_api({"action": "validate_filter", "filters": []})
    code, body = _last(handler)
    assert code == 200
    assert body["ok"] is True
    assert set(body["filter_types"]) == {
        "factor",
        "strategy",
        "news",
        "limit",
        "tradability",
        "codes",
    }

    handler.pools_api({"action": "validate_filter", "filters": [{"type": "unknown"}]})
    code, body = _last(handler)
    assert code == 400
    assert "error" in body


@pytest.mark.parametrize(
    "payload",
    [
        {"action": "unknown"},
        {"action": "run"},
        {"action": "update"},
        {"action": "add_members", "id": "missing", "codes": []},
    ],
)
def test_pool_api_rejects_unknown_or_incomplete_actions(handler, payload):
    handler, _ = handler

    handler.pools_api(payload)

    code, body = _last(handler)
    assert code == 400
    assert "error" in body
