"""Behavior contracts for the pools POST action dispatcher."""

from __future__ import annotations

import pytest

from deploy.http_post_routes import PostRouteMixin
from quant.pool.service import PoolError


class _FakeStore:
    def __init__(self):
        self.calls: list[tuple[str, tuple, dict]] = []
        self.pools: dict[str, dict] = {}
        self.runtime_calls: list[tuple[str, dict]] = []

    def create(self, **kwargs):
        self.calls.append(("create", (), kwargs))
        return {"id": "p_new", **kwargs}

    def update(self, pool_id, patch):
        self.calls.append(("update", (pool_id,), {"patch": patch}))
        return {"id": pool_id, **patch}

    def delete(self, pool_id, cascade):
        self.calls.append(("delete", (pool_id,), {"cascade": cascade}))
        return True

    def get(self, pool_id):
        self.calls.append(("get", (pool_id,), {}))
        return self.pools.get(pool_id)

    def set_runtime(self, pool_id, **fields):
        self.runtime_calls.append((pool_id, dict(fields)))
        pool = self.pools.get(pool_id)
        if pool is not None:
            pool.update(fields)
            return dict(pool)
        return {"id": pool_id, **fields}

    def list_pools(self, kind=None):
        items = list(self.pools.values())
        if kind:
            items = [p for p in items if p.get("kind") == kind]
        return [dict(p) for p in items]


class _FakePoolService:
    def __init__(self):
        self.store = _FakeStore()
        self.service_calls: list[tuple[str, tuple, dict]] = []

    def resolve(self, pool_id):
        self.service_calls.append(("resolve", (pool_id,), {}))
        return {"members": ["sh600519"]}

    def validate(self, pool_id):
        self.service_calls.append(("validate", (pool_id,), {}))
        return {"valid": True}

    def backtest(self, pool_id, overrides=None, refresh_members=False):
        self.service_calls.append(
            ("backtest", (pool_id,), {
                "overrides": overrides,
                "refresh_members": refresh_members,
            })
        )
        return {"run_id": "run_1"}

    def optimize(self, pool_id, grid, apply_best=False):
        self.service_calls.append(
            ("optimize", (pool_id,), {
                "grid": grid,
                "apply_best": apply_best,
            })
        )
        return {"best": {"score": 1.0}}

    def sync_from_backtest(
        self, pool_id, backtest_pool_id=None, include_members=False
    ):
        self.service_calls.append(
            ("sync_from_backtest", (pool_id,), {
                "backtest_pool_id": backtest_pool_id,
                "include_members": include_members,
            })
        )
        return {"changed": ["strategy"]}


class _Runtime:
    def __init__(self, service):
        self._service = service

    def pool_service(self):
        return self._service


class _FakeHandler(PostRouteMixin):
    def __init__(self, service=None):
        self.app = _Runtime(service or _FakePoolService())
        self.response = None

    def _runtime(self):
        return self.app

    def _json(self, obj, code=200):
        self.response = (obj, code)

    def _err(self, code, message="not found"):
        self.response = ({"error": message}, code)


def test_create_passes_default_kind_and_request_fields():
    handler = _FakeHandler()
    service = handler.app.pool_service()

    handler.pools_api({
        "action": "create",
        "name": "Alpha",
        "members": ["600519"],
        "strategy": {"type": "rsi"},
    })

    body, code = handler.response
    assert code == 200
    assert body["ok"] is True
    assert body["pool"]["id"] == "p_new"
    assert body["pool"]["kind"] == "backtest"
    assert body["pool"]["name"] == "Alpha"
    assert body["pool"]["members"] == ["600519"]
    assert body["pool"]["strategy"] == {"type": "rsi"}
    assert service.store.calls[0][2]["kind"] == "backtest"


def test_update_patches_only_allowed_fields():
    handler = _FakeHandler()
    service = handler.app.pool_service()

    handler.pools_api({
        "action": "update",
        "id": "p1",
        "name": "Renamed",
        "ignored": "not-patched",
    })

    assert handler.response == ({
        "ok": True,
        "pool": {"id": "p1", "name": "Renamed"},
    }, 200)
    assert service.store.calls == [
        ("update", ("p1",), {"patch": {"name": "Renamed"}})
    ]


def test_member_updates_normalize_codes_and_clear_runtime(monkeypatch):
    handler = _FakeHandler()
    service = handler.app.pool_service()
    service.store.pools["p1"] = {
        "id": "p1",
        "kind": "backtest",
        "members": ["sh600519"],
        "roster": {},
    }

    def _fake_refresh(store, pool_id, **kwargs):
        return {"ok": True, "id": pool_id, "n": 1, "asof": "2026-03-01"}

    monkeypatch.setattr(
        "quant.pool.member_stats.refresh_pool_member_stats",
        _fake_refresh,
    )

    handler.pools_api({
        "action": "add_members",
        "id": "p1",
        "codes": ["sz000001", "600519"],
    })

    body, code = handler.response
    assert code == 200
    assert body["ok"] is True
    assert body["members"] == ["sh600519", "sz000001"]
    assert body["member_stats"]["n"] == 1
    assert ("p1", {"resolved": None}) in service.store.runtime_calls

    handler.pools_api({
        "action": "remove_members",
        "id": "p1",
        "codes": ["000001"],
    })

    body, code = handler.response
    assert code == 200
    assert body["ok"] is True
    assert body["members"] == ["sh600519"]


def test_refresh_member_stats_action_dispatches(monkeypatch):
    handler = _FakeHandler()
    service = handler.app.pool_service()
    service.store.pools["p1"] = {
        "id": "p1",
        "kind": "backtest",
        "members": ["sh600519"],
    }
    seen = {}

    def _fake_one(store, pool_id, **kwargs):
        seen["one"] = {"id": pool_id, **kwargs}
        return {"ok": True, "id": pool_id, "n": 2, "asof": kwargs.get("asof")}

    def _fake_all(store, **kwargs):
        seen["all"] = dict(kwargs)
        return {"ok": True, "n_pools": 3, "asof": kwargs.get("asof")}

    monkeypatch.setattr(
        "quant.pool.member_stats.refresh_pool_member_stats", _fake_one
    )
    monkeypatch.setattr(
        "quant.pool.member_stats.refresh_all_member_stats", _fake_all
    )

    handler.pools_api({
        "action": "refresh_member_stats",
        "id": "p1",
        "asof": "2026-03-01",
        "force": True,
    })
    assert handler.response == ({
        "ok": True, "id": "p1", "n": 2, "asof": "2026-03-01",
    }, 200)
    assert seen["one"]["id"] == "p1"
    assert seen["one"]["force"] is True

    handler.pools_api({
        "action": "refresh_member_stats",
        "asof": "2026-03-02",
    })
    assert handler.response[0]["n_pools"] == 3
    assert seen["all"]["asof"] == "2026-03-02"


def test_service_actions_are_dispatched_with_existing_payload_semantics():
    handler = _FakeHandler()
    service = handler.app.pool_service()

    handler.pools_api({"action": "run", "id": "p1"})
    assert handler.response == ({
        "ok": True, "members": ["sh600519"],
    }, 200)

    handler.pools_api({"action": "validate", "id": "p1"})
    assert handler.response == ({"valid": True}, 200)

    handler.pools_api({
        "action": "backtest",
        "id": "p1",
        "overrides": {"params": {"long": 20}},
        "refresh": True,
    })
    assert handler.response == ({"ok": True, "run_id": "run_1"}, 200)

    handler.pools_api({
        "action": "optimize",
        "id": "p1",
        "grid": {"kind": "strategy"},
        "apply": True,
    })
    assert handler.response == ({
        "ok": True, "best": {"score": 1.0},
    }, 200)

    handler.pools_api({
        "action": "sync",
        "id": "p1",
        "backtest_pool_id": "p2",
        "include_members": True,
    })
    assert handler.response == ({
        "ok": True, "changed": ["strategy"],
    }, 200)

    assert service.service_calls == [
        ("resolve", ("p1",), {}),
        ("validate", ("p1",), {}),
        (
            "backtest",
            ("p1",),
            {"overrides": {"params": {"long": 20}}, "refresh_members": True},
        ),
        (
            "optimize",
            ("p1",),
            {"grid": {"kind": "strategy"}, "apply_best": True},
        ),
        (
            "sync_from_backtest",
            ("p1",),
            {"backtest_pool_id": "p2", "include_members": True},
        ),
    ]


def test_pool_errors_and_unknown_actions_keep_http_semantics():
    handler = _FakeHandler()
    service = handler.app.pool_service()

    def fail_create(**_kwargs):
        raise PoolError("invalid pool")

    service.store.create = fail_create
    handler.pools_api({"action": "create"})
    assert handler.response == ({"error": "invalid pool"}, 400)

    handler.pools_api({"action": "update"})
    assert handler.response == ({"error": "缺少 id"}, 400)

    handler.pools_api({"action": "unexpected"})
    assert handler.response[1] == 400
    assert "未知 action" in handler.response[0]["error"]


@pytest.mark.parametrize(
    ("action", "message"),
    [
        ("run", "缺少 id"),
        ("validate", "缺少 id"),
        ("backtest", "缺少 id"),
        ("optimize", "缺少 id"),
        ("sync", "缺少 id（预测池）"),
    ],
)
def test_service_actions_require_an_id(action, message):
    handler = _FakeHandler()

    handler.pools_api({"action": action})

    assert handler.response == ({"error": message}, 400)
