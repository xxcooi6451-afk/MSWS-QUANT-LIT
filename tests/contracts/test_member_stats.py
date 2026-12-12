"""进入日 roster + 至今涨跌幅日更。"""

from __future__ import annotations

from quant.pool.member_stats import (
    VERSION,
    refresh_all_member_stats,
    refresh_pool_member_stats,
    sync_roster,
)
from quant.pool.store import PoolStore


def test_sync_roster_keeps_entry_and_drops_exits():
    roster = {
        "600519": {"entered_at": "2026-01-05", "entry_close": 100.0},
        "sz000001": {"entered_at": "2026-02-01"},
    }
    out = sync_roster(roster, ["sh600519", "000002"], asof="2026-03-01")
    assert set(out) == {"sh600519", "sz000002"}
    assert out["sh600519"]["entered_at"] == "2026-01-05"
    assert out["sh600519"]["entry_close"] == 100.0
    assert out["sz000002"]["entered_at"] == "2026-03-01"
    assert "sz000001" not in out


def test_refresh_pool_member_stats_computes_since_pct(tmp_path, monkeypatch):
    store = PoolStore(str(tmp_path / "pools.json"))
    pool = store.create(
        "backtest",
        "测池",
        members=["600519"],
        pool_id="p_stats_1",
    )
    store.set_runtime(
        pool["id"],
        roster={"sh600519": {"entered_at": "2026-01-10"}},
    )

    closes = {
        "2026-01-10": 10.0,
        "2026-01-11": 11.0,
        "2026-03-01": 12.0,
    }

    def _fake_close_map(code, *, home=None):
        assert "600519" in code
        return closes, "贵州茅台"

    monkeypatch.setattr("quant.pool.member_stats._close_map", _fake_close_map)

    result = refresh_pool_member_stats(
        store,
        pool["id"],
        asof="2026-03-01",
        force=True,
    )
    assert result["ok"] is True
    assert result["asof"] == "2026-03-01"
    assert result["n"] == 1
    assert result["version"] == VERSION

    got = store.get(pool["id"])
    row = got["resolved"]["member_rows"][0]
    assert row["entered_at"] == "2026-01-10"
    assert row["entry_close"] == 10.0
    assert row["last_close"] == 12.0
    assert row["since_entry_pct"] == 20.0
    assert got["resolved"]["member_stats_asof"] == "2026-03-01"
    assert got["roster"]["sh600519"]["since_entry_pct"] == 20.0


def test_refresh_skips_when_fresh_without_force(tmp_path, monkeypatch):
    store = PoolStore(str(tmp_path / "pools.json"))
    pool = store.create("predict", "预测", members=["000001"], pool_id="p_stats_2")
    store.set_runtime(
        pool["id"],
        resolved={
            "members": ["sz000001"],
            "member_rows": [{"code": "sz000001", "since_entry_pct": 1.0}],
            "member_stats_asof": "2026-03-01",
        },
        roster={"sz000001": {"entered_at": "2026-02-01"}},
    )
    called = {"n": 0}

    def _boom(*_a, **_k):
        called["n"] += 1
        raise AssertionError("should not fetch")

    monkeypatch.setattr("quant.pool.member_stats._close_map", _boom)
    result = refresh_pool_member_stats(
        store, pool["id"], asof="2026-03-01", force=False
    )
    assert result["skipped"] == "already_fresh"
    assert called["n"] == 0


def test_refresh_all_includes_theme_and_lianban(tmp_path, monkeypatch):
    store = PoolStore(str(tmp_path / "pools.json"))
    store.create("backtest", "普通", members=["600519"], pool_id="p_normal")
    store.create("theme", "题材池", members=["000002"], pool_id="theme_lane_x")
    store.create(
        "backtest",
        "连板",
        members=["000001"],
        pool_id="bt_lianban_20260301",
        tags=["lianban"],
    )
    store.set_runtime(
        "bt_lianban_20260301",
        resolved={
            "date": "2026-03-01",
            "member_rows": [{
                "code": "sz000001",
                "board_date": "2026-03-01",
                "board_close": 10.0,
            }],
        },
    )

    def _closes(code, *, home=None):
        if "000001" in code:
            return {"2026-03-01": 10.0, "2026-03-05": 12.0}, "平安"
        return {"2026-03-01": 1.0, "2026-03-05": 1.1}, "X"

    monkeypatch.setattr("quant.pool.member_stats._close_map", _closes)
    result = refresh_all_member_stats(store, asof="2026-03-05", force=True)
    ids = {r["id"] for r in result["results"]}
    assert ids == {"p_normal", "theme_lane_x", "bt_lianban_20260301"}
    lb = store.get("bt_lianban_20260301")
    row = lb["resolved"]["member_rows"][0]
    assert row["entered_at"] == "2026-03-01"
    assert row["entry_close"] == 10.0
    assert row["last_close"] == 12.0
    assert row["since_entry_pct"] == 20.0


def test_entry_close_locked_across_refresh(tmp_path, monkeypatch):
    store = PoolStore(str(tmp_path / "pools.json"))
    pool = store.create("predict", "锁价", members=["600519"], pool_id="p_lock")
    store.set_runtime(
        pool["id"],
        roster={"sh600519": {"entered_at": "2026-01-10", "entry_close": 100.0}},
    )
    monkeypatch.setattr(
        "quant.pool.member_stats._close_map",
        lambda *_a, **_k: ({
            "2026-01-10": 100.0,
            "2026-02-01": 110.0,
            "2026-03-01": 120.0,
        }, "茅台"),
    )
    r1 = refresh_pool_member_stats(store, pool["id"], asof="2026-02-01", force=True)
    assert r1["rows"][0]["entry_close"] == 100.0
    assert r1["rows"][0]["since_entry_pct"] == 10.0
    r2 = refresh_pool_member_stats(store, pool["id"], asof="2026-03-01", force=True)
    assert r2["rows"][0]["entry_close"] == 100.0
    assert r2["rows"][0]["last_close"] == 120.0
    assert r2["rows"][0]["since_entry_pct"] == 20.0
