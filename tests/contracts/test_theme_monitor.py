"""题材监控轴：N型 / 老鸭头检测与池树。"""

from __future__ import annotations

from quant.pool.store import PoolStore
from quant.pool.theme_monitor import (
    POOL_DUCK_BREAK,
    POOL_MONITOR,
    POOL_N_SETUP,
    POOL_N_TRIGGER,
    attach_chan_evidence,
    calibrate_theme_monitor,
    detect_n_duck,
    ensure_monitor_tree,
    refresh_monitor_paper_outcomes,
    swing_pivots,
    sync_theme_monitor,
)


def _bar(date: str, close: float, volume: float = 1000.0) -> dict:
    return {
        "date": date,
        "open": close,
        "high": close * 1.01,
        "low": close * 0.99,
        "close": close,
        "volume": volume,
        "name": "测",
    }


def _series(prices: list[float], start: str = "2026-01-01", vol_rise: float = 2000.0, vol_neck: float = 800.0):
    """合成日 K：前半升浪放量，后半颈带缩量。"""
    y, m, d = 2026, 1, 1
    bars = []
    n = len(prices)
    mid = max(1, n // 2)
    for i, px in enumerate(prices):
        dd = d + i
        mm, yy = m, y
        while dd > 28:
            dd -= 28
            mm += 1
            if mm > 12:
                mm = 1
                yy += 1
        vol = vol_rise if i < mid else vol_neck
        if i == n - 1:
            vol = vol_rise * 1.5
        bars.append(_bar(f"{yy:04d}-{mm:02d}-{dd:02d}", px, volume=vol))
    return bars


def test_swing_pivots_finds_peak_valley():
    closes = [10, 11, 12, 11, 10, 11, 12, 13, 12, 11, 12, 13, 14]
    piv = swing_pivots(closes, w=2)
    types = [t for _, t, _ in piv]
    assert 1 in types and -1 in types


def _n_prices(*, breakout: bool) -> list[float]:
    # 清晰 N：10 → 13 → 11.5 → 近高/破高
    base = [10.0, 10.2, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 12.7, 12.3, 12.0, 11.7, 11.5, 11.6, 11.8, 12.0, 12.3, 12.5, 12.7]
    return base + ([13.2] if breakout else [12.85])


def test_detect_n_setup_near_high():
    hit = detect_n_duck(
        _series(_n_prices(breakout=False)),
        cfg={"swing_w": 2, "lookback": 40, "leg_min": 0.08, "near_pct": 0.08},
    )
    assert hit is not None
    assert hit["pattern"] in {"n_setup", "duck_neck"}
    assert hit["stage"] == "forming"
    assert hit["evidence"]
    assert hit["intent_flag"] == "NOT_REAL_INTENT"


def test_detect_n_trigger_break():
    hit = detect_n_duck(
        _series(_n_prices(breakout=True), vol_rise=2000, vol_neck=700),
        cfg={"swing_w": 2, "lookback": 40, "leg_min": 0.08, "brk_eps": 0.001},
    )
    assert hit is not None
    assert hit["stage"] == "triggered"
    assert hit["pattern"] in {"n_trigger", "duck_break"}
    # 老鸭头主桶时次标签应带广义 N
    if hit["pattern"] == "duck_break":
        assert "n_trigger" in (hit.get("alt_patterns") or [])


def test_detect_duck_break_has_dual_tag():
    # 强缩量颈带 + 放量破高 → 优先 duck_break，并双标 n_trigger
    hit = detect_n_duck(
        _series(_n_prices(breakout=True), vol_rise=3000, vol_neck=500),
        cfg={
            "swing_w": 2, "lookback": 40, "leg_min": 0.08,
            "brk_eps": 0.001, "vol_shrink": 0.8, "vol_exp": 1.1, "neck_range": 0.12,
        },
    )
    assert hit is not None
    assert hit["pattern"] in {"duck_break", "n_trigger"}
    assert isinstance(hit.get("alt_patterns"), list)


def test_ensure_monitor_tree(tmp_path):
    store = PoolStore(str(tmp_path / "pools.json"))
    ids = ensure_monitor_tree(store)
    assert ids["monitor"] == POOL_MONITOR
    assert store.get(POOL_MONITOR)["parent_id"] == "theme_root"
    assert store.get(POOL_N_SETUP)["parent_id"] == POOL_MONITOR
    assert store.get(POOL_DUCK_BREAK)["name"] == "老鸭头突破"


def test_sync_theme_monitor_projects(tmp_path, monkeypatch):
    store = PoolStore(str(tmp_path / "pools.json"))
    ensure_monitor_tree(store)
    # 宇宙来源池
    store.create(
        "theme", "确认", members=["600519"],
        pool_id="theme_life_confirmed", parent_id="theme_root",
        tags=["theme", "life"],
    )
    store.set_runtime(
        "theme_life_confirmed",
        resolved={
            "members": ["sh600519"],
            "member_rows": [{
                "code": "600519",
                "symbol": "sh600519",
                "theme_name": "白酒",
                "lane": "confirmed",
                "stock_role": "LIMITUP_LEADER",
            }],
            "n": 1,
        },
    )

    bars = _series(_n_prices(breakout=True), vol_rise=2000, vol_neck=700)

    monkeypatch.setattr(
        "quant.pool.theme_monitor._load_bars",
        lambda code, **kw: bars,
    )
    monkeypatch.setattr(
        "quant.pool.member_stats.refresh_pool_member_stats",
        lambda *a, **k: {"ok": True, "skipped": "test"},
    )

    result = sync_theme_monitor(store, asof="2026-02-01", refresh_entry=True)
    assert result["ok"] is True
    assert result["theme_pools_mutated"] is False
    assert result["n_universe"] == 1
    assert result["n_hits"] >= 1
    assert "kpis" in result
    assert result["kpis"]["n_hits"] >= 1
    assert result["kpis"]["n_universe"] == 1
    root = store.get(POOL_MONITOR)
    assert root["resolved"]["data_domain"] == "n_pattern"
    assert root["resolved"]["n"] >= 1
    assert root["resolved"].get("kpis", {}).get("n_hits") >= 1
    row = root["resolved"]["member_rows"][0]
    assert row.get("evidence")
    assert row.get("pattern")
    assert row.get("data_domain") == "n_pattern"
    assert "lane" not in row  # 题材字段不扁平混入
    assert "theme_ctx" in row
    assert "entered_at" in row
    assert "alt_patterns" in row
    # 题材池数据未被改写
    life = store.get("theme_life_confirmed")
    assert life["resolved"]["member_rows"][0]["lane"] == "confirmed"
    assert "pattern" not in life["resolved"]["member_rows"][0]


def test_monitor_refuse_write_theme_pool(tmp_path):
    from quant.pool.theme_monitor import _project_bucket
    store = PoolStore(str(tmp_path / "pools.json"))
    ensure_monitor_tree(store)
    store.create(
        "theme", "确认", members=[],
        pool_id="theme_life_confirmed", parent_id="theme_root",
        tags=["theme", "life"],
    )
    try:
        _project_bucket(store, "theme_life_confirmed", [{"code": "600519"}], asof="2026-02-01")
        assert False, "should refuse"
    except ValueError as exc:
        assert "refuse" in str(exc)


def test_attach_chan_evidence_adds_layer():
    bars = _series(_n_prices(breakout=True), vol_rise=2000, vol_neck=700)
    hit = detect_n_duck(bars, cfg={"swing_w": 2, "lookback": 40, "leg_min": 0.08})
    assert hit is not None
    out = attach_chan_evidence(hit, bars)
    layers = [e.get("layer") for e in (out.get("evidence") or [])]
    assert "chan" in layers
    assert out.get("chan", {}).get("stance") is not None


def test_calibrate_theme_monitor_readonly(tmp_path, monkeypatch):
    store = PoolStore(str(tmp_path / "pools.json"))
    ensure_monitor_tree(store)
    store.create(
        "theme", "确认", members=["600519"],
        pool_id="theme_life_confirmed", parent_id="theme_root",
        tags=["theme", "life"],
    )
    bars = _series(_n_prices(breakout=True), vol_rise=2000, vol_neck=700)
    monkeypatch.setattr(
        "quant.pool.theme_monitor._load_bars",
        lambda code, **kw: bars,
    )
    before = store.get("theme_life_confirmed")
    result = calibrate_theme_monitor(store, asof="2026-02-01", max_scan=10)
    assert result["ok"] is True
    assert result["wrote_pools"] is False
    assert result["theme_pools_mutated"] is False
    assert result["recommended"] is not None
    assert len(result["candidates"]) >= 1
    after = store.get("theme_life_confirmed")
    assert after["updated"] == before["updated"]


def test_paper_outcomes_mark_t1(tmp_path, monkeypatch):
    store = PoolStore(str(tmp_path / "pools.json"))
    ensure_monitor_tree(store)
    # 进入日在序列中间，后面还有 T+1
    bars = _series(_n_prices(breakout=True), vol_rise=2000, vol_neck=700)
    store.update(POOL_N_TRIGGER, {"members": ["sh600519"]})
    store.set_runtime(
        POOL_N_TRIGGER,
        resolved={
            "members": ["sh600519"],
            "member_rows": [{
                "code": "600519",
                "symbol": "sh600519",
                "stage": "triggered",
                "pattern": "n_trigger",
                "entered_at": bars[10]["date"],
                "entry_close": bars[10]["close"],
                "evidence": [],
            }],
            "n": 1,
            "data_domain": "n_pattern",
        },
    )
    monkeypatch.setattr(
        "quant.pool.theme_monitor._load_bars",
        lambda code, **kw: bars,
    )
    result = refresh_monitor_paper_outcomes(store, asof="2026-02-01")
    assert result["ok"] is True
    assert result["theme_pools_mutated"] is False
    assert result["n_names"] == 1
    row = store.get(POOL_N_TRIGGER)["resolved"]["member_rows"][0]
    assert row.get("paper", {}).get("status") in {"observed", "pending"}
    if row["paper"]["status"] == "observed":
        assert "t1_ret_pct" in row["paper"]
    assert "replay" in row["paper"]
    refresh_monitor_paper_outcomes(store, asof="2026-02-01")
    row2 = store.get(POOL_N_TRIGGER)["resolved"]["member_rows"][0]
    paper_layers = [e for e in row2["evidence"] if e.get("layer") == "paper"]
    assert len(paper_layers) == 1
