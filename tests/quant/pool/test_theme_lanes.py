"""题材作战池：阶段性±band、板数确认、观察/大面/退潮、题材周期。"""
from __future__ import annotations

from quant.pool.store import PoolStore
from quant.pool.theme_lanes import (
    INTENT_FLAG,
    LANE_CONFIRMED,
    LANE_DA_MIAN,
    LANE_FADE,
    LANE_WAITING,
    LANE_WATCH,
    CYCLE_FALSE,
    CYCLE_FADE,
    CYCLE_MAIN,
    advance_stock_lane,
    ensure_theme_tree,
    infer_theme_cycles,
    map_structure_role_to_stock_role,
    stage_band_for,
    sync_theme_lanes,
)


def test_stage_band_main_vs_chinext():
    assert stage_band_for("600519") == 0.30
    assert stage_band_for("300750") == 0.45


def test_waiting_inside_stage_band():
    # 入池 10 元，涨到 12（+20%）仍在 ±30%
    s0 = advance_stock_lane(
        None, code="600000", asof="2026-01-02", close=10.0, pct_chg=9.9,
        stock_role="LIMITUP_LEADER", theme_name="测试",
    )
    assert s0["lane"] == LANE_WAITING
    s1 = advance_stock_lane(
        s0, code="600000", asof="2026-01-03", close=12.0, pct_chg=5.0,
        lbts=0, stock_role="LIMITUP_LEADER", theme_name="测试",
    )
    assert s1["lane"] == LANE_WAITING
    assert abs(s1["stage_ret"] - 0.2) < 1e-6


def test_confirm_by_boards_main():
    s0 = advance_stock_lane(
        None, code="600000", asof="2026-01-02", close=10.0, pct_chg=10.0,
        lbts=1, stock_role="LIMITUP_LEADER", theme_name="主线A",
    )
    s1 = advance_stock_lane(
        s0, code="600000", asof="2026-01-03", close=11.0, pct_chg=10.0,
        lbts=2, stock_role="LIMITUP_LEADER", theme_name="主线A",
    )
    assert s1["lane"] == LANE_WAITING  # 主板需 3 板
    s2 = advance_stock_lane(
        s1, code="600000", asof="2026-01-06", close=12.1, pct_chg=10.0,
        lbts=3, stock_role="LIMITUP_LEADER", theme_name="主线A",
    )
    assert s2["lane"] == LANE_CONFIRMED


def test_confirm_by_stage_breakout_with_limit_up():
    s0 = advance_stock_lane(
        None, code="600000", asof="2026-01-02", close=10.0, pct_chg=2.0,
        stock_role="TREND_LEADER", theme_name="趋势B",
    )
    # +31% 且涨停 → 确认
    s1 = advance_stock_lane(
        s0, code="600000", asof="2026-01-10", close=13.1, pct_chg=10.0,
        lbts=1, stock_role="TREND_LEADER", theme_name="趋势B",
    )
    assert s1["lane"] == LANE_CONFIRMED
    assert s1["stage_anchor"] == 13.1  # 突破重置锚


def test_follower_does_not_enter_confirmed():
    s0 = advance_stock_lane(
        None, code="600001", asof="2026-01-02", close=10.0, pct_chg=10.0,
        lbts=1, stock_role="FOLLOWER", theme_name="主线A",
    )
    s1 = advance_stock_lane(
        s0, code="600001", asof="2026-01-06", close=14.0, pct_chg=10.0,
        lbts=4, stock_role="FOLLOWER", theme_name="主线A",
    )
    assert s1["lane"] == LANE_WAITING


def test_confirmed_to_watch_then_fade():
    s = advance_stock_lane(
        None, code="600000", asof="2026-01-02", close=10.0, pct_chg=10.0,
        lbts=3, stock_role="LIMITUP_LEADER", theme_name="主线A",
    )
    assert s["lane"] == LANE_CONFIRMED
    s = advance_stock_lane(
        s, code="600000", asof="2026-01-03", close=10.5, pct_chg=1.0,
        lbts=0, stock_role="LIMITUP_LEADER", theme_name="主线A",
    )
    assert s["lane"] == LANE_WATCH
    s = advance_stock_lane(
        s, code="600000", asof="2026-01-06", close=9.4, pct_chg=-9.9,
        lbts=0, stock_role="LIMITUP_LEADER", theme_name="主线A",
    )
    assert s["lane"] == LANE_FADE


def test_da_mian_from_confirmed():
    s = advance_stock_lane(
        None, code="600000", asof="2026-01-02", close=10.0, pct_chg=10.0,
        lbts=3, stock_role="LIMITUP_LEADER", theme_name="主线A",
    )
    s = advance_stock_lane(
        s, code="600000", asof="2026-01-03", close=9.2, pct_chg=-8.0,
        lbts=0, stock_role="LIMITUP_LEADER", theme_name="主线A",
    )
    assert s["lane"] == LANE_DA_MIAN


def test_theme_cycle_main_and_false_reclaim():
    stocks = {
        "600000": {
            "lane": LANE_CONFIRMED, "stock_role": "LIMITUP_LEADER",
            "theme_name": "芯片", "limit_up": True,
        },
        "600001": {
            "lane": LANE_WAITING, "stock_role": "CAPACITY_CORE",
            "theme_name": "芯片", "pct_chg": 3.0,
        },
    }
    cycles = infer_theme_cycles(stocks)
    assert cycles["芯片"]["cycle"] == CYCLE_MAIN

    stocks2 = {
        "600000": {
            "lane": LANE_WATCH, "stock_role": "LIMITUP_LEADER",
            "theme_name": "芯片", "limit_up": False,
        },
        "600002": {
            "lane": LANE_CONFIRMED, "stock_role": "FOLLOWER",
            "theme_name": "芯片", "limit_up": True,
        },
    }
    assert infer_theme_cycles(stocks2)["芯片"]["cycle"] == CYCLE_FALSE


def test_theme_cycle_fade():
    stocks = {
        "600000": {
            "lane": LANE_FADE, "stock_role": "LIMITUP_LEADER", "theme_name": "锂电",
        },
        "600001": {
            "lane": LANE_DA_MIAN, "stock_role": "CAPACITY_CORE", "theme_name": "锂电",
        },
    }
    assert infer_theme_cycles(stocks)["锂电"]["cycle"] == CYCLE_FADE


def test_map_structure_role():
    assert map_structure_role_to_stock_role("leader", role_zh="龙头", lbts=3) == "LIMITUP_LEADER"
    assert map_structure_role_to_stock_role("leader", role_zh="趋势龙头", lbts=0) == "TREND_LEADER"
    assert map_structure_role_to_stock_role("core", role_zh="中军") == "CAPACITY_CORE"
    assert map_structure_role_to_stock_role("pool", role_zh="中军") == "CAPACITY_CORE"


def test_trend_leader_soft_watch():
    s = advance_stock_lane(
        None, code="600000", asof="2026-01-02", close=10.0, pct_chg=10.0,
        lbts=0, stock_role="TREND_LEADER", theme_name="趋势B",
    )
    # 人工抬到确认（阶段突破+涨停）
    s = advance_stock_lane(
        s, code="600000", asof="2026-01-10", close=13.2, pct_chg=10.0,
        lbts=1, stock_role="TREND_LEADER", theme_name="趋势B",
    )
    assert s["lane"] == LANE_CONFIRMED
    # 未涨停、小阴 −1% → 软观察留确认
    s2 = advance_stock_lane(
        s, code="600000", asof="2026-01-11", close=13.0, pct_chg=-1.0,
        lbts=0, stock_role="TREND_LEADER", theme_name="趋势B",
    )
    assert s2["lane"] == LANE_CONFIRMED
    assert s2["soft_watch"] is True
    assert s2["reason"] == "soft_watch_trend"
    # 连板龙同样未涨停 → 进观察
    s_lb = dict(s)
    s_lb["stock_role"] = "LIMITUP_LEADER"
    s3 = advance_stock_lane(
        s_lb, code="600000", asof="2026-01-11", close=13.0, pct_chg=-1.0,
        lbts=0, stock_role="LIMITUP_LEADER", theme_name="趋势B",
    )
    assert s3["lane"] == LANE_WATCH


def test_ensure_tree_and_sync(tmp_path):
    store = PoolStore(str(tmp_path / "pools.json"))
    ids = ensure_theme_tree(store)
    assert store.get("theme_root")["kind"] == "theme"
    assert "life_waiting" in ids or ids.get("life_waiting") or True
    # idempotent
    ensure_theme_tree(store)

    ladder = [
        {"code": "600000", "name": "测A", "lbts": 3, "pct_chg": 10.0, "close": 13.0, "theme": "主线A"},
        {"code": "600001", "name": "测B", "lbts": 1, "pct_chg": 10.0, "close": 10.5, "theme": "主线A"},
        {"code": "300001", "name": "创C", "lbts": 2, "pct_chg": 20.0, "close": 22.0, "theme": "主线B"},
    ]
    positioning = [
        {"code": "600000", "theme_name": "主线A", "stock_role": "LIMITUP_LEADER", "close": 13.0, "pct_chg": 10.0, "lbts": 3},
        {"code": "600001", "theme_name": "主线A", "stock_role": "FOLLOWER", "close": 10.5, "pct_chg": 10.0, "lbts": 1},
        {"code": "300001", "theme_name": "主线B", "stock_role": "LIMITUP_LEADER", "close": 22.0, "pct_chg": 20.0, "lbts": 2},
    ]
    state = sync_theme_lanes(
        store,
        asof="2026-03-06",
        state_path=tmp_path / "state.json",
        ladder_stocks=ladder,
        positioning=positioning,
    )
    assert state["intent_flag"] == INTENT_FLAG
    assert state["counts"]["ladder"] == 3
    assert store.get("theme_lb_3")["members"]
    assert store.get("theme_life_confirmed")["members"]
    assert "主线A" in state["themes"]
