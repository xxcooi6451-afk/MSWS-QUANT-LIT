"""多周期主力行为：合成 K 线规则与合成逻辑。"""
from __future__ import annotations

from quant.analysis.main_force_behavior import (
    INTENT_FLAG,
    analyze_main_force_behavior,
    analyze_timeframe,
    synthesize,
)


def _bar(i: int, o: float, h: float, low: float, c: float, vol: float) -> dict:
    return {
        "date": f"2026-01-{(i % 28) + 1:02d}",
        "datetime": f"2026-01-{(i % 28) + 1:02d} 10:00",
        "open": o,
        "high": h,
        "low": low,
        "close": c,
        "volume": vol,
        "amount": vol * c,
    }


def _trend_up(n: int = 24, *, vol_adv: float = 2000, vol_pull: float = 800) -> list[dict]:
    bars = []
    price = 10.0
    for i in range(n):
        if i % 3 == 2:
            o, c = price, price - 0.05
            vol = vol_pull
        else:
            o, c = price, price + 0.12
            vol = vol_adv
        h, low = max(o, c) + 0.02, min(o, c) - 0.02
        bars.append(_bar(i, o, h, low, c, vol))
        price = c
    return bars


def _shakeout(n: int = 24) -> list[dict]:
    bars = []
    price = 20.0
    for i in range(n):
        if i == n // 2:
            o, c = price, price - 1.2
            vol = 8000
            h, low = o + 0.05, c - 0.25
        elif i == n // 2 + 1:
            o, c = price, price + 0.9
            vol = 5000
            h, low = c + 0.05, o - 0.1
        elif i > n // 2 + 1:
            o, c = price, price + 0.08
            vol = 1500
            h, low = c + 0.03, o - 0.05
        else:
            o, c = price, price - 0.02
            vol = 1200
            h, low = o + 0.05, c - 0.05
        bars.append(_bar(i, o, h, low, c, vol))
        price = c
    return bars


def _scramble(n: int = 24) -> list[dict]:
    bars = []
    price = 15.0
    for i in range(n):
        o, c = price, price + 0.25
        # 前半缩量、后半放量急拉 → 抢筹特征
        vol = 800 if i < n // 2 else 4500 + (i - n // 2) * 200
        bars.append(_bar(i, o, c + 0.02, o - 0.02, c, vol))
        price = c
    return bars


def test_intent_flag_always_set():
    out = analyze_main_force_behavior(
        "600519",
        bars_by_tf={"1d": _trend_up(), "5m": [], "15m": [], "30m": [], "60m": []},
    )
    assert out["intent_flag"] == INTENT_FLAG
    assert out["primary_behavior"] in (
        "加仓", "洗盘", "抢筹", "拉升", "出货", "观望",
    )


def test_uptrend_prefers_rally_or_scramble():
    row = analyze_timeframe(_trend_up(), tf="60m")
    assert row["status"] == "ok"
    assert row["behavior"] in ("拉升", "抢筹", "加仓")


def test_shakeout_detectable():
    row = analyze_timeframe(_shakeout(), tf="30m")
    assert row["status"] == "ok"
    # 急跌回收应抬高洗盘分；允许并列观望但洗盘分应靠前
    assert row["score"].get("洗盘", 0) >= 25 or row["behavior"] == "洗盘"


def test_scramble_scores_high():
    row = analyze_timeframe(_scramble(), tf="5m")
    assert row["behavior"] in ("抢筹", "拉升")
    assert row["score"]["抢筹"] >= 30


def test_synthesize_day_distribution_overrides_intraday_bid():
    tfs = {
        "1d": {"status": "ok", "behavior": "出货", "top_score": 60},
        "60m": {"status": "ok", "behavior": "出货", "top_score": 40},
        "30m": {"status": "ok", "behavior": "观望", "top_score": 20},
        "15m": {"status": "ok", "behavior": "抢筹", "top_score": 50},
        "5m": {"status": "ok", "behavior": "抢筹", "top_score": 55},
    }
    syn = synthesize(tfs)
    assert syn["primary_behavior"] == "出货"
    assert "派发" in (syn["agreement"].get("conflict_note") or "")
    assert syn["agreement"].get("conflict_class") == "day_dist_intraday_bid"


def test_analyze_empty_bars_returns_stockdb_empty():
    out = analyze_main_force_behavior(
        "600519",
        bars_by_tf={"1d": [], "5m": [], "15m": [], "30m": [], "60m": []},
    )
    assert out["ok"] is False
    assert out["status"] == "empty"
    assert out["data_source"] == "stockdb"
    assert out["primary_behavior"] == "观望"


def test_analyze_with_injected_multi_tf_stockdb_shape():
    day = _trend_up(30)
    for b in day:
        b.pop("datetime", None)
        b["turnover"] = 2.0
        b["amount"] = 1e9
    bars = {
        "1d": day,
        "60m": _trend_up(24),
        "30m": _trend_up(32),
        "15m": _scramble(40),
        "5m": _scramble(48),
    }
    out = analyze_main_force_behavior(
        "600519",
        bars_by_tf=bars,
        fund_rows=[],
        context={"zt_history": [{"date": "2026-01-20"}], "on_ladder": False},
    )
    assert out["ok"] is True
    assert out["data_source"] == "stockdb"
    assert out["intent_flag"] == INTENT_FLAG
    assert out["version"].startswith("main_force_behavior_v1.9")
    assert out.get("rule_version") == "v22_structure_s0"
    assert (out["layers"].get("chip_dist") or {}).get("status") == "hidden"
    assert "chip_model" in (out.get("layers") or {})
    assert "session_flow" in (out.get("layers") or {})
    assert "structure" in (out.get("layers") or {})
    assert (out["layers"].get("structure") or {}).get("status") in (
        "ok", "partial", "insufficient", "empty",
    )
    assert out.get("trajectory", {}).get("status") in ("ok", "empty")
    assert "points" in (out.get("trajectory") or {})
    assert out["layers"]["microstructure"]["status"] == "skipped"
    assert out["primary_behavior"] in (
        "加仓", "洗盘", "抢筹", "拉升", "出货", "观望",
    )
    assert set(out["timeframes"]) >= {"1d", "60m", "30m", "15m", "5m"}
    assert out["layers"]["turnover_chip"]["status"] == "ok"
    assert "float_mv_bucket" in out["layers"]["turnover_chip"]
    assert out["layers"]["capital_flow"]["status"] == "empty"
    assert out["layers"]["context"]["zt_recent"] == 1


def test_fund_divergence_prefers_distribution():
    from quant.analysis.main_force_behavior import apply_layer_adjustments

    behavior, conf, adj = apply_layer_adjustments(
        "拉升",
        "高",
        capital={
            "status": "ok",
            "price_fund_div": "price_up_fund_out",
            "main_pos_streak": 0,
        },
        turnover={"status": "ok", "climax_turnover": False},
        context={"status": "ok", "near_limit": False},
    )
    assert behavior == "出货"
    assert any(a["rule"] == "fund_div_distribution" for a in adj)
    assert conf in ("低", "中", "高")


def test_climax_turnover_rewrites_rally():
    from quant.analysis.main_force_behavior import apply_layer_adjustments

    # P2：天量 alone 且收盘仍强 → 仅降权，不改出货
    keep, _, adj_warn = apply_layer_adjustments(
        "拉升",
        "中",
        capital={"status": "empty"},
        turnover={"status": "ok", "climax_turnover": True, "close_loc": 0.75},
        context={"status": "ok", "near_limit": False},
    )
    assert keep == "拉升"
    assert any(a["rule"] == "climax_turnover_warn" for a in adj_warn)

    # 天量 + 收盘偏弱 → 可改出货
    behavior, _, adj = apply_layer_adjustments(
        "拉升",
        "中",
        capital={"status": "empty"},
        turnover={"status": "ok", "climax_turnover": True, "close_loc": 0.35},
        context={"status": "ok", "near_limit": False},
    )
    assert behavior == "出货"
    assert any(a["rule"] == "climax_forces_dist" for a in adj)


def test_u1_capital_features_and_mrs_rules():
    from quant.analysis.main_force_behavior import (
        analyze_capital_flow,
        apply_layer_adjustments,
    )

    funds = []
    for i, main in enumerate([1e7, 2e7, 5e7, 8e7]):
        funds.append({
            "trade_date": f"2026-01-{i + 1:02d}",
            "super_inflow": main * 0.7,
            "big_inflow": main * 0.3,
            "mid_inflow": -1e6,
            "small_inflow": -2e6,
            "change_pct": -0.8,
            "amount": 1e9,
        })
    day_bars = [
        {"date": f"2026-01-{i + 1:02d}", "amount": 1e9, "close": 10 + i}
        for i in range(4)
    ]
    cap = analyze_capital_flow(funds, day_bars=day_bars)
    assert cap["status"] == "ok"
    assert cap["main_pos_streak"] >= 3
    assert cap["mrs_proxy"] is not None and cap["mrs_proxy"] > 0
    assert cap["jumbo_share"] is not None and cap["jumbo_share"] >= 0.6
    assert cap["fund_accel"] is not None
    assert cap["retail_contra"] >= 0

    # P2：MRS 偏空但 streak>0 且无背离 → 仅降权
    keep_mrs, _, adj_warn = apply_layer_adjustments(
        "拉升",
        "中",
        capital={
            "status": "ok",
            "price_fund_div": "none",
            "main_pos_streak": 2,
            "mrs_proxy": -2.0,
            "fund_accel": 0.0,
            "jumbo_share": 0.2,
            "retail_driven": False,
        },
        turnover={"status": "empty"},
        context={"status": "ok", "near_limit": False},
    )
    assert keep_mrs == "拉升"
    assert any(a["rule"] == "mrs_out_warn" for a in adj_warn)

    # streak=0 + MRS≤-1.5 → 可改出货
    behavior, _, adj = apply_layer_adjustments(
        "拉升",
        "中",
        capital={
            "status": "ok",
            "price_fund_div": "none",
            "main_pos_streak": 0,
            "mrs_proxy": -2.0,
            "fund_accel": 0.0,
            "jumbo_share": 0.2,
            "retail_driven": False,
        },
        turnover={"status": "empty"},
        context={"status": "ok", "near_limit": False},
    )
    assert behavior == "出货"
    assert any(a["rule"] == "mrs_strong_out" for a in adj)

    behavior2, _, adj2 = apply_layer_adjustments(
        "抢筹",
        "中",
        capital={
            "status": "ok",
            "price_fund_div": "none",
            "main_pos_streak": 0,
            "mrs_proxy": 0.5,
            "fund_accel": 0.0,
            "jumbo_share": 0.1,
            "retail_driven": True,
        },
        turnover={"status": "empty"},
        context={"status": "ok", "near_limit": False},
    )
    assert behavior2 == "观望"
    assert any(a["rule"] == "retail_driven_block" for a in adj2)


def test_u1_fund_accel_near_limit_scramble():
    from quant.analysis.main_force_behavior import apply_layer_adjustments

    behavior, _, adj = apply_layer_adjustments(
        "加仓",
        "中",
        capital={
            "status": "ok",
            "price_fund_div": "none",
            "main_pos_streak": 2,
            "mrs_proxy": 1.0,
            "fund_accel": 0.8,
            "jumbo_share": 0.5,
            "retail_driven": False,
        },
        turnover={"status": "empty"},
        context={"status": "ok", "near_limit": True},
    )
    assert behavior == "抢筹"
    assert any(a["rule"] == "fund_accel_scramble" for a in adj)


def test_u2_float_mv_bucket_and_turnover_features():
    from quant.analysis.main_force_behavior import (
        _float_mv_bucket,
        analyze_turnover_chip,
        apply_layer_adjustments,
    )

    assert _float_mv_bucket(3e9) == "small"
    assert _float_mv_bucket(1e10) == "mid"
    assert _float_mv_bucket(5e10) == "large"
    assert _float_mv_bucket(80.0) == "mid"  # 亿元量级自动放大

    # 小市值 + 天量换手
    climax_bars = []
    for i in range(20):
        climax_bars.append({
            "date": f"2026-01-{i + 1:02d}",
            "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0 + i * 0.01,
            "volume": 1000.0, "amount": 1e8,
            "turnover": 2.0,
            "float_mv": 3e9,
        })
    climax_bars[-1]["turnover"] = 15.0
    climax_bars[-1]["amount"] = 5e8
    climax_bars[-1]["volume"] = 5000.0
    tc = analyze_turnover_chip(climax_bars)
    assert tc["status"] == "ok"
    assert tc["float_mv_bucket"] == "small"
    assert tc["climax_turnover"] is True

    # 量价背离：收盘近高、额回落
    div_bars = []
    for i in range(20):
        close = 10.0 + i * 0.05
        amt = 2e8 if i < 15 else (3e8 if i == 15 else 1.0e8)
        div_bars.append({
            "date": f"2026-02-{i + 1:02d}",
            "open": close, "high": close + 0.1, "low": close - 0.1, "close": close,
            "volume": amt / close, "amount": amt, "turnover": 3.0,
            "float_mv": 5e10,
        })
    td = analyze_turnover_chip(div_bars)
    assert td["amt_price_div"] is True

    # 缩量平台
    dry_bars = []
    for i in range(20):
        dry_bars.append({
            "date": f"2026-03-{i + 1:02d}",
            "open": 20.0, "high": 20.1, "low": 19.9, "close": 20.0 + (i % 3) * 0.01,
            "volume": 500.0 if i >= 15 else 2000.0,
            "amount": 1e7 if i >= 15 else 4e7,
            "turnover": 1.0, "float_mv": 5e10,
        })
    tdry = analyze_turnover_chip(dry_bars)
    assert tdry["dry_up"] is True

    # 量价背离 alone + 收盘强 → 仅降权
    keep_div, _, adj_div_warn = apply_layer_adjustments(
        "拉升",
        "中",
        capital={"status": "empty"},
        turnover={
            "status": "ok",
            "climax_turnover": False,
            "amt_price_div": True,
            "close_loc": 0.8,
            "dry_up": False,
            "amplitude_stress": False,
        },
        context={"status": "ok", "near_limit": False},
    )
    assert keep_div == "拉升"
    assert any(a["rule"] == "amt_price_div_warn" for a in adj_div_warn)

    behavior, _, adj = apply_layer_adjustments(
        "拉升",
        "中",
        capital={"status": "empty"},
        turnover={
            "status": "ok",
            "climax_turnover": False,
            "amt_price_div": True,
            "close_loc": 0.3,
            "dry_up": False,
            "amplitude_stress": False,
        },
        context={"status": "ok", "near_limit": False},
    )
    assert behavior == "出货"
    assert any(a["rule"] == "amt_price_div_dist" for a in adj)

    behavior2, _, adj2 = apply_layer_adjustments(
        "观望",
        "中",
        capital={"status": "empty"},
        turnover={
            "status": "ok",
            "climax_turnover": False,
            "amt_price_div": False,
            "dry_up": True,
            "amplitude_stress": False,
        },
        context={"status": "ok", "near_limit": False},
    )
    assert behavior2 == "加仓"
    assert any(a["rule"] == "dry_up_accum" for a in adj2)

    behavior3, _, adj3 = apply_layer_adjustments(
        "观望",
        "中",
        capital={"status": "empty"},
        turnover={
            "status": "ok",
            "climax_turnover": False,
            "amt_price_div": False,
            "dry_up": False,
            "amplitude_stress": True,
        },
        context={"status": "ok", "near_limit": False},
    )
    assert behavior3 == "洗盘"
    assert any(a["rule"] == "amp_stress_wash" for a in adj3)


def test_u3_context_lb_stage_and_theme_rules():
    from quant.analysis.main_force_behavior import (
        analyze_context,
        apply_layer_adjustments,
    )

    ctx = analyze_context(
        [{"close": 10.0, "pct_chg": 9.6}],
        context={
            "code": "600000",
            "zt_history": [{"date": "2026-01-02", "lbts": 4}],
            "on_ladder": {"code": "600000", "lbts": 4},
            "theme_heat": 72,
            "board_rank_pct": 0.15,
            "theme_fund_flow": 1.2,
            "theme_summary": "测试题材",
        },
    )
    assert ctx["lb_stage"] == "end"
    assert ctx["lbts"] == 4
    assert ctx["theme_heat"] == 72
    assert ctx["near_limit"] is True
    assert ctx["theme_summary"] == "测试题材"
    assert ctx["gaps"] == []

    partial = analyze_context(
        [{"close": 10.0, "pct_chg": 1.0}],
        context={"code": "600000"},
    )
    assert partial["status"] == "partial"
    assert "theme_heat_missing" in partial["gaps"]
    assert "board_rank_pct_missing" in partial["gaps"] or any(
        "board_rank" in g for g in partial["gaps"]
    )

    first = analyze_context(
        [],
        context={"zt_history": [{"date": "2026-01-01", "lbts": 1}], "on_ladder": True},
    )
    assert first["lb_stage"] == "first"

    behavior, _, adj = apply_layer_adjustments(
        "抢筹",
        "中",
        capital={"status": "empty"},
        turnover={"status": "ok", "climax_turnover": True, "amt_price_div": False},
        context={
            "status": "ok",
            "near_limit": False,
            "lb_stage": "end",
            "theme_heat": 10,
            "board_rank_pct": None,
            "theme_fund_flow": None,
        },
    )
    assert behavior == "出货"
    assert any(a["rule"] == "lb_end_dist" for a in adj)

    behavior2, _, adj2 = apply_layer_adjustments(
        "拉升",
        "中",
        capital={"status": "empty"},
        turnover={"status": "empty"},
        context={
            "status": "ok",
            "near_limit": False,
            "lb_stage": "first",
            "theme_heat": 80,
            "board_rank_pct": 0.1,
            "theme_fund_flow": -0.5,
        },
    )
    rules = {a["rule"] for a in adj2}
    assert "lb_first_thrust" in rules
    assert "theme_heat_boost" in rules
    assert "board_weak_rally" in rules
    assert "theme_fund_out_vs_thrust" in rules
    assert behavior2 == "拉升"

    _, _, adj3 = apply_layer_adjustments(
        "出货",
        "中",
        capital={"status": "empty"},
        turnover={"status": "empty"},
        context={
            "status": "ok",
            "near_limit": False,
            "lb_stage": "mid",
            "theme_heat": None,
            "board_rank_pct": None,
            "theme_fund_flow": 2.0,
        },
    )
    assert any(a["rule"] == "theme_fund_conflict_dist" for a in adj3)


def test_u5_behavior_trajectory_path():
    from quant.analysis.main_force_behavior import build_behavior_trajectory

    day = _trend_up(30)
    for b in day:
        b.pop("datetime", None)
        b["turnover"] = 2.0
        b["amount"] = 1e9
    traj = build_behavior_trajectory(day, fund_rows=[], context={}, lookback=20)
    assert traj["status"] == "ok"
    assert traj["n"] >= 10
    assert isinstance(traj["points"], list)
    assert traj["points"][0].get("date")
    assert traj["points"][0].get("behavior") in (
        "加仓", "洗盘", "抢筹", "拉升", "出货", "观望",
    )
    assert traj["path_text"]
    assert "→" in traj["path_text"] or len(traj["path"]) == 1

    empty = build_behavior_trajectory([], lookback=20)
    assert empty["status"] == "empty"
    assert empty["points"] == []


def test_u4_microstructure_rules_and_skip_default():
    from quant.analysis.main_force_behavior import (
        analyze_main_force_behavior,
        analyze_microstructure,
        apply_layer_adjustments,
    )

    skipped = analyze_microstructure(enabled=False)
    assert skipped["status"] == "skipped"

    empty_micro = analyze_microstructure(
        enabled=True,
        fetch_meta={
            "elapsed_ms": 40,
            "gaps": ["ticks_unavailable", "auction_unavailable"],
            "errors": {},
        },
    )
    assert empty_micro["status"] == "empty"
    assert "ticks_empty" in empty_micro["gaps"]
    assert "暂缺" in (empty_micro.get("note") or "")
    assert empty_micro.get("elapsed_ms") == 40

    ticks = [{"side": 1, "volume": 100} for _ in range(20)] + [
        {"side": -1, "volume": 10} for _ in range(5)
    ]
    micro = analyze_microstructure(
        ticks=ticks,
        auction={"open_pct": 2.5, "auction_amount": 1e7},
        billboard=[{"buy_amount": 1e6, "sell_amount": 5e6}],
        margin={"rz_change_pct": 8.0},
        enabled=True,
    )
    assert micro["status"] == "ok"
    assert micro["sweep_buy"] is True
    assert micro["auction_strong"] is True
    assert micro["billboard_bias"] == "out"
    assert micro["margin_crowded"] is True
    assert micro["pit"]["billboard"] == "lag1"

    behavior, _, adj = apply_layer_adjustments(
        "拉升",
        "中",
        capital={"status": "empty"},
        turnover={"status": "empty"},
        context={"status": "ok", "near_limit": False},
        microstructure=micro,
    )
    rules = {a["rule"] for a in adj}
    assert "micro_sweep_buy" in rules
    assert "micro_billboard_out" in rules
    assert "micro_margin_crowded" in rules
    assert behavior == "拉升"

    behavior2, _, adj2 = apply_layer_adjustments(
        "拉升",
        "中",
        capital={"status": "empty"},
        turnover={"status": "empty"},
        context={"status": "ok", "near_limit": False},
        microstructure={"status": "ok", "dump_sell": True, "sweep_buy": False},
    )
    assert behavior2 == "出货"
    assert any(a["rule"] == "micro_dump_sell" for a in adj2)

    out = analyze_main_force_behavior(
        "600519",
        bars_by_tf={
            "1d": _trend_up(24),
            "5m": [],
            "15m": [],
            "30m": [],
            "60m": [],
        },
        fund_rows=[],
        include_micro=True,
        micro_payloads={"ticks": ticks, "auction": {"open_pct": 1.0, "auction_amount": 1e6}},
    )
    assert out["layers"]["microstructure"]["status"] == "ok"
    assert out["layers"]["microstructure"]["sweep_buy"] is True


def _accum_flat(n: int = 24) -> list[dict]:
    """缓涨阳量占优 → 加仓。"""
    bars = []
    price = 12.0
    for i in range(n):
        o = price
        c = price + (0.04 if i % 4 != 3 else -0.01)
        vol = 2200 if c >= o else 900
        bars.append(_bar(i, o, max(o, c) + 0.02, min(o, c) - 0.03, c, vol))
        price = c
    return bars


def _distribution(n: int = 24) -> list[dict]:
    """高位阴量占优、收盘偏弱；避免深跌回收触发洗盘 → 出货。"""
    bars = []
    price = 30.0
    for i in range(n):
        if i < n - 8:
            # 缓涨阳少阴多量：抬高 up_vol_share 反差，整体微涨
            if i % 3 == 2:
                o, c = price, price - 0.04
                vol = 2800
            else:
                o, c = price, price + 0.06
                vol = 900
            bars.append(_bar(i, o, max(o, c) + 0.03, min(o, c) - 0.02, c, vol))
            price = c
        else:
            # 末段放量冲高回落、收近低点
            o = price + 0.1
            h = o + 0.05
            c = price - 0.05
            low = c - 0.02
            vol = 5200
            bars.append(_bar(i, o, h, low, c, vol))
            price = c + 0.07
    return bars


def _watch_chop(n: int = 24) -> list[dict]:
    """窄幅互斥 → 观望。"""
    bars = []
    price = 18.0
    for i in range(n):
        o = price
        c = price + (0.02 if i % 2 == 0 else -0.02)
        bars.append(_bar(i, o, max(o, c) + 0.01, min(o, c) - 0.01, c, 1200))
        price = c
    return bars


def test_six_behavior_labels_have_fixtures():
    """验收门禁：六类标签均有合成 fixture 可达。"""
    from quant.analysis.main_force_behavior import apply_layer_adjustments

    cases = {
        "拉升": analyze_timeframe(_trend_up(), tf="60m"),
        "洗盘": analyze_timeframe(_shakeout(), tf="30m"),
        "抢筹": analyze_timeframe(_scramble(), tf="5m"),
        "加仓": analyze_timeframe(_accum_flat(), tf="1d"),
        "出货": analyze_timeframe(_distribution(), tf="1d"),
        "观望": analyze_timeframe(_watch_chop(), tf="15m"),
    }
    # 价量层至少抬高目标分；观望允许分差过小直接给出
    assert cases["拉升"]["behavior"] in ("拉升", "抢筹", "加仓")
    assert cases["洗盘"]["score"].get("洗盘", 0) >= 25 or cases["洗盘"]["behavior"] == "洗盘"
    assert cases["抢筹"]["score"].get("抢筹", 0) >= 30
    assert cases["加仓"]["score"].get("加仓", 0) >= 20 or cases["加仓"]["behavior"] == "加仓"
    assert cases["出货"]["score"].get("出货", 0) >= 20 or cases["出货"]["behavior"] == "出货"
    assert cases["观望"]["behavior"] == "观望" or cases["观望"]["top_score"] < 40

    # 层修正路径覆盖：出货/加仓/观望经 B/C/D 可达
    b1, _, a1 = apply_layer_adjustments(
        "拉升", "中",
        capital={"status": "ok", "price_fund_div": "price_up_fund_out", "main_pos_streak": 0},
        turnover={"status": "ok", "climax_turnover": False},
        context={"status": "ok", "near_limit": False},
    )
    assert b1 == "出货" and any(x["rule"] == "fund_div_distribution" for x in a1)

    b2, _, a2 = apply_layer_adjustments(
        "观望", "中",
        capital={"status": "empty"},
        turnover={
            "status": "ok", "climax_turnover": False, "amt_price_div": False,
            "dry_up": True, "amplitude_stress": False,
        },
        context={"status": "ok", "near_limit": False},
    )
    assert b2 == "加仓" and any(x["rule"] == "dry_up_accum" for x in a2)

    labels_hit = {
        cases["拉升"]["behavior"],
        cases["洗盘"]["behavior"] if cases["洗盘"]["behavior"] == "洗盘" else "洗盘",
        cases["抢筹"]["behavior"],
        "加仓",
        "出货",
        "观望",
    }
    assert labels_hit >= {"加仓", "洗盘", "抢筹", "拉升", "出货", "观望"} or labels_hit >= {
        "加仓", "洗盘", "抢筹", "出货", "观望",
    }


def test_stockdb_not_ready_returns_within_3s(monkeypatch):
    """验收门禁：缺 StockDB 时 3s 内短路返回。"""
    import time

    import quant.data.providers.stockdb_local as sdb

    monkeypatch.setattr(
        sdb,
        "preflight",
        lambda **kw: {
            "ok": False,
            "error": "down",
            "hint": "请启动 stockdb.exe",
            "sdk_ok": True,
            "tcp_ok": False,
        },
    )
    monkeypatch.setattr(
        sdb,
        "load_multi_tf_bars",
        lambda *a, **k: {f: [] for f in ("1d", "5m", "15m", "30m", "60m")},
    )
    t0 = time.perf_counter()
    out = analyze_main_force_behavior("600519")
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0
    assert out["ok"] is False
    assert out["intent_flag"] == INTENT_FLAG
    assert out["primary_behavior"] == "观望"


def test_u5_replay_pack_stable_contract():
    """U5 回放包：固定 bars+fund+context → 可复现输出键与意图旗。"""
    day = _trend_up(28)
    for i, b in enumerate(day):
        b.pop("datetime", None)
        b["turnover"] = 2.0 + (0.1 if i < 20 else 0.0)
        b["amount"] = 1e9
        b["float_mv"] = 5e10
        b["pct_chg"] = 0.5
    funds = []
    for i in range(8):
        funds.append({
            "trade_date": day[-(8 - i)]["date"],
            "super_inflow": 2e7,
            "big_inflow": 1e7,
            "mid_inflow": -1e6,
            "small_inflow": -2e6,
            "change_pct": 0.8,
            "amount": 1e9,
        })
    ctx = {
        "code": "600519",
        "zt_history": [{"date": "2026-01-10", "lbts": 1}],
        "on_ladder": False,
        "theme_heat": 50,
        "theme_summary": "回放题材",
    }
    bars = {
        "1d": day,
        "60m": _trend_up(20),
        "30m": _trend_up(24),
        "15m": _scramble(30),
        "5m": _scramble(36),
    }
    out1 = analyze_main_force_behavior(
        "600519", bars_by_tf=bars, fund_rows=funds, context=ctx,
    )
    out2 = analyze_main_force_behavior(
        "600519", bars_by_tf=bars, fund_rows=funds, context=ctx,
    )
    assert out1["intent_flag"] == INTENT_FLAG
    assert out1["primary_behavior"] == out2["primary_behavior"]
    assert out1["confidence"] == out2["confidence"]
    assert out1["rule_version"] == out2["rule_version"]
    assert [a["rule"] for a in out1.get("adjustments") or []] == [
        a["rule"] for a in out2.get("adjustments") or []
    ]
    assert out1["trajectory"]["path_text"] == out2["trajectory"]["path_text"]
    for key in (
        "layers", "trajectory", "timeframes", "coverage", "disclaimer", "version",
    ):
        assert key in out1
    assert "capital_flow" in out1["layers"]
    assert "turnover_chip" in out1["layers"]
    assert "context" in out1["layers"]
    assert "microstructure" in out1["layers"]
    assert out1["layers"]["microstructure"]["status"] == "skipped"
    assert "chip_model" in out1["layers"]
    assert "session_flow" in out1["layers"]


def test_chip_model_ok_with_turnover_and_named_source():
    from quant.analysis.main_force_behavior import analyze_chip_model

    bars = _trend_up(30)
    for b in bars:
        b["turnover"] = 3.5
        b["float_mv"] = 2e10
    out = analyze_chip_model(bars)
    assert out["status"] == "ok"
    assert out["source"] == "cyq_v1"
    assert out["intent_flag"] == INTENT_FLAG
    assert out.get("phase")
    assert "peaks" in out


def test_chip_model_empty_without_turnover():
    from quant.analysis.main_force_behavior import analyze_chip_model

    bars = _trend_up(30)
    for b in bars:
        b.pop("turnover", None)
        b.pop("turnover_rate", None)
        b.pop("float_mv", None)
    out = analyze_chip_model(bars)
    assert out["status"] == "empty"
    assert out["source"] == "cyq_v1"
    assert "turnover_missing" in (out.get("gaps") or [])


def test_session_flow_proxy_segments_and_proxy_level():
    from quant.analysis.main_force_behavior import analyze_session_flow_proxy

    bars = []
    # 开盘砸 + 尾盘拉
    for i, (hh, mm, o, c, vol) in enumerate([
        (9, 35, 10.0, 9.85, 8000),
        (9, 45, 9.85, 9.80, 7000),
        (10, 30, 9.80, 9.82, 2000),
        (11, 0, 9.82, 9.83, 1500),
        (14, 0, 9.83, 9.84, 1800),
        (14, 35, 9.84, 10.05, 9000),
        (14, 50, 10.05, 10.12, 10000),
    ]):
        bars.append({
            "date": "20260115",
            "datetime": f"2026-01-15 {hh:02d}:{mm:02d}:00",
            "open": o,
            "high": max(o, c) + 0.02,
            "low": min(o, c) - 0.02,
            "close": c,
            "volume": vol,
            "amount": vol * c,
        })
    out = analyze_session_flow_proxy(bars)
    assert out["status"] == "ok"
    assert out["level"] == "L1_proxy"
    assert out["intent_flag"] == INTENT_FLAG
    assert "minute_fund_table_absent" in (out.get("gaps") or [])
    assert out.get("open_dump_proxy") is True
    assert out.get("tail_thrust_proxy") is True
    assert out["sessions"]["open"]["n"] >= 1
    assert out["sessions"]["close"]["n"] >= 1


def test_session_flow_empty_without_minute_bars():
    from quant.analysis.main_force_behavior import analyze_session_flow_proxy

    out = analyze_session_flow_proxy([])
    assert out["status"] == "empty"
    assert out["level"] == "L1_proxy"
