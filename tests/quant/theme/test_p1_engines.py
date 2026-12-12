"""P1：市场环境 / 三级分 / 双状态 / 主线。"""
from __future__ import annotations

from quant.theme.lifecycle.activity_rank import classify_activity_rank
from quant.theme.lifecycle.theme_mainline import classify_mainline
from quant.theme.market.market_regime import classify_market_regime
from quant.theme.scoring.triple_scores import (
    score_daily_heat,
    score_persistence,
    score_theme_triple,
)


def test_market_regime_expansion_vs_retreat():
    hot = classify_market_regime(
        zt_count=90,
        max_lbts=6,
        break_count=10,
        promote_rate=0.35,
        active_theme_n=12,
        asof="2026-12-04",
    )
    assert hot["market_state"] in ("EXPANSION", "OVERHEATED", "IGNITION")
    assert hot["evidence"]

    weak = classify_market_regime(
        zt_count=20,
        max_lbts=2,
        break_count=15,
        active_theme_n=3,
        previous_state="OVERHEATED",
        asof="2026-12-04",
    )
    assert weak["market_state"] in ("RETREAT", "CHAOTIC")


def test_triple_scores_fund_missing_not_zero():
    heat = score_daily_heat(
        zt_count=5,
        seal=4,
        max_lbts=3,
        fund_missing=True,
        net_inflow=None,
    )
    assert heat["fund_missing"] is True
    assert heat["dims"]["fund"] is None
    assert heat["daily_heat_score"] > 0
    assert heat["confidence"] < 0.75

    pers = score_persistence(
        active_days_5=3,
        active_days_10=5,
        continuous_active_days=3,
        streak=3,
        max_streak=4,
        rank_now=5,
        rank_prev=10,
    )
    assert pers["persistence_score"] > 40


def test_activity_rank_reactivated_and_out_of_rank():
    ar = classify_activity_rank(
        present_hist=[True, True, False, False, True],
        # 前日须有有效排名；仅用相邻两日比较（10→4）判定 RISING
        rank_hist=[8, 6, None, 10, 4],
        heat_now=70,
        heat_prev=50,
    )
    assert ar["activity_state"] == "REACTIVATED"
    assert ar["rank_state"] == "RISING"
    assert ar["return_type"] in ("普通回流", "强势回流", "二次发酵", "弱修复")

    out = classify_activity_rank(
        present_hist=[True, False, False, False],
        rank_hist=[3, None, None, None],
    )
    assert out["rank_state"] == "OUT_OF_RANK"
    assert out["activity_state"] in ("WEAKENING", "DORMANT")


def test_mainline_confirmed_needs_persistence():
    pulse = classify_mainline(
        daily_heat=80,
        persistence=20,
        structure_quality=40,
        streak=1,
        max_streak=1,
        zt_count=5,
        max_lbts=3,
        activity_state="ACTIVE",
    )
    assert pulse["mainline_level"] in ("POTENTIAL", "CANDIDATE")
    assert pulse["lifecycle"]

    solid = classify_mainline(
        daily_heat=60,
        persistence=65,
        structure_quality=62,
        streak=3,
        max_streak=4,
        zt_count=4,
        max_lbts=3,
        activity_state="ACTIVE",
        promote_rate=0.35,
        data_quality_status="PASS",
    )
    assert solid["mainline_level"] in ("CONFIRMED", "STRENGTHENING", "CANDIDATE")
    assert solid["supporting_evidence"]


def test_score_theme_triple_bundle():
    out = score_theme_triple(
        {
            "theme_id": "THM_X",
            "label": "算力",
            "zt_count": 4,
            "max_lbts": 3,
            "streak": 3,
            "max_streak": 4,
            "rank": 2,
            "rank_prev": 5,
            "active_days_5": 4,
            "fund_missing": True,
        }
    )
    assert out["daily_heat_score"] is not None
    assert out["persistence_score"] is not None
    assert out["structure_quality_score"] is not None
