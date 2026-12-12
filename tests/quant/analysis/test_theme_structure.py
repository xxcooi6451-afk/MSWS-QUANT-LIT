"""题材结构 / 生命周期 / 换手角色单测。"""
from __future__ import annotations

from quant.analysis.theme_structure import (
    LIFECYCLE_DIVERGE,
    LIFECYCLE_FADE,
    LIFECYCLE_FERMENT,
    LIFECYCLE_IGNITE,
    LIFECYCLE_RECLAIM,
    TURN_ABSORB,
    TURN_DIVERGE,
    TURN_DRY,
    build_structure,
    enrich_theme_row,
    label_lifecycle,
    market_mood_brief,
    turnover_role,
)


def test_lifecycle_ignite_and_ferment():
    assert label_lifecycle(
        streak=1, max_streak=1, active=True, tag="新晋"
    ) == LIFECYCLE_IGNITE
    assert label_lifecycle(
        streak=3, max_streak=3, active=True, zt_count=4, has_height_board=True
    ) == LIFECYCLE_FERMENT


def test_lifecycle_diverge_fade_reclaim():
    assert label_lifecycle(
        streak=2, max_streak=3, active=True, avg_turnover=28.0, zt_count=2, zt_prev=5
    ) == LIFECYCLE_DIVERGE
    assert label_lifecycle(streak=0, active=False, tag="退潮") == LIFECYCLE_FADE
    assert label_lifecycle(
        streak=1, max_streak=3, active=True, tag="回流"
    ) == LIFECYCLE_RECLAIM


def test_build_structure_leader_core_universe():
    stocks = [
        {"code": "000001", "name": "跟风A", "lbts": 1,
         "turnover_pct": 30, "amount_wan": 100},
        {"code": "000002", "name": "龙头", "lbts": 4,
         "turnover_pct": 12, "amount_wan": 500, "seal_amount": 9000},
        {"code": "000003", "name": "中军", "lbts": 2,
         "turnover_pct": 15, "amount_wan": 300},
        {"code": "000004", "name": "跟风B", "lbts": 1,
         "turnover_pct": 22, "amount_wan": 80},
    ]
    st = build_structure(stocks, core_n=2, follower_n=4)
    assert st["leader"]["code"] == "000002"
    assert st["leader"]["lbts"] == 4
    assert "000003" in [c["code"] for c in st["core"]]
    assert st["universe_tradeable"][0] == "000002"
    assert (
        "000001" not in st["universe_tradeable"]
        or len(st["universe_tradeable"]) <= 3
    )


def test_turnover_role_and_mood():
    assert turnover_role(avg_turnover=12, is_leader=True) == TURN_ABSORB
    assert turnover_role(avg_turnover=28, is_leader=False) == TURN_DIVERGE
    assert turnover_role(avg_turnover=1.5, is_leader=True) == TURN_DRY
    mood = market_mood_brief([
        {"code": "1", "lbts": 1},
        {"code": "2", "lbts": 3},
        {"code": "3", "lbts": 2, "board_type": "炸板"},
    ])
    assert mood["zt_count"] == 3
    assert mood["max_lbts"] == 3
    assert mood["break_n"] == 1


def test_enrich_theme_row_fields():
    theme = {
        "label": "算力",
        "streak": 3,
        "max_streak": 3,
        "active": True,
        "tag": "连续",
        "zt_count": 4,
        "avg_turnover": 14.0,
        "mean_turnover": 12.0,
        "zt_count_hist": [2, 4],
    }
    stocks = [{"code": "600000", "name": "测", "lbts": 3, "turnover_pct": 11}]
    out = enrich_theme_row(
        theme,
        stocks=stocks,
        market={"break_rate": 0.1, "promote_proxy": 0.4},
    )
    assert out["lifecycle"] == LIFECYCLE_FERMENT
    assert out["structure"]["leader"]["code"] == "600000"
    assert out["turnover_role_zh"]
    assert "universe_tradeable" in out["structure"]
