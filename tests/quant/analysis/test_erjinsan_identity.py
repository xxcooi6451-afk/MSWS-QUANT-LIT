"""二进三身份门 / 分档 / TopN / 退出 单测。"""

from __future__ import annotations

from quant.analysis.erjinsan_identity import (
    EXIT_MA5_DEAD,
    EXIT_NO_PROMOTE,
    EXIT_WEAK_OPEN,
    annotate_identity_for_day,
    apply_s_small_and_tiers,
    assign_priority_tier,
    attach_exit_flags,
    build_true_lb2_events,
    classify_exit,
    evaluate_ma5_dragon_dead,
    render_identity_backtest_md,
    s_small_pass,
    select_tradable_top,
    summarize_identity_backtest,
)


def _ladder_three_days():
    """D1 首板 → D2 真二板 → D3 部分三板。"""
    return {
        "2026-11-24": [
            {
                "code": "600001",
                "name": "龙1",
                "lbts": 1,
                "board": "主板",
                "board_type": "换手板",
                "float_mv_yi": 20,
                "amount_wan": 50000,
                "theme": "算力",
                "first_zt_time": "09:35:00",
            },
            {
                "code": "600002",
                "name": "跟风",
                "lbts": 1,
                "board": "主板",
                "board_type": "换手板",
                "float_mv_yi": 25,
                "amount_wan": 40000,
                "theme": "算力",
                "first_zt_time": "10:05:00",
            },
            {
                "code": "600003",
                "name": "孤立",
                "lbts": 1,
                "board": "主板",
                "board_type": "换手板",
                "float_mv_yi": 15,
                "amount_wan": 30000,
            },
        ]
        + [
            {
                "code": f"601{i:03d}",
                "lbts": 1,
                "board": "主板",
                "board_type": "换手板",
                "float_mv_yi": 30,
                "amount_wan": 20000,
            }
            for i in range(40)
        ],
        "2026-11-25": [
            {
                "code": "600001",
                "name": "龙1",
                "lbts": 2,
                "board": "主板",
                "board_type": "换手板",
                "float_mv_yi": 22,
                "amount_wan": 60000,
                "theme": "算力",
                "first_zt_time": "09:40:00",
            },
            {
                "code": "600002",
                "name": "跟风",
                "lbts": 2,
                "board": "主板",
                "board_type": "换手板",
                "float_mv_yi": 28,
                "amount_wan": 55000,
                "theme": "算力",
                "first_zt_time": "10:10:00",
            },
            {
                "code": "600003",
                "name": "孤立",
                "lbts": 2,
                "board": "主板",
                "board_type": "换手板",
                "float_mv_yi": 16,
                "amount_wan": 35000,
            },
            {
                "code": "600010",
                "name": "高标",
                "lbts": 5,
                "board": "主板",
                "board_type": "换手板",
                "float_mv_yi": 50,
                "amount_wan": 90000,
            },
        ]
        + [
            {
                "code": f"601{i:03d}",
                "lbts": 1,
                "board": "主板",
                "board_type": "换手板",
                "float_mv_yi": 30,
                "amount_wan": 20000,
            }
            for i in range(40)
        ],
        "2026-11-26": [
            {"code": "600001", "name": "龙1", "lbts": 3},
            {"code": "600002", "name": "跟风", "lbts": 2},
        ],
    }


def test_build_true_lb2_and_promote():
    ladder = _ladder_three_days()
    dates = ["2026-11-24", "2026-11-25", "2026-11-26"]
    ev = build_true_lb2_events(ladder, dates, require_next=True)
    codes = {e["code"] for e in ev}
    assert codes == {"600001", "600002", "600003"}
    by = {e["code"]: e for e in ev}
    assert by["600001"]["promoted"] is True
    assert by["600002"]["promoted"] is False
    assert by["600001"]["max_lbts"] == 5
    # 日更：末日也可出候选
    asof = build_true_lb2_events(ladder, dates, require_next=False)
    assert any(e["date"] == "2026-11-26" or e["date"] == "2026-11-25" for e in asof)


def test_missing_next_day_is_not_a_failed_promotion():
    ladder = _ladder_three_days()
    del ladder["2026-11-26"]
    dates = ["2026-11-24", "2026-11-25", "2026-11-26"]

    events = build_true_lb2_events(ladder, dates, require_next=False)
    day_events = [e for e in events if e["date"] == "2026-11-25"]
    assert len(day_events) == 3
    assert all(e["next_date"] == "2026-11-26" for e in day_events)
    assert all(e["promoted"] is None for e in day_events)
    assert build_true_lb2_events(ladder, dates, require_next=True) == []

    ladder["2026-11-26"] = []
    observed_empty = build_true_lb2_events(ladder, dates, require_next=False)
    day_events = [e for e in observed_empty if e["date"] == "2026-11-25"]
    assert len(day_events) == 3
    assert all(e["promoted"] is False for e in day_events)
    assert len(build_true_lb2_events(ladder, dates, require_next=True)) == 3


def test_identity_earliest_and_follower():
    day = [
        {
            "code": "600001",
            "theme": "算力",
            "lbts": 2,
            "max_lbts": 5,
            "first_zt_time": "09:40:00",
        },
        {
            "code": "600002",
            "theme": "算力",
            "lbts": 2,
            "max_lbts": 5,
            "first_zt_time": "10:10:00",
        },
        {"code": "600003", "theme": "", "lbts": 2, "max_lbts": 5},
    ]
    out = annotate_identity_for_day(day)
    by = {e["code"]: e for e in out}
    assert by["600001"]["is_theme_earliest_lb2"] is True
    assert by["600001"]["is_follower"] is False
    assert by["600002"]["is_follower"] is True
    assert by["600002"]["is_theme_earliest_lb2"] is False
    assert by["600003"]["is_follower"] is True  # 无题材降权
    assert by["600001"]["is_max_height"] is False  # 市场最高 5


def test_s_small_and_p0_tier():
    ev = {
        "code": "600001",
        "lbts": 2,
        "max_lbts": 5,
        "board": "主板",
        "board_type": "换手板",
        "float_mv_yi": 20,
        "amount_wan": 50000,
        "tradeable": True,
        "is_max_height": False,
        "is_theme_earliest_lb2": True,
        "is_follower": False,
    }
    ok, _ = s_small_pass(ev)
    assert ok is True
    assert (
        assign_priority_tier(
            ev,
            emotion_stage="主升",
            effect="赚钱",
            s_small_ok=True,
        )
        == "P0"
    )
    assert (
        assign_priority_tier(
            ev,
            emotion_stage="主跌",
            effect="恐慌",
            s_small_ok=True,
        )
        == "P3"
    )
    assert (
        assign_priority_tier(
            {**ev, "is_theme_earliest_lb2": False, "is_follower": True},
            emotion_stage="主升",
            effect="赚钱",
            s_small_ok=True,
        )
        == "P2"
    )
    ok_miss, reason = s_small_pass({**ev, "float_mv_yi": None})
    assert ok_miss is False and reason == "缺市值"
    ok_soft, _ = s_small_pass({**ev, "float_mv_yi": None}, allow_missing_mv=True)
    assert ok_soft is True
    assert (
        assign_priority_tier(
            {**ev, "float_mv_yi": None},
            emotion_stage="主升",
            effect="赚钱",
            s_small_ok=True,
        )
        == "P1"
    )


def test_apply_tiers_and_top3():
    ladder = _ladder_three_days()
    dates = ["2026-11-24", "2026-11-25", "2026-11-26"]
    ev = build_true_lb2_events(ladder, dates)
    labels = {
        "2026-11-25": {"emotion_stage": "主升", "effect": "赚钱"},
    }
    tiered = apply_s_small_and_tiers(ev, labels_by_date=labels)
    assert any(t["priority"] == "P0" for t in tiered)
    top, watch = select_tradable_top(
        [t for t in tiered if t["priority"] != "P3"],
        n=2,
    )
    assert len(top) <= 2
    assert all(r["pool"] == "可打" for r in top)


def test_exit_classify_and_attach():
    assert EXIT_WEAK_OPEN in classify_exit(weak_open=True)
    assert EXIT_NO_PROMOTE in classify_exit(promoted=False)
    rows = attach_exit_flags(
        [
            {"code": "1", "ret_open_pct": -2.0, "promoted": False},
            {"code": "2", "ret_open_pct": 1.0, "promoted": True},
        ]
    )
    assert rows[0]["should_cut_open"] is True
    assert EXIT_WEAK_OPEN in rows[0]["exit_reasons"]
    assert rows[1]["should_cut_open"] is False


def test_ma5_dragon_dead():
    alive = evaluate_ma5_dragon_dead([10, 10.2, 10.1, 10.3, 10.4], next_lbts=0)
    assert alive["below_ma5"] is False
    broken = evaluate_ma5_dragon_dead(
        [10, 10.2, 10.1, 10.3, 9.5],
        next_limit_up=False,
        next_lbts=0,
    )
    assert broken["ma5_dead"] is True
    assert EXIT_MA5_DEAD in classify_exit(ma5_dead=True)
    rebound = evaluate_ma5_dragon_dead(
        [10, 10.2, 10.1, 10.3, 9.5],
        next_limit_up=True,
    )
    assert rebound["ma5_dead"] is False and rebound["below_ma5"] is True


def test_summarize_backtest_md():
    tiered = [
        {
            "s_small_keep": True,
            "priority": "P0",
            "promoted": True,
            "is_max_height": True,
            "is_theme_earliest_lb2": False,
            "is_follower": False,
            "exit_weak_open": False,
        },
        {
            "s_small_keep": True,
            "priority": "P2",
            "promoted": False,
            "is_max_height": False,
            "is_theme_earliest_lb2": False,
            "is_follower": True,
            "exit_weak_open": True,
        },
    ]
    summary = summarize_identity_backtest(tiered)
    assert summary["s_small"]["n"] == 2
    assert summary["p0"]["n"] == 1
    md = render_identity_backtest_md(summary)
    assert "V1 S_small" in md and "V2 P0" in md
