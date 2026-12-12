"""流水线 V2 组装单测。"""

from __future__ import annotations

from quant.analysis.lianban_pipeline_v2 import (
    apply_switch_theme_score,
    build_pipeline_v2_payload,
    themes_with_height,
)


def test_build_pipeline_v2_payload_smoke():
    d0, d1 = "2026-11-25", "2026-11-26"
    ladder = {
        d0: [
            {
                "code": "600001",
                "name": "甲",
                "lbts": 1,
                "board": "主板",
                "board_type": "换手板",
                "float_mv_yi": 20,
                "amount_wan": 40000,
                "theme": "算力",
            },
            {
                "code": "600002",
                "name": "乙",
                "lbts": 1,
                "board": "主板",
                "board_type": "换手板",
                "float_mv_yi": 22,
                "amount_wan": 35000,
                "theme": "算力",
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
            for i in range(45)
        ]
        + [
            {
                "code": "600900",
                "name": "高",
                "lbts": 5,
                "board": "主板",
                "board_type": "换手板",
                "float_mv_yi": 50,
                "amount_wan": 80000,
            },
        ],
        d1: [
            {
                "code": "600001",
                "name": "甲",
                "lbts": 2,
                "board": "主板",
                "board_type": "换手板",
                "float_mv_yi": 22,
                "amount_wan": 50000,
                "theme": "算力",
                "first_zt_time": "09:35:00",
            },
            {
                "code": "600002",
                "name": "乙",
                "lbts": 2,
                "board": "主板",
                "board_type": "换手板",
                "float_mv_yi": 24,
                "amount_wan": 48000,
                "theme": "算力",
                "first_zt_time": "10:00:00",
            },
            {
                "code": "600010",
                "name": "新首",
                "lbts": 1,
                "board": "主板",
                "board_type": "换手板",
                "float_mv_yi": 18,
                "amount_wan": 30000,
                "theme": "算力",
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
            for i in range(45)
        ]
        + [
            {
                "code": "600900",
                "name": "高",
                "lbts": 6,
                "board": "主板",
                "board_type": "换手板",
                "float_mv_yi": 50,
                "amount_wan": 80000,
            },
        ],
    }
    payload = build_pipeline_v2_payload(ladder, [d0, d1], asof=d1)
    assert payload["ok"] is True
    assert payload["labels"]["emotion_stage"] == "主升"
    assert payload["yijiner"]["universe_n"] >= 1
    assert payload["erjinsan"]["universe_n"] >= 1
    assert len(payload["erjinsan"]["top"]) + len(payload["erjinsan"]["watch"]) >= 1


def test_switch_day_old_theme_demote():
    old = themes_with_height(
        [
            {"theme": "算力", "lbts": 3},
            {"theme": "新材", "lbts": 1},
        ]
    )
    assert "算力" in old and "新材" not in old
    row = apply_switch_theme_score(
        {"score": 55, "theme": "算力"},
        trade_mode="切换",
        old_themes=old,
    )
    assert row["is_old_theme"] is True
    assert row["score"] == 40
    row2 = apply_switch_theme_score(
        {"score": 50, "theme": "机器人"},
        trade_mode="切换",
        old_themes=old,
    )
    assert row2["is_new_theme"] is True and row2["score"] == 55


def test_pipeline_rejects_missing_dates_and_empty_ladder_fails_closed():
    assert build_pipeline_v2_payload({}, []) == {"ok": False, "error": "无交易日"}

    date = "2026-11-26"
    payload = build_pipeline_v2_payload({date: []}, [date], asof=date)

    assert payload["ok"] is True
    assert payload["labels"]["trade_mode"] == "空仓"
    assert payload["yijiner"]["top"] == []
    assert payload["yijiner"]["watch"] == []
    assert payload["erjinsan"]["top"] == []
    assert payload["erjinsan"]["watch"] == []
