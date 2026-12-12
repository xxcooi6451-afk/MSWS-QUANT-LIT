"""连板流水线 V2 的时点数据合同回归。"""

from __future__ import annotations

from quant.analysis.lianban_pipeline_v2 import (
    build_pipeline_theme_overlap,
    build_pipeline_v2_payload,
)


def test_historical_asof_does_not_expose_future_promotion():
    d0, d1, d2 = "2026-11-24", "2026-11-25", "2026-11-26"
    ladder = {
        d0: [{"code": "600001", "name": "甲", "lbts": 1}],
        d1: [
            {
                "code": "600001",
                "name": "甲",
                "lbts": 2,
                "board": "主板",
                "board_type": "换手板",
                "float_mv_yi": 20,
                "amount_wan": 50000,
                "theme": "算力",
            },
            {"code": "600900", "name": "高", "lbts": 5},
        ],
        d2: [{"code": "600001", "name": "甲", "lbts": 3}],
    }

    payload = build_pipeline_v2_payload(ladder, [d0, d1, d2], asof=d1)

    events = payload["erjinsan"]["all_tiered"]
    assert len(events) == 1
    assert events[0]["date"] == d1
    assert events[0]["next_date"] == ""
    assert events[0]["promoted"] is None
    assert events[0]["next_lbts"] == 0
    assert "theme_overlap" in payload
    assert payload["theme_overlap"]["theme_n"] >= 1


def test_pipeline_theme_overlap_ranks_shared_themes():
    stocks = [
        {
            "code": "1",
            "name": "甲",
            "theme": "算力+机器人",
            "score": 55,
            "priority": "P0",
            "lbts": 2,
            "suggest_cheng": 2,
            "_overlap_pool": "二进三",
        },
        {
            "code": "2",
            "name": "乙",
            "theme": "算力",
            "score": 50,
            "priority": "P1",
            "lbts": 1,
            "suggest_cheng": 2.5,
            "_overlap_pool": "一进二",
        },
        {
            "code": "3",
            "name": "丙",
            "theme": "机器人",
            "score": 40,
            "priority": "P2",
            "lbts": 1,
            "suggest_cheng": 1,
            "_overlap_pool": "一进二",
        },
        {
            "code": "4",
            "name": "丁",
            "theme": "独苗",
            "score": 60,
            "priority": "P0",
            "lbts": 3,
            "suggest_cheng": 2,
            "_overlap_pool": "二进三",
        },
    ]
    out = build_pipeline_theme_overlap(stocks, tag_top_n=5, min_overlap=2)
    assert out["stock_n"] == 4
    assert out["overlap_n"] == 2
    assert {t["theme"] for t in out["tags"]} == {"算力", "机器人"}
    # 甲命中算力+机器人 → 中重合且排最前；丁仅独苗 → 孤立靠后
    assert out["stock_rank"][0]["code"] == "1"
    assert out["stock_rank"][0]["overlap_hit_n"] == 2
    assert out["stock_rank"][0]["overlap_tier"] == "中重合"
    assert out["stock_tier_counts"]["中重合"] >= 1
    assert out["stock_tier_counts"]["孤立"] >= 1
    iso = [r for r in out["stock_rank"] if r["code"] == "4"][0]
    assert iso["overlap_tier"] == "孤立"
    by_theme = {t["theme"]: t for t in out["themes"]}
    assert by_theme["算力"]["stock_n"] == 2
    assert [s["code"] for s in by_theme["算力"]["stocks"]] == ["1", "2"]


def test_pipeline_theme_overlap_dedupes_stock_and_merges_pools():
    stocks = [
        {
            "code": "1",
            "name": "甲旧档",
            "theme": "算力",
            "score": 40,
            "priority": "P2",
            "lbts": 1,
            "suggest_cheng": 0.5,
            "pool": "观察",
            "_overlap_pool": "一进二",
        },
        {
            "code": "2",
            "name": "乙",
            "theme": "算力+机器人",
            "score": 50,
            "priority": "P1",
            "lbts": 2,
            "_overlap_pool": "二进三",
        },
        {
            "code": "1",
            "name": "甲新档",
            "theme": "算力+机器人",
            "score": 60,
            "priority": "P0",
            "lbts": 2,
            "suggest_cheng": 2,
            "pool": "可打",
            "_overlap_pool": "二进三",
        },
    ]

    out = build_pipeline_theme_overlap(stocks)

    assert out["stock_n"] == 2
    assert out["overlap_n"] == 2
    assert {theme["theme"] for theme in out["tags"]} == {"算力", "机器人"}
    leader = out["themes"][0]["stocks"][0]
    assert leader["code"] == "1"
    assert leader["name"] == "甲新档"
    assert leader["priority"] == "P0"
    assert leader["score"] == 60
    assert leader["pools"] == ["一进二", "二进三"]
