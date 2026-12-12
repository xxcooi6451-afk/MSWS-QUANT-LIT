"""日标签 V2 单测。"""

from __future__ import annotations

from quant.analysis.daily_elite_labels import (
    build_daily_elite_labels,
    format_labels_markdown,
    infer_day_climate_from_stage,
    infer_effect,
    infer_emotion_stage,
    infer_trade_mode,
    pick_dragon_id,
    position_cap_cheng,
    trial_single_cap_cheng,
)


def test_emotion_stage_mapping():
    assert infer_emotion_stage(max_lbts=2, zt_count=20, emotion_gate="退潮") == "主跌"
    assert (
        infer_emotion_stage(
            max_lbts=5,
            zt_count=50,
            emotion_gate="主升",
        )
        == "主升"
    )
    assert (
        infer_emotion_stage(
            max_lbts=7,
            zt_count=40,
            emotion_gate="震荡",
        )
        == "主升"
    )
    assert (
        infer_emotion_stage(
            max_lbts=3,
            zt_count=35,
            emotion_gate="震荡",
            day_climate_gate="平淡可做",
        )
        == "低位试错"
    )
    assert (
        infer_emotion_stage(
            max_lbts=4,
            zt_count=40,
            emotion_gate="震荡",
        )
        == "高位震荡"
    )


def test_effect_and_mode():
    assert infer_effect(emotion_gate="退潮") == "恐慌"
    assert infer_effect(emotion_gate="主升", promote_proxy=0.3) == "赚钱"
    assert infer_trade_mode(emotion_stage="主跌", effect="恐慌") == "空仓"
    assert infer_trade_mode(emotion_stage="主升", effect="赚钱") == "龙头"
    assert infer_trade_mode(emotion_stage="低位试错", effect="中性") == "切换"
    assert infer_trade_mode(emotion_stage="高位震荡", effect="中性") == "补涨"


def test_dragon_unique_and_tie():
    d = pick_dragon_id(
        [
            {"code": "1", "name": "A", "lbts": 5, "theme": "算力"},
            {"code": "2", "name": "B", "lbts": 3},
        ]
    )
    assert d["code"] == "1" and d["unique"] is True and d["lbts"] == 5

    d2 = pick_dragon_id(
        [
            {"code": "600002", "name": "B", "lbts": 4},
            {"code": "600001", "name": "A", "lbts": 4, "theme": "AI"},
        ]
    )
    assert d2["unique"] is False
    assert d2["code"] == "600001"  # 并列取代码序
    assert len(d2["codes"]) == 2


def test_position_caps():
    assert position_cap_cheng("主跌", "恐慌") == 1.0
    assert position_cap_cheng("低位试错", "中性") == 2.0
    assert position_cap_cheng("主升", "赚钱") == 8.0
    assert trial_single_cap_cheng("低位试错") == 2.0
    assert trial_single_cap_cheng("主跌") == 0.0


def test_build_and_markdown():
    rows = [
        {"code": f"60{i:04d}", "lbts": 1, "board_type": "换手板"} for i in range(40)
    ] + [
        {
            "code": "600999",
            "name": "龙",
            "lbts": 6,
            "theme": "主线",
            "board_type": "换手板",
        }
    ]
    lab = build_daily_elite_labels(rows, date="2026-11-26")
    assert lab["emotion_stage"] == "主升"
    assert lab["trade_mode"] == "龙头"
    assert lab["dragon_id"]["code"] == "600999"
    assert lab["position_cap_cheng"] >= 6.0
    assert lab["first_board_n"] == 40
    assert lab["mid_board_n"] == 1
    assert lab["three_plus_board_n"] == 1
    assert "高度6板且涨停41家" in lab["emotion_gate_reason"]
    md = format_labels_markdown(lab)
    assert "emotion_stage" in md and "600999" in md


def test_empty_ladder_fails_closed():
    labels = build_daily_elite_labels([], date="2026-11-26")

    assert labels["emotion_stage"] == "主跌"
    assert labels["trade_mode"] == "空仓"
    assert labels["effect"] == "恐慌"
    assert labels["position_cap_cheng"] == 1.0
    assert labels["trial_single_cap_cheng"] == 0.0
    assert labels["dragon_id"]["codes"] == []
    assert labels["promote_proxy"] is None
    assert labels["break_rate"] is None
    assert "trade_mode：**空仓**" in format_labels_markdown(labels)


def test_day_climate_deny_precedes_positive_proxies():
    assert (
        infer_emotion_stage(
            max_lbts=4,
            zt_count=40,
            emotion_gate="震荡",
            day_climate_gate="交接退潮",
        )
        == "主跌"
    )
    assert (
        infer_effect(
            emotion_gate="震荡",
            day_climate_gate="交接退潮",
            promote_proxy=0.3,
        )
        == "恐慌"
    )
    assert infer_trade_mode(emotion_stage="高位震荡", effect="恐慌") == "空仓"


def test_break_rate_inference_and_explicit_override():
    rows = [
        {"code": "600001", "lbts": 4, "board_type": "炸板"},
        {"code": "600002", "lbts": 1, "broke": True},
        {"code": "600003", "lbts": 1, "board_type": "换手板"},
        {"code": "600004", "lbts": 1, "board_type": "换手板"},
    ]
    emotion = {
        "max_lbts": 4,
        "zt_count": 4,
        "emotion_gate": "震荡",
        "promote_proxy": 0.2,
    }

    inferred = build_daily_elite_labels(rows, emotion=emotion)
    assert inferred["break_rate"] == 0.5
    assert inferred["effect"] == "恐慌"
    assert inferred["trade_mode"] == "空仓"

    overridden = build_daily_elite_labels(rows, emotion=emotion, break_rate=0.1)
    assert overridden["break_rate"] == 0.1
    assert overridden["effect"] == "中性"
    assert overridden["trade_mode"] == "补涨"


def test_day_climate_from_stage_branches():
    previous = {"date": "2026-11-25", "stay": [], "enter": [], "exit": []}

    fade = infer_day_climate_from_stage(
        {
            "days": [
                previous,
                {
                    "date": "2026-11-26",
                    "stay": ["A"],
                    "enter": ["B"],
                    "exit": ["C", "D", "E"],
                },
            ]
        }
    )
    assert fade["day_climate_gate"] == "交接退潮"
    assert fade["stats"]["asof_date"] == "2026-11-26"

    warming = infer_day_climate_from_stage(
        {
            "days": [
                previous,
                {
                    "date": "2026-11-26",
                    "stay": ["A", "B"],
                    "enter": ["C", "D", "E"],
                    "exit": [],
                },
            ]
        }
    )
    assert warming["day_climate_gate"] == "升温接力"

    quiet = infer_day_climate_from_stage(
        {
            "days": [
                previous,
                {
                    "date": "2026-11-26",
                    "stay": ["A", "B", "C", "D", "E"],
                    "enter": ["F"],
                    "exit": [],
                },
            ]
        }
    )
    assert quiet["day_climate_gate"] == "平淡可做"

    neutral = infer_day_climate_from_stage(
        {
            "days": [
                previous,
                {
                    "date": "2026-11-26",
                    "stay": ["A", "B"],
                    "enter": ["C", "D"],
                    "exit": ["E", "F"],
                },
            ]
        }
    )
    assert neutral["day_climate_gate"] == ""
    assert neutral["reason"].endswith("气候中性")


def test_day_climate_from_stage_requires_two_valid_days():
    insufficient = infer_day_climate_from_stage(
        {
            "days": [
                {"date": "2026-11-25", "missing": True},
                {"date": "2026-11-26", "stay": ["A"]},
            ]
        }
    )
    assert insufficient == {
        "day_climate_gate": "",
        "reason": "交接样本不足",
        "stats": {},
    }
    assert infer_day_climate_from_stage(None) == insufficient
