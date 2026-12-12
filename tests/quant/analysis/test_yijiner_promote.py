"""一进二基线 / 方案 A 纯函数单测。"""

from __future__ import annotations

import json

from quant.analysis.yijiner_promote import (
    apply_scheme_a,
    attach_payoff_from_bars,
    build_promote_events,
    build_theme_climate_by_date,
    compute_theme_seal_ranks,
    concept_overlap_for_day,
    enrich_events_with_em,
    enrich_events_with_fund,
    enrich_events_with_mined_mainline,
    enrich_events_with_theme_climate,
    enrich_events_with_theme_seal_rank,
    evaluate_day_rotation_climate,
    evaluate_theme_climate,
    exclude_pass,
    first_zt_bucket,
    load_theme_daily_board_series,
    load_theme_daily_mainlines,
    market_emotion,
    next_open_bucket,
    open_vs_limit_bucket,
    parse_hhmmss,
    payoff_stats,
    rate,
    seal_ratio_bucket,
    select_mined_mainline_themes,
    summarize_baseline,
    summarize_dual_objective,
)


def test_market_emotion_gates():
    ice = market_emotion([{"lbts": 1}] * 10)
    assert ice["emotion_gate"] == "退潮"
    assert ice["first_board_n"] == 10
    assert ice["height_board_n"] == 0
    assert ice["mid_board_n"] == 0
    assert ice["three_plus_board_n"] == 0
    hot = market_emotion([{"lbts": 1}] * 35 + [{"lbts": 5}] * 10)
    assert hot["max_lbts"] == 5
    assert hot["emotion_gate"] == "主升"
    assert hot["first_board_n"] == 35
    assert hot["height_board_n"] == 10
    assert hot["mid_board_n"] == 10
    assert hot["three_plus_board_n"] == 10
    assert hot["emotion_gate_reason"] == "高度5板且涨停45家，梯队厚度足够"
    mid = market_emotion([{"lbts": 1}] * 20 + [{"lbts": 3}] * 10)
    assert mid["emotion_gate"] == "震荡"
    assert mid["mid_board_n"] == 10
    assert mid["three_plus_board_n"] == 10
    assert mid["emotion_gate_reason"] == "高度3板·涨停30·连板占比33%，区间博弈"

    mixed = market_emotion([{"lbts": 1}, {"lbts": 2}, {"lbts": 3}, {"lbts": 0}, {}])
    assert mixed["first_board_n"] == 1
    assert mixed["height_board_n"] == 2
    assert mixed["mid_board_n"] == 2
    assert mixed["three_plus_board_n"] == 1

    sparse = market_emotion([{"lbts": 3}] * 20)
    assert sparse["emotion_gate"] == "退潮"
    assert sparse["emotion_gate_reason"] == "涨停仅20家，亏钱效应风险升高"


def test_concept_overlap_mainline():
    code_map = {
        "AAA": ["算力"],
        "BBB": ["算力"],
        "CCC": ["算力", "锂电"],
        "DDD": ["锂电"],
    }
    ov = concept_overlap_for_day(["AAA", "BBB", "CCC", "DDD"], code_map)
    assert ov["AAA"]["concept_zt_n"] == 3
    assert ov["AAA"]["is_mainline"] is True
    assert ov["DDD"]["concept_zt_n"] == 2
    assert ov["DDD"]["is_mainline"] is False


def test_build_promote_events_and_scheme_a():
    ladder = {
        "2026-11-24": [
            {
                "date": "2026-11-24",
                "code": "600001",
                "name": "主线甲",
                "lbts": 1,
                "board": "主板",
                "board_type": "换手板",
                "float_mv_yi": 40,
                "amount_wan": 80000,
            },
            {
                "date": "2026-11-24",
                "code": "600002",
                "name": "孤立乙",
                "lbts": 1,
                "board": "主板",
                "board_type": "换手板",
                "float_mv_yi": 40,
                "amount_wan": 50000,
            },
            {
                "date": "2026-11-24",
                "code": "600003",
                "name": "高度丙",
                "lbts": 5,
                "board": "主板",
                "board_type": "换手板",
                "float_mv_yi": 40,
                "amount_wan": 90000,
            },
            {
                "date": "2026-11-24",
                "code": "600004",
                "name": "一字丁",
                "lbts": 1,
                "board": "主板",
                "board_type": "一字板",
                "float_mv_yi": 40,
                "amount_wan": 10000,
            },
        ]
        + [
            {
                "date": "2026-11-24",
                "code": f"60{i:04d}",
                "name": f"填{i}",
                "lbts": 1,
                "board": "主板",
                "board_type": "换手板",
                "float_mv_yi": 30,
                "amount_wan": 30000,
            }
            for i in range(10, 50)
        ],
        "2026-11-25": [
            {"date": "2026-11-25", "code": "600001", "name": "主线甲", "lbts": 2},
            {"date": "2026-11-25", "code": "600002", "name": "孤立乙", "lbts": 1},
        ],
    }
    # Pad 主升 zt count: max_lb>=5 and zt>=40 are already satisfied by
    # the five-board sample and the many first-board samples.
    code_map = {
        "600001": ["主线题材"],
        "600003": ["主线题材"],
        "600010": ["主线题材"],
        "600011": ["主线题材"],
        "600002": ["独自概念"],
        "600004": ["主线题材"],
    }
    # add more codes on mainline concept so AAA-like stocks get >=3
    for i in range(10, 20):
        code_map[f"60{i:04d}"] = ["主线题材"]

    events = build_promote_events(
        ladder, ["2026-11-24", "2026-11-25"], code_to_concepts=code_map
    )
    assert all(e["date"] == "2026-11-24" for e in events)
    assert any(e["code"] == "600001" and e["promoted"] for e in events)
    assert any(e["code"] == "600002" and not e["promoted"] for e in events)
    assert all(e["code"] != "600003" for e in events)  # 高度板不进首板事件
    # emotion should be 主升 due to max_lbts=5 and many zt
    assert events[0]["emotion_gate"] == "主升"

    rows = apply_scheme_a(events, boards={"主板"})
    kept = [r for r in rows if r["scheme_a_keep"]]
    codes = {r["code"] for r in kept}
    assert "600001" in codes
    assert "600002" not in codes  # 孤立
    assert "600004" not in codes  # 一字

    ok, reason = exclude_pass(
        {
            "board": "主板",
            "board_type": "换手板",
            "is_isolated": False,
            "is_mainline": True,
            "float_mv_yi": 40,
            "emotion_gate": "退潮",
            "name": "X",
        },
        emotion_allow={"主升", "震荡"},
    )
    assert ok is False and reason == "情绪退潮"

    summary = summarize_baseline(events, rows)
    assert summary["baseline"]["n"] == rate(events)["n"]
    assert summary["scheme_a"]["n"] == len(kept)
    assert summary["scheme_a_lift_pp"] is not None or summary["scheme_a"]["n"] == 0


def test_parse_hhmmss_and_first_zt_bucket():
    assert parse_hhmmss("09:35:00") == 9 * 3600 + 35 * 60
    assert parse_hhmmss("093500") == 9 * 3600 + 35 * 60
    assert first_zt_bucket({"first_zt_time": "09:30:00"}) == "<=09:35"
    assert first_zt_bucket({"first_zt_time": "14:05:00"}) == ">=14:00"
    assert first_zt_bucket({}) == "未知"


def test_enrich_em_and_tail_board_exclude():
    events = [
        {
            "date": "2026-11-19",
            "code": "000711",
            "name": "京蓝科技",
            "board": "主板",
            "board_type": "换手板",
            "float_mv_yi": 40,
            "is_mainline": True,
            "is_isolated": False,
            "emotion_gate": "震荡",
            "promoted": False,
        }
    ]
    em = {
        "2026-11-19": [
            {
                "code": "000711",
                "theme": "环境治理",
                "first_zt_time": "13:25:45",
                "last_zt_time": "13:52:30",
                "break_count": 1,
                "fde": 100,
            },
            {
                "code": "000001",
                "theme": "环境治理",
                "first_zt_time": "09:40:00",
                "break_count": 0,
            },
            {
                "code": "000002",
                "theme": "环境治理",
                "first_zt_time": "09:50:00",
                "break_count": 0,
            },
        ],
    }
    enriched = enrich_events_with_em(events, em)
    assert enriched[0]["em_enriched"] is True
    assert enriched[0]["theme"] == "环境治理"
    assert enriched[0]["theme_zt_n"] == 3
    assert enriched[0]["is_theme_mainline"] is True
    ok, reason = exclude_pass(
        {**enriched[0], "first_zt_time": "14:10:00"},
        max_first_zt_sec=14 * 3600,
        require_mainline=False,
        drop_isolated=False,
    )
    assert ok is False and reason == "尾盘板"
    ok2, reason2 = exclude_pass(
        {**enriched[0], "break_count": 3},
        max_break_count=1,
        require_mainline=False,
        drop_isolated=False,
        max_first_zt_sec=None,
    )
    assert ok2 is False and reason2 == "多开板"


def test_payoff_and_fund_dual_objective():
    events = [
        {
            "date": "2026-11-24",
            "next_date": "2026-11-25",
            "code": "600001",
            "market": "sh",
            "name": "甲",
            "board": "主板",
            "board_type": "换手板",
            "limit_price": 10.0,
            "close": 10.0,
            "amount_wan": 10000.0,  # 1亿
            "promoted": True,
            "tradeable": True,
            "emotion_gate": "震荡",
            "is_mainline": True,
            "is_isolated": False,
        },
        {
            "date": "2026-11-24",
            "next_date": "2026-11-25",
            "code": "600002",
            "market": "sh",
            "name": "乙",
            "board": "主板",
            "board_type": "一字板",
            "limit_price": 20.0,
            "close": 20.0,
            "amount_wan": 10000.0,
            "promoted": False,
            "tradeable": False,
            "emotion_gate": "震荡",
            "is_mainline": True,
            "is_isolated": False,
        },
    ]
    # date_int,o,h,l,c,amt,vol
    bars = {
        ("sh", "600001"): [
            (20261124, 9.0, 10.0, 9.0, 10.0, 1e8, 1e6),
            (20261125, 10.5, 11.0, 10.2, 10.8, 1e8, 1e6),
        ],
        ("sh", "600002"): [
            (20261124, 20.0, 20.0, 20.0, 20.0, 1e8, 1e6),
            (20261125, 19.0, 19.5, 18.5, 18.8, 1e8, 1e6),
        ],
    }
    with_pay = attach_payoff_from_bars(events, bars)
    assert with_pay[0]["ret_close_pct"] == 8.0
    assert with_pay[0]["ret_open_pct"] == 5.0
    assert with_pay[0]["open_vs_limit"] == 0.9
    assert with_pay[0]["next_open_vs_buy"] == 1.05
    assert open_vs_limit_bucket(with_pay[0]) == "<95%"
    assert next_open_bucket(with_pay[0]) == "强开>=+5%"
    assert seal_ratio_bucket({"seal_ratio": 0.03}) == "<5%勉强"
    assert seal_ratio_bucket({"seal_ratio": 0.08}) == "5-10%强势"
    assert seal_ratio_bucket({"fde": 800, "amount_wan": 10000}) == "5-10%强势"
    assert with_pay[1]["tradeable"] is False
    ps = payoff_stats(with_pay, ret_key="ret_close_pct", only_tradeable=True)
    assert ps["n"] == 1 and ps["mean_pct"] == 8.0 and ps["win_rate"] == 1.0

    funded = enrich_events_with_fund(
        with_pay,
        {
            ("2026-11-24", "600001"): {
                # 800万 / 1亿成交 = 8% ≥ 5%
                "net_inflow": 1e7,
                "main_force_inflow": 8e6,
                "super_inflow": 5e6,
                "big_inflow": 3e6,
            },
            ("2026-11-24", "600002"): {
                "net_inflow": -1e6,
                "main_force_inflow": -8e5,
                "super_inflow": -5e5,
                "big_inflow": -3e5,
            },
        },
    )
    assert funded[0]["fund_confirm"] is True
    assert funded[0]["fund_main_over_amount"] == 0.08
    assert funded[1]["fund_confirm"] is False
    rows = apply_scheme_a(
        funded,
        require_mainline=False,
        drop_isolated=False,
        boards={"主板"},
        max_first_zt_sec=None,
        max_break_count=None,
    )
    dual = summarize_dual_objective(funded, rows)
    assert dual["dual"]["fund_confirm"]["promote"]["n"] == 1
    assert dual["dual"]["all"]["payoff_close"]["n"] == 2  # 含一字理论收益
    assert dual["dual"]["tradeable"]["payoff_close"]["n"] == 1


def test_mined_mainline_select_and_exclude():
    board = [
        {
            "label": "汽车零部",
            "zt_count": 8,
            "max_lbts": 3,
            "sum_amount_wan": 8e4,
            "stocks": [{"code": "605018"}, {"code": "300652"}],
        },
        {
            "label": "弱题材",
            "zt_count": 2,
            "max_lbts": 1,
            "sum_amount_wan": 1e4,
            "stocks": [{"code": "600999"}],
        },
        {
            "label": "通用设备",
            "zt_count": 5,
            "max_lbts": 2,
            "sum_amount_wan": 5e4,
            "stocks": [{"code": "601100"}],
        },
    ]
    themes = select_mined_mainline_themes(board, top_k=2, min_zt=3)
    assert [t["label"] for t in themes] == ["汽车零部", "通用设备"]
    height = select_mined_mainline_themes(
        board,
        top_k=3,
        min_zt=3,
        require_height=True,
    )
    assert all(t["max_lbts"] >= 2 for t in height)

    ml = {
        "2026-11-24": {
            "available": True,
            "labels": {"汽车零部", "通用设备"},
            "codes": {"605018", "300652", "601100"},
            "themes": themes,
        },
    }
    events = [
        {"date": "2026-11-24", "code": "300652", "theme": "汽车零部", "promoted": True},
        {"date": "2026-11-24", "code": "600999", "theme": "弱题材", "promoted": False},
        {"date": "2026-11-24", "code": "601200", "theme": "通用设备", "promoted": True},
    ]
    enriched = enrich_events_with_mined_mainline(events, ml)
    assert enriched[0]["in_mined_mainline"] is True
    assert enriched[0]["mined_mainline_via"] == "code"
    assert enriched[1]["in_mined_mainline"] is False
    assert enriched[2]["in_mined_mainline"] is True
    assert enriched[2]["mined_mainline_via"] == "theme"

    base = {
        "board": "主板",
        "board_type": "换手板",
        "is_isolated": False,
        "is_mainline": False,
        "float_mv_yi": 40,
        "emotion_gate": "震荡",
        "name": "X",
        "mined_mainline_available": True,
    }
    ok, reason = exclude_pass(
        {**base, "in_mined_mainline": False},
        require_mainline=False,
        drop_isolated=False,
        require_mined_mainline=True,
        max_first_zt_sec=None,
        max_break_count=None,
    )
    assert ok is False and reason == "非挖掘主线"
    ok2, _ = exclude_pass(
        {**base, "in_mined_mainline": True},
        require_mainline=False,
        drop_isolated=False,
        require_mined_mainline=True,
        max_first_zt_sec=None,
        max_break_count=None,
    )
    assert ok2 is True

    with_flags = []
    for src, keep_ret, fund_ok in (
        (enriched[0], 5.0, True),
        (enriched[1], -3.0, False),
    ):
        with_flags.append(
            {
                **src,
                "board": "主板",
                "board_type": "换手板",
                "emotion_gate": "震荡",
                "float_mv_yi": 40.0,
                "name": "X",
                "tradeable": True,
                "ret_close_pct": keep_ret,
                "fund_confirm": fund_ok,
            }
        )
    scheme = apply_scheme_a(
        with_flags,
        require_mainline=False,
        drop_isolated=False,
        require_mined_mainline=True,
        boards={"主板"},
        max_first_zt_sec=None,
        max_break_count=None,
    )
    dual = summarize_dual_objective(with_flags, scheme)
    assert dual["dual"]["mined_mainline"]["promote"]["n"] == 1
    assert dual["dual"]["scheme_a_and_mined"]["promote"]["n"] == 1
    assert sum(1 for r in scheme if r["scheme_a_keep"]) == 1


def test_theme_daily_loaders_and_climate_builder(tmp_path):
    valid_dir = tmp_path / "20261124"
    valid_dir.mkdir()
    payload = {
        "items": [
            {
                "label": "算力",
                "zt_count": 5,
                "max_lbts": 3,
                "sum_amount_wan": 50000,
                "stocks": [{"code": "600001"}],
            }
        ]
    }
    (valid_dir / "industry_board.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
    bad_dir = tmp_path / "20261125"
    bad_dir.mkdir()
    (bad_dir / "industry_board.json").write_text("{bad json", encoding="utf-8")

    loaded = load_theme_daily_mainlines(
        str(tmp_path), ["2026-11-24", "2026-11-25", "2026-11-26"]
    )
    good = loaded["2026-11-24"]
    assert good["available"] is True
    assert good["labels"] == {"算力"}
    assert good["codes"] == {"600001"}
    assert isinstance(good["path"], str)
    assert loaded["2026-11-25"]["available"] is False
    assert loaded["2026-11-26"]["available"] is False

    series = load_theme_daily_board_series(str(tmp_path), end_ymd="2026-11-26")
    assert [row["date"] for row in series] == ["2026-11-24", "2026-11-25"]
    assert [row["missing"] for row in series] == [False, True]
    assert (
        load_theme_daily_board_series(str(tmp_path / "absent"), end_ymd="2026-11-26")
        == []
    )

    climate = build_theme_climate_by_date(series[:1], ["2026-11-24", "2026-11-26"])
    assert climate["2026-11-24"]["available"] is True
    assert "算力" in climate["2026-11-24"]["themes"]
    assert climate["2026-11-26"]["available"] is False
    assert climate["2026-11-26"]["day"]["gate"] == "缺日榜"


def test_theme_seal_rank_earliest_vs_follower():
    """同题材含高度板：后封的首板应记为补涨。"""
    em_day = [
        {"code": "600001", "theme": "算力", "first_zt_time": "09:31:00", "lbts": 3},
        {"code": "600002", "theme": "算力", "first_zt_time": "09:45:00", "lbts": 1},
        {"code": "600003", "theme": "算力", "first_zt_time": "10:20:00", "lbts": 1},
        {"code": "600004", "theme": "算力", "first_zt_time": "13:10:00", "lbts": 1},
        {"code": "600010", "theme": "锂电", "first_zt_time": "09:50:00", "lbts": 1},
    ]
    ranks = compute_theme_seal_ranks(em_day)
    assert ranks["600001"]["theme_seal_rank"] == 1
    assert ranks["600002"]["theme_seal_rank"] == 2
    assert ranks["600003"]["theme_seal_rank"] == 3
    assert ranks["600004"]["theme_seal_rank"] == 4
    assert ranks["600010"]["theme_seal_rank"] == 1

    events = [
        {"date": "2026-11-24", "code": "600002", "theme": "算力", "promoted": True},
        {"date": "2026-11-24", "code": "600003", "theme": "算力", "promoted": False},
        {"date": "2026-11-24", "code": "600004", "theme": "算力", "promoted": False},
    ]
    enriched = enrich_events_with_theme_seal_rank(
        events,
        {"2026-11-24": em_day},
        early_max_rank=2,
    )
    assert enriched[0]["is_theme_early"] is True  # rank 2
    assert enriched[1]["is_theme_follower"] is True  # rank 3
    assert enriched[2]["theme_seal_rank"] == 4

    base = {
        "board": "主板",
        "board_type": "换手板",
        "is_isolated": False,
        "is_mainline": False,
        "float_mv_yi": 40,
        "emotion_gate": "震荡",
        "name": "X",
    }
    ok, reason = exclude_pass(
        {**base, "theme_seal_rank": 3},
        require_mainline=False,
        drop_isolated=False,
        require_theme_early=True,
        max_theme_seal_rank=2,
        max_first_zt_sec=None,
        max_break_count=None,
    )
    assert ok is False and reason == "题材补涨"
    ok2, _ = exclude_pass(
        {**base, "theme_seal_rank": 1},
        require_mainline=False,
        drop_isolated=False,
        require_theme_early=True,
        max_theme_seal_rank=2,
        max_first_zt_sec=None,
        max_break_count=None,
    )
    assert ok2 is True

    with_pay = []
    for e, ret in zip(enriched, (6.0, -2.0, -4.0), strict=False):
        with_pay.append(
            {
                **e,
                **base,
                "tradeable": True,
                "ret_close_pct": ret,
                "fund_confirm": False,
            }
        )
    scheme = apply_scheme_a(
        with_pay,
        require_mainline=False,
        drop_isolated=False,
        require_theme_early=True,
        max_theme_seal_rank=2,
        boards={"主板"},
        max_first_zt_sec=None,
        max_break_count=None,
    )
    dual = summarize_dual_objective(with_pay, scheme)
    assert dual["dual"]["theme_early"]["promote"]["n"] == 1
    assert dual["dual"]["theme_follower"]["promote"]["n"] == 2
    assert dual["dual"]["scheme_a_and_early"]["promote"]["n"] == 1


def test_theme_climate_gate_warmup_vs_fade():
    warm = evaluate_theme_climate(
        tag="连续",
        lifecycle="ferment",
        continuation_verdict="试探",
    )
    assert warm["allow"] is True and warm["gate"] == "升温连续"
    cont = evaluate_theme_climate(
        tag="新晋",
        lifecycle="ignite",
        continuation_verdict="延续优先",
    )
    assert cont["allow"] is True and cont["gate"] == "延续确认"
    fade = evaluate_theme_climate(
        tag="退潮",
        lifecycle="fade",
        continuation_verdict="假回流/退潮",
    )
    assert fade["allow"] is False and fade["gate"] == "退潮/一日游"
    daytrip = evaluate_theme_climate(
        tag="新晋",
        lifecycle="ignite",
        continuation_verdict="一日游",
    )
    assert daytrip["allow"] is False
    probe = evaluate_theme_climate(
        tag="新晋",
        lifecycle="ignite",
        continuation_verdict="试探",
    )
    assert probe["allow"] is False and probe["gate"] == "未确认"

    day_ok = evaluate_day_rotation_climate(
        {"stay": ["A", "B"], "exit": ["C"], "enter": ["D"]},
    )
    assert day_ok["allow"] is True
    day_bad = evaluate_day_rotation_climate(
        {"stay": [], "exit": ["A", "B", "C"], "enter": ["D"]},
    )
    assert day_bad["allow"] is False

    climate = {
        "2026-11-24": {
            "available": True,
            "day": {"allow": True, "gate": "接力升温"},
            "themes": {
                "算力": {
                    "tag": "连续",
                    "lifecycle": "ferment",
                    "lifecycle_zh": "发酵",
                    "continuation_verdict": "试探",
                    "continuation_score": 50,
                    "climate_allow": True,
                    "climate_gate": "升温连续",
                    "climate_reason": "连续+ferment",
                },
                "一日游题材": {
                    "tag": "新晋",
                    "lifecycle": "ignite",
                    "lifecycle_zh": "启动",
                    "continuation_verdict": "一日游",
                    "continuation_score": 20,
                    "climate_allow": False,
                    "climate_gate": "退潮/一日游",
                    "climate_reason": "一日游",
                },
            },
        },
    }
    events = [
        {"date": "2026-11-24", "code": "1", "theme": "算力", "promoted": True},
        {"date": "2026-11-24", "code": "2", "theme": "一日游题材", "promoted": False},
    ]
    enriched = enrich_events_with_theme_climate(events, climate)
    assert enriched[0]["climate_allow"] is True
    assert enriched[1]["theme_climate_gate"] == "退潮/一日游"
    assert enriched[1]["climate_allow"] is False

    base = {
        "board": "主板",
        "board_type": "换手板",
        "float_mv_yi": 40,
        "emotion_gate": "震荡",
        "name": "X",
        "climate_available": True,
        "day_climate_allow": True,
    }
    ok, reason = exclude_pass(
        {**base, "theme_climate_allow": False, "theme_climate_gate": "退潮/一日游"},
        require_mainline=False,
        drop_isolated=False,
        require_theme_climate=True,
        max_first_zt_sec=None,
        max_break_count=None,
    )
    assert ok is False and reason == "退潮/一日游"
    ok2, _ = exclude_pass(
        {**base, "theme_climate_allow": True, "theme_climate_gate": "升温连续"},
        require_mainline=False,
        drop_isolated=False,
        require_theme_climate=True,
        max_first_zt_sec=None,
        max_break_count=None,
    )
    assert ok2 is True

    flagged = [
        {**enriched[0], **base, "tradeable": True, "ret_close_pct": 4.0},
        {**enriched[1], **base, "tradeable": True, "ret_close_pct": -5.0},
    ]
    scheme = apply_scheme_a(
        flagged,
        require_mainline=False,
        drop_isolated=False,
        require_theme_climate=True,
        boards={"主板"},
        max_first_zt_sec=None,
        max_break_count=None,
    )
    dual = summarize_dual_objective(flagged, scheme)
    assert dual["dual"]["climate_allow"]["promote"]["n"] == 1
    assert dual["dual"]["climate_deny_fade"]["promote"]["n"] == 1
    assert dual["dual"]["scheme_a_and_climate"]["promote"]["n"] == 1
