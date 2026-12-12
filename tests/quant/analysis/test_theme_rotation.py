"""题材轮动标签边界单测。"""

from __future__ import annotations

from quant.analysis.theme_rotation import (
    TAG_CONTINUOUS,
    TAG_FADE,
    TAG_NEW,
    TAG_RETURN,
    apply_fund_flow_metrics,
    apply_persistence_metrics,
    build_persistence,
    build_rotation,
    build_rotation_stage,
    compute_fund_flow_metrics,
    compute_persistence_metrics,
    daily_items_from_event_nodes,
    gap_count,
    label_rotation,
    max_streak,
    turnover_pct,
)


def test_label_new():
    assert label_rotation([False, False, True]) == TAG_NEW
    assert label_rotation([True]) == TAG_NEW


def test_label_continuous():
    assert label_rotation([True, True, True]) == TAG_CONTINUOUS
    assert label_rotation([False, True, True]) == TAG_CONTINUOUS


def test_label_return():
    # 出现 → 缺席 → 再现
    assert label_rotation([True, False, True]) == TAG_RETURN
    assert label_rotation([True, True, False, True]) == TAG_RETURN


def test_label_fade():
    assert label_rotation([True, True, False]) == TAG_FADE
    assert label_rotation([True, False]) == TAG_FADE


def test_build_rotation_missing_dates_and_tags():
    boards = [
        {
            "date": "2026-11-11",
            "items": [
                {"label": "算力", "zt_count": 5, "max_lbts": 3},
                {"label": "家电", "zt_count": 3, "max_lbts": 2},
            ],
        },
        {"date": "2026-11-12", "items": [], "missing": True},
        {
            "date": "2026-11-13",
            "items": [
                {"label": "算力", "zt_count": 4, "max_lbts": 2},
                {"label": "机器人", "zt_count": 6, "max_lbts": 4},
            ],
        },
    ]
    rot = build_rotation(boards, top_n_track=10)
    assert rot["ok"] is True
    assert "2026-11-12" in rot["missing_dates"]
    assert rot["degraded"] is True
    by = {t["label"]: t for t in rot["themes"]}
    # 缺日记 False：算力 True,False,True → 回流
    assert by["算力"]["tag"] == TAG_RETURN
    assert by["机器人"]["tag"] == TAG_NEW
    assert by["家电"]["tag"] == TAG_FADE
    assert rot["tag_summary"][TAG_NEW] >= 1


def test_fade_by_rank_drop():
    boards = [
        {
            "date": "2026-11-10",
            "items": [{"label": "芯片", "zt_count": 10, "max_lbts": 5}],  # rank 1
        },
        {
            "date": "2026-11-11",
            "items": (
                [{"label": f"X{i}", "zt_count": 1, "max_lbts": 1} for i in range(16)]
                + [{"label": "芯片", "zt_count": 1, "max_lbts": 1}]
            ),
        },
    ]
    rot = build_rotation(boards, top_n_track=30, fade_rank_threshold=15)
    chip = next(t for t in rot["themes"] if t["label"] == "芯片")
    assert chip["tag"] == TAG_FADE


def test_max_streak():
    assert max_streak([True, True, False, True, True, True]) == 3
    assert max_streak([False, False]) == 0
    assert max_streak([True]) == 1


def test_turnover_pct_and_daily_sort_uses_turnover():
    assert abs(turnover_pct(22921.42, 41.49) - 5.5246) < 0.01
    assert turnover_pct(0, 10) is None
    nodes = [
        {
            "label": "低换手多股",
            "count": 3,
            "max_lbts": 2,
            "stocks": [
                {"code": "000001", "turnover_pct": 2.0, "amount_wan": 1000},
                {"code": "000002", "turnover_pct": 2.0, "amount_wan": 1000},
                {"code": "000003", "turnover_pct": 2.0, "amount_wan": 1000},
            ],
        },
        {
            "label": "高换手同数",
            "count": 3,
            "max_lbts": 2,
            "stocks": [
                {
                    "code": "000011",
                    "turnover_pct": 12.0,
                    "amount_wan": 5000,
                    "board_type": "换手板",
                },
                {
                    "code": "000012",
                    "turnover_pct": 10.0,
                    "amount_wan": 4000,
                    "board_type": "换手板",
                },
                {"code": "000013", "turnover_pct": 8.0, "amount_wan": 3000},
            ],
        },
    ]
    items = daily_items_from_event_nodes(nodes)
    assert items[0]["label"] == "高换手同数"
    assert items[0]["avg_turnover"] > items[1]["avg_turnover"]
    assert items[0]["hsl_board_n"] == 2


def test_build_persistence_longest_in_top10():
    """主线=Top10 内连续天数最长，不是单日最热。"""
    boards = []
    for i, d in enumerate(["2026-11-10", "2026-11-11", "2026-11-12", "2026-11-13"]):
        items = [{"label": "主线", "zt_count": 3, "max_lbts": 2}]  # 每天都在
        # 噪音题材只亮一天但当日更热
        if i == 3:
            items = [
                {"label": "一日游", "zt_count": 20, "max_lbts": 5},
                {"label": "主线", "zt_count": 3, "max_lbts": 2},
            ]
        boards.append({"date": d, "items": items})
    out = build_persistence(boards, top_n=10)
    assert out["ok"] is True
    assert out["strongest"]["label"] == "主线"
    assert out["strongest"]["streak"] == 4
    assert out["strongest"]["max_streak"] == 4
    assert out["active_leader"]["label"] == "主线"
    # 一日游当日更热，但最长连续只有 1
    by = {t["label"]: t for t in out["themes"]}
    assert by["一日游"]["streak"] == 1
    assert by["主线"]["days_in_top"] == 4
    assert out["themes"][0]["label"] == "主线"
    assert by["主线"]["persist_score"] > by["一日游"]["persist_score"]


def test_gap_count_and_persist_score_formulas():
    present = [True, True, False, True, True, True]
    assert gap_count(present) == 1
    assert gap_count([False, False]) == 0
    assert gap_count([True, True, True]) == 0

    # 连续高位 + 名次改善 → 高分
    strong = compute_persistence_metrics(
        present_hist=[True, True, True, True, True],
        rank_hist=[5, 4, 3, 2, 1],
        zt_count_hist=[4, 5, 6, 7, 8],
        top_n=10,
    )
    weak = compute_persistence_metrics(
        present_hist=[True, False, False, False, True],
        rank_hist=[9, None, None, None, 10],
        zt_count_hist=[1, None, None, None, 1],
        top_n=10,
    )
    assert strong["persist_score"] > weak["persist_score"]
    assert strong["continuity"] > weak["continuity"]
    assert strong["momentum"] > 0.5  # 名次从 5→1
    assert strong["persist_formula"].startswith("0.40C")

    # 资金确认加权：正流入抬升 F 与总分
    with_fund = apply_persistence_metrics(
        {
            "present_hist": [True, True, True, True],
            "rank_hist": [3, 3, 2, 2],
            "zt_count_hist": [3, 3, 4, 4],
            "net_inflow_hist": [2e8, 3e8, 1e8, 4e8],
        },
        top_n=10,
    )
    assert with_fund["fund_available"] is True
    assert with_fund["fund_confirm"] > 0.7
    assert "0.18F" in with_fund["persist_formula"]
    assert with_fund["rank_delta_hist"][-1] == 0  # 2→2
    assert with_fund["fund_confirm_hist"][0] is True


def test_fund_flow_metrics_inflow_beats_outflow():
    strong = compute_fund_flow_metrics(
        net_inflow_hist=[2e8, 3e8, 4e8, 5e8, 6e8, 5e8],
        large_force_hist=[1.5e8, 2e8, 3e8, 4e8, 4e8, 3e8],
        present_hist=[True, True, True, True, True, True],
        fund_source_hist=["em_exact"] * 6,
    )
    weak = compute_fund_flow_metrics(
        net_inflow_hist=[-2e8, -1e8, -3e8, -2e8, -4e8, -1e8],
        large_force_hist=[-1e8, -0.5e8, -2e8, -1e8, -3e8, -0.5e8],
        present_hist=[True, True, True, True, True, True],
        fund_source_hist=["em_exact"] * 6,
    )
    assert strong["fund_score"] is not None
    assert strong["fund_score"] > weak["fund_score"]
    assert strong["fund_mag"] > 0.5
    assert weak["fund_mag"] < 0.5
    assert strong["fund_pos_streak"] >= 3
    assert "0.28Mag" in strong["fund_formula"]

    empty = compute_fund_flow_metrics(net_inflow_hist=[None, None])
    assert empty["fund_score"] is None

    row = apply_fund_flow_metrics(
        {
            "net_inflow_hist": [1e8, 2e8, None, 3e8],
            "large_force_hist": [0.8e8, 1e8, None, 2e8],
            "present_hist": [True, True, False, True],
            "fund_source_hist": ["em_exact", "em_soft", None, "tdx_proxy"],
            "tag": "连续",
            "streak": 3,
            "lifecycle": "ferment",
        }
    )
    assert row["fund_obs_n"] == 3
    assert row["fund_exact_n"] == 1
    assert row["net_delta_hist"][1] == 1e8
    assert row.get("continuation_verdict")


def test_build_rotation_stage_enter_exit_handoff():
    boards = [
        {
            "date": "2026-11-10",
            "items": [
                {"label": "算力", "zt_count": 5},
                {"label": "家电", "zt_count": 4},
                {"label": "银行", "zt_count": 3},
            ],
        },
        {
            "date": "2026-11-11",
            "items": [
                {"label": "算力", "zt_count": 6},
                {"label": "机器人", "zt_count": 5},
                {"label": "家电", "zt_count": 2},
            ],
        },
        {
            "date": "2026-11-12",
            "items": [
                {"label": "机器人", "zt_count": 8},
                {"label": "算力", "zt_count": 4},
                {"label": "传媒", "zt_count": 3},
            ],
        },
    ]
    stage = build_rotation_stage(boards, top_k=3)
    assert stage["ok"] is True
    assert stage["n"] == 3
    d1 = stage["days"][1]
    assert "机器人" in d1["enter"]
    assert "银行" in d1["exit"]
    assert "算力" in d1["stay"]
    handoff = stage["handoff"]
    assert handoff["asof_date"] == "2026-11-12"
    assert "算力" in handoff["carry"] or "机器人" in handoff["carry"]
    assert "传媒" in handoff["intrude"]
    assert "家电" in handoff["drop"]
    # 细节字段：高度/名次
    assert handoff["intrude_detail"][0]["label"] == "传媒"
    assert handoff["intrude_detail"][0]["rank_now"] == 3
    assert handoff["drop_detail"][0]["label"] == "家电"
    assert handoff["drop_detail"][0]["rank_prev"] == 3
    # build_rotation 应附带 rotation_stage
    rot = build_rotation(boards, top_n_track=3)
    assert rot.get("rotation_stage", {}).get("ok") is True


def test_handoff_sorted_by_height_not_raw_order():
    """承接/新进/掉出成员不变，卡内按高度排序。"""
    boards = [
        {
            "date": "2026-11-10",
            "items": [
                {"label": "弱留守", "zt_count": 2, "max_lbts": 1},
                {"label": "强留守", "zt_count": 8, "max_lbts": 4},
                {"label": "将掉高位", "zt_count": 6, "max_lbts": 3},
                {"label": "将掉低位", "zt_count": 3, "max_lbts": 1},
            ],
        },
        {
            "date": "2026-11-11",
            "items": [
                {"label": "强留守", "zt_count": 7, "max_lbts": 4},
                {"label": "强新进", "zt_count": 9, "max_lbts": 3},
                {"label": "弱新进", "zt_count": 3, "max_lbts": 1},
                {"label": "弱留守", "zt_count": 2, "max_lbts": 1},
            ],
        },
    ]
    stage = build_rotation_stage(boards, top_k=4, handoff_n=3)
    h = stage["handoff"]
    # 成员集合
    assert set(h["carry"]) == {"强留守", "弱留守"}
    assert set(h["intrude"]) == {"强新进", "弱新进"}
    assert set(h["drop"]) == {"将掉高位", "将掉低位"}
    # 排序：强者在前
    assert h["carry"][0] == "强留守"
    assert h["intrude"][0] == "强新进"
    assert h["drop"][0] == "将掉高位"
    assert h["carry_detail"][0]["height"] == 4
    assert (
        h["intrude_detail"][0]["height_score"] >= h["intrude_detail"][1]["height_score"]
    )


def test_continuation_verdict_day_trip_vs_mainline():
    from quant.analysis.theme_continuation import (
        VERDICT_CONTINUE,
        VERDICT_DAY_TRIP,
        VERDICT_FALSE_RETURN,
        VERDICT_MAINLINE,
        VERDICT_PROBE,
        apply_continuation_verdict,
        label_continuation_verdict,
    )

    day_trip = label_continuation_verdict(
        tag="新晋",
        streak=1,
        lifecycle="ignite",
        fund_cons=0.30,
        fund_struct=0.35,
        fund_fmom=0.5,
        fund_align=0.3,
        fund_pos_streak=1,
        fund_available=True,
        net_inflow_hist=[2e8],
        large_force_hist=[-1e8],
    )
    assert day_trip["continuation_verdict"] == VERDICT_DAY_TRIP
    assert day_trip["continuation_score"] <= 35.0

    mainline = label_continuation_verdict(
        tag="连续",
        streak=4,
        lifecycle="ferment",
        rank=2,
        top_n=10,
        fund_cons=0.70,
        fund_struct=0.65,
        fund_fmom=0.60,
        fund_align=0.70,
        fund_pos_streak=3,
        fund_available=True,
        net_inflow_hist=[1e8, 2e8, 3e8, 2e8],
        large_force_hist=[0.8e8, 1e8, 2e8, 1.5e8],
    )
    assert mainline["continuation_verdict"] == VERDICT_MAINLINE
    assert mainline["continuation_score"] >= 65.0

    cont = label_continuation_verdict(
        tag="连续",
        streak=3,
        lifecycle="ignite",
        fund_cons=0.60,
        fund_struct=0.55,
        fund_fmom=0.5,
        fund_align=0.50,
        fund_pos_streak=2,
        fund_available=True,
        net_inflow_hist=[1e8, 1e8, 2e8],
        large_force_hist=[0.5e8, 0.6e8, 1e8],
    )
    assert cont["continuation_verdict"] == VERDICT_CONTINUE

    false_r = label_continuation_verdict(
        tag="回流",
        streak=1,
        lifecycle="reclaim",
        fund_cons=0.30,
        fund_struct=0.30,
        fund_fmom=0.4,
        fund_align=0.3,
        fund_pos_streak=0,
        fund_available=True,
        net_inflow_hist=[-1e8, -2e8],
        large_force_hist=[-0.5e8, -1e8],
    )
    assert false_r["continuation_verdict"] == VERDICT_FALSE_RETURN

    # 新晋但正流入已连续≥2 且 Cons 尚可 → 试探（未达延续门槛）
    probe = label_continuation_verdict(
        tag="新晋",
        streak=1,
        lifecycle="ignite",
        fund_cons=0.60,
        fund_struct=0.55,
        fund_fmom=0.5,
        fund_align=0.5,
        fund_pos_streak=2,
        fund_available=True,
        net_inflow_hist=[1e8, 1.2e8],
        large_force_hist=[0.8e8, 0.9e8],
    )
    assert probe["continuation_verdict"] == VERDICT_PROBE

    # 连续但资金一般 → 试探
    probe2 = label_continuation_verdict(
        tag="连续",
        streak=3,
        lifecycle="ferment",
        fund_cons=0.40,
        fund_struct=0.45,
        fund_fmom=0.5,
        fund_align=0.40,
        fund_pos_streak=1,
        fund_available=True,
        net_inflow_hist=[1e8, -0.5e8, 0.2e8],
        large_force_hist=[0.5e8, -0.2e8, 0.1e8],
    )
    assert probe2["continuation_verdict"] == VERDICT_PROBE

    row = apply_continuation_verdict(
        {
            "tag": "连续",
            "streak": 3,
            "lifecycle": "ferment",
            "rank": 1,
            "fund_cons": 0.7,
            "fund_struct": 0.65,
            "fund_fmom": 0.6,
            "fund_align": 0.7,
            "fund_pos_streak": 3,
            "fund_score": 70,
            "net_inflow_hist": [1e8, 2e8, 3e8],
            "large_force_hist": [1e8, 1e8, 2e8],
        }
    )
    assert row["continuation_verdict"] == VERDICT_MAINLINE
