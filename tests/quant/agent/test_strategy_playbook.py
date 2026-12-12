"""Contracts for strategy playbook gates / structure universe / T+1 envelope."""

from __future__ import annotations

import pytest

from quant.agent.engine import ResearchEngine
from quant.agent.roles import (
    FundamentalsAnalyst,
    MacroAnalyst,
    MarketAnalyst,
    NewsAnalyst,
    RiskAnalyst,
)
from quant.agent.roles.base import ResearchContext
from quant.agent.strategy_playbook import (
    apply_auction_band,
    apply_open_gap_filter,
    build_strategy_playbook,
    build_structure_universe,
    compute_path_pnl,
    continuity_tier,
    detect_one_day_tour,
    evaluate_eligibility_gates,
    evaluate_gates,
    fund_soft_align,
    half_day_weak,
    resolve_universe_names,
)


def test_structure_universe_leader_core():
    uni, roles = build_structure_universe(
        "002843",
        theme_ctx={
            "leader_code": "002843",
            "core": ["000811", "001306", "002046", "999999"],
            "universe_tradeable": ["002843", "000811", "001306", "002046"],
        },
        case={"structure_role": "leader"},
    )
    assert uni[0] == "002843"
    assert roles["002843"] == "leader"
    assert "000811" in uni
    assert len(uni) <= 3  # leader + ≤2 core


def test_structure_universe_follower_keeps_only_primary():
    universe, roles = build_structure_universe(
        "600000",
        theme_ctx={
            "leader_code": "002843",
            "core": ["000811", "001306"],
            "universe_tradeable": ["002046"],
        },
        case={"structure_role": "follower"},
    )

    assert universe == ["600000"]
    assert roles["600000"] == "follower"
    assert roles["002843"] == "leader"


def test_structure_universe_supports_dict_core_and_tradeable_append():
    universe, roles = build_structure_universe(
        "600000",
        theme_ctx={
            "leader": {"code": "002843"},
            "core": [{"code": "000811"}, "001306", {"code": None}],
            "universe_tradeable": ["002046", "000811"],
        },
        case={"structure_role": "core"},
        max_core=4,
    )

    assert universe == ["600000", "002843", "000811", "001306", "002046"]
    assert roles["002843"] == "leader"
    assert roles["000811"] == "core"
    assert roles["002046"] == "core"


def test_structure_universe_non_numeric_primary_falls_back_to_symbol():
    universe, roles = build_structure_universe("ABC")

    assert universe == ["ABC"]
    assert roles["ABC"] == "standalone"


def test_universe_names_from_theme_ctx():
    names = resolve_universe_names(
        ["002199", "002815", "603386"],
        theme_ctx={
            "leader_code": "002199",
            "leader_name": "东晶电子",
            "stock_names": {"002815": "崇达技术", "603386": "骏亚科技"},
        },
        primary="002815",
    )
    assert names["002199"] == "东晶电子"
    assert names["002815"] == "崇达技术"
    assert names["603386"] == "骏亚科技"

    pb = build_strategy_playbook(
        "002815",
        soft_stance="positive",
        case={
            "structure_role": "core",
            "lifecycle": "ferment",
            "case_type": "theme_beta",
        },
        theme_ctx={
            "theme_name": "PCB",
            "structure_role": "core",
            "leader_code": "002199",
            "leader_name": "东晶电子",
            "core": ["002815", "603386"],
            "stock_names": {"002815": "崇达技术", "603386": "骏亚科技"},
            "fund_pos_streak": 2,
            "leader_only": False,
        },
        position_envelope={"max_position_pct": 0.1, "holding_horizon_days": 1},
    )
    assert pb.universe_names.get("002199") == "东晶电子"
    assert "崇达技术" in (pb.universe_names.get("002815") or "")


def test_resolve_universe_names_respects_source_precedence():
    names = resolve_universe_names(
        ["002199", "600000", "600001", "600002"],
        theme_ctx={
            "stock_names": {"002199": "显式映射"},
            "universe_names": {"002199": "后续映射", "600000": "中军映射"},
            "stock_name": "主标名称",
            "leader": {"code": "002199", "name": "龙头名称"},
            "leader_name": "后备龙头",
            "core": [{"code": "600001", "name": "核心名称"}],
            "core_members": [
                {"code": "600001", "name": "重复名称"},
                {"code": "600002", "name": "补充名称"},
            ],
        },
        primary="600000",
    )

    assert names == {
        "002199": "后续映射",
        "600000": "中军映射",
        "600001": "核心名称",
        "600002": "补充名称",
    }


def test_resolve_universe_names_board_fallback_and_failure(monkeypatch):
    calls = {}

    def fake_board(asof, **kwargs):
        calls["asof"] = asof
        calls.update(kwargs)
        return {
            "items": [
                {"symbol": "002199", "name": "日更新名"},
                {"symbol": "600000", "theme_ctx": {"stock_name": "日更主标"}},
            ],
        }

    monkeypatch.setattr(
        "quant.analysis.research_daily.load_daily_board", fake_board,
    )
    theme_ctx = {"stock_names": {"002199": "显式映射"}, "asof": "2026-01-30"}

    names = resolve_universe_names(["002199", "600000"], theme_ctx=theme_ctx)

    assert names == {"002199": "显式映射", "600000": "日更主标"}
    assert calls == {
        "asof": "2026-01-30", "fallback_latest": True, "enrich_names": True,
    }

    def failing_board(*_args, **_kwargs):
        raise RuntimeError("board unavailable")

    monkeypatch.setattr(
        "quant.analysis.research_daily.load_daily_board", failing_board,
    )
    assert resolve_universe_names(
        ["002199", "600000"], theme_ctx=theme_ctx,
    ) == {"002199": "显式映射"}


def test_follower_hard_veto():
    gates = evaluate_eligibility_gates(
        case={"structure_role": "follower", "lifecycle": "ferment"},
        theme_ctx={"theme_name": "半导体"},
    )
    hard = {g.name: g for g in gates if g.severity == "hard"}
    assert hard["structure_role"].ok is False


@pytest.mark.parametrize(
    ("theme_ctx", "expected_ok", "severity", "detail"),
    [
        ({"fund_pos_streak": 0}, False, "hard", "连续日=0"),
        ({"fund_pos_streak": 1}, True, "soft", "仅 1 日"),
        ({"fund_pos_streak": 2}, True, "soft", "连续 2 日"),
        ({"fund_score": 39}, False, "hard", "fund_score=39"),
        ({"fund_score": 40}, True, "soft", "fund_score=40"),
        ({}, True, "soft", "跳过"),
    ],
)
def test_fund_continuity_gate_branches(
    theme_ctx, expected_ok, severity, detail,
):
    gates = evaluate_eligibility_gates(theme_ctx=theme_ctx)

    gate = next(item for item in gates if item.name == "fund_continuity")
    assert gate.ok is expected_ok
    assert gate.severity == severity
    assert detail in gate.detail


def test_one_day_tour_is_inferred_from_fund_history():
    gates = evaluate_eligibility_gates(
        theme_ctx={"net_inflow_hist": [-1e8, 5e8], "asof_index": 1},
    )

    gate = next(item for item in gates if item.name == "fund_continuity")
    assert gate.ok is False
    assert gate.severity == "hard"
    assert "一日游" in gate.detail


def test_unknown_lifecycle_and_standalone_role_degrade_to_soft():
    gates = evaluate_eligibility_gates(
        case={"lifecycle": "unknown", "structure_role": "standalone"},
    )

    by_name = {gate.name: gate for gate in gates}
    assert by_name["lifecycle"].ok is True
    assert by_name["lifecycle"].severity == "soft"
    assert "未识别" in by_name["lifecycle"].detail
    assert by_name["structure_role"].ok is True
    assert by_name["structure_role"].severity == "soft"


def test_negative_stance_scales_not_veto():
    """研究 negative 不再硬否决，仅缩放仓位。"""
    pb = build_strategy_playbook(
        "600103",
        soft_stance="negative",
        case={
            "structure_role": "leader",
            "lifecycle": "ferment",
            "case_type": "theme_beta",
        },
        theme_ctx={
            "theme_name": "光通信",
            "leader_code": "600103",
            "core": ["000001"],
            "fund_pos_streak": 2,
        },
        position_envelope={"max_position_pct": 0.12, "holding_horizon_days": 3},
    )
    assert pb.tradeable is True
    assert pb.action == "reduce"
    assert pb.size_mult == 0.4
    assert pb.max_position_pct > 0
    assert pb.eligibility.get("ok") is True
    assert pb.research_scale.get("scale_action") == "light"
    assert "eligibility" in pb.to_dict()
    assert "execution" in pb.to_dict()
    assert "next_open_premium" in pb.metrics


def test_conflict_binds_to_watch():
    """冲突未收口 → 强制观望，禁止 executable。"""
    pb = build_strategy_playbook(
        "000628",
        soft_stance="conflict",
        case={
            "structure_role": "leader",
            "lifecycle": "ferment",
            "case_type": "theme_beta",
        },
        theme_ctx={
            "theme_name": "华为算力",
            "leader_code": "000628",
            "core": ["002001", "002002"],
            "fund_pos_streak": 2,
        },
        position_envelope={"max_position_pct": 0.10, "holding_horizon_days": 5},
    )
    assert pb.tradeable is False
    assert pb.action == "watch"
    assert pb.research_scale.get("scale_action") == "watch"
    assert any("冲突" in (g.detail or "") for g in pb.gates)
    assert len(pb.universe) >= 1


def test_envelope_floor_forces_watch():
    pb = build_strategy_playbook(
        "002199",
        soft_stance="positive",
        case={
            "structure_role": "leader",
            "lifecycle": "ferment",
            "case_type": "theme_beta",
        },
        theme_ctx={
            "theme_name": "PCB",
            "leader_code": "002199",
            "fund_pos_streak": 2,
            "fund_score": 60,
        },
        position_envelope={"max_position_pct": 0.01, "holding_horizon_days": 1},
    )
    # 1% * role * mult 仍可能 < 2% 下限 → 观望
    if pb.max_position_pct < 0.02 or pb.research_scale.get("envelope_floor_hit"):
        assert pb.action == "watch"
        assert pb.tradeable is False
        assert pb.research_scale.get("bt_question") == "gap_limit_fail_rate"


def test_fade_lifecycle_hard_fail():
    pb = build_strategy_playbook(
        "600715",
        soft_stance="positive",
        case={"structure_role": "leader", "lifecycle": "fade"},
        theme_ctx={"theme_name": "NFT", "leader_code": "600715", "fund_pos_streak": 2},
    )
    assert pb.action == "veto"
    assert pb.tradeable is False
    assert pb.eligibility.get("ok") is False


def test_one_day_tour_detection_and_veto():
    hist = [-1e8, 5e8]  # yesterday neg, today pos → 一日游
    assert detect_one_day_tour(hist, asof_index=1) is True
    assert detect_one_day_tour([1e8, 2e8], asof_index=1) is False
    pb = build_strategy_playbook(
        "600715",
        soft_stance="positive",
        case={"structure_role": "leader", "lifecycle": "ignite"},
        theme_ctx={
            "theme_name": "NFT",
            "leader_code": "600715",
            "one_day_tour": True,
        },
    )
    assert pb.one_day_tour is True
    assert pb.action == "veto"
    assert pb.tradeable is False


def test_open_gap_role_thresholds():
    ok, reason = apply_open_gap_filter(0.06, role="leader")
    assert ok is False
    assert "leader" in reason
    ok2, _ = apply_open_gap_filter(0.06, role="core")
    assert ok2 is True  # core soft=6%
    ok3, _ = apply_open_gap_filter(0.09, role="core")
    assert ok3 is False


def test_half_day_weak_proxy():
    weak, why = half_day_weak(
        open_premium=0.04,
        high_premium=0.08,
        close_premium=0.01,
    )
    assert weak is True
    assert why


def test_evaluate_gates_compat_no_research_hard_veto():
    gates = evaluate_gates(
        soft_stance="negative",
        case={"structure_role": "leader", "lifecycle": "ferment"},
        theme_ctx={"fund_pos_streak": 3},
    )
    hard_fail = [g for g in gates if g.severity == "hard" and not g.ok]
    assert not any(g.name == "research_veto" for g in hard_fail)


def test_fund_soft_align_and_tier():
    assert fund_soft_align(-4e8)["skip"] is True
    assert fund_soft_align(-1e8)["size_mult"] == 0.5
    assert fund_soft_align(1e8)["ok"] is True
    assert (
        fund_soft_align(-1e8, net_inflow_hist=[-1e8, -2e8], asof_index=1)["skip"]
        is True
    )
    proxy = fund_soft_align(None, fund_pos_streak=2, fund_score=66)
    assert proxy["ok"] is True
    assert proxy["reason"] == "fund_pos_streak=2"
    assert fund_soft_align(None)["reason"] == "fund_unknown"
    a = continuity_tier(rank=3, streak=4, persist_score=60)
    assert a["tier"] == "A" and a["size_mult"] == 1.0
    b = continuity_tier(rank=8, streak=2, persist_score=50)
    assert b["tier"] == "B"
    c = continuity_tier(rank=9, streak=2, persist_score=30)
    assert c["tier"] == "C"


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"fund_pos_streak": 0}, (False, True, 0.0, "fund_pos_streak=0")),
        ({"fund_pos_streak": 1}, (True, False, 0.5, "fund_pos_streak=1")),
        ({"fund_pos_streak": "bad"}, (False, True, 0.0, "fund_pos_streak=0")),
        ({"fund_score": 39}, (False, True, 0.0, "fund_score=39")),
        ({"fund_score": "bad"}, (True, False, 1.0, "fund_score=50")),
    ],
)
def test_fund_soft_align_proxy_boundaries(kwargs, expected):
    result = fund_soft_align(None, **kwargs)

    actual = (
        result["ok"], result["skip"], result["size_mult"], result["reason"],
    )
    assert actual == expected


def test_fund_soft_align_outflow_threshold_is_strict():
    result = fund_soft_align(-3e8, outflow_hard=-3e8)

    assert result["ok"] is True
    assert result["skip"] is False
    assert result["size_mult"] == 0.5
    assert result["reason"] == "fund_soft_outflow"


def test_auction_band_and_path_pnl():
    sweet = apply_auction_band(0.02, tier="B")
    assert sweet["ok"] and sweet["mode"] == "sweet"
    strong = apply_auction_band(0.05, tier="B")
    assert strong["ok"] is False and strong["allow_core_substitute"] is True
    extreme = apply_auction_band(0.08, tier="A")
    assert extreme["ok"] is False
    weak_a = apply_auction_band(-0.03, tier="A")
    assert weak_a["ok"] is False and weak_a["reason"] == "weak_open_skip"
    # -0.5% 仍在甜区（sweet_lo=-1%）
    assert apply_auction_band(-0.005, tier="B")["mode"] == "sweet"
    path = compute_path_pnl(
        open_premium=0.01,
        high_premium=0.08,
        low_premium=-0.01,
        close_premium=0.03,
    )
    assert path["exit"] == "mfe_take"
    assert path["path_pnl"] == 0.05
    stop = compute_path_pnl(
        open_premium=0.01,
        high_premium=0.02,
        low_premium=-0.08,
        close_premium=-0.05,
    )
    assert stop["exit"] == "mae_stop"


def test_playbook_surfaces_fund_and_last_open():
    pb = build_strategy_playbook(
        "000811",
        soft_stance="positive",
        case={
            "structure_role": "core",
            "lifecycle": "ferment",
            "case_type": "theme_beta",
            "last_open_premium": 0.012,
            "last_bar_date": "2026-11-27",
        },
        theme_ctx={
            "theme_name": "通用设备",
            "structure_role": "core",
            "fund_pos_streak": 2,
            "fund_score": 66,
            "leader_only": False,
        },
        position_envelope={"max_position_pct": 0.12, "holding_horizon_days": 1},
    )
    fa = pb.eligibility.get("fund_align") or {}
    assert fa.get("fund_pos_streak") == 2
    assert fa.get("fund_score") == 66
    assert fa.get("reason") != "fund_unknown"
    assert pb.execution.get("last_open_premium") == 0.012
    assert pb.execution.get("auction_mode") == "sweet"


def test_t1_ops_has_phased_playbook():
    pb = build_strategy_playbook(
        "000811",
        soft_stance="positive",
        case={
            "structure_role": "core",
            "lifecycle": "ferment",
            "case_type": "theme_beta",
            "last_open_premium": 0.003,
            "last_bar_date": "2026-11-27",
            "kill_criteria": "主题退潮或跌破题材龙头同日低点；梯队掉队",
        },
        theme_ctx={
            "theme_name": "通用设备",
            "structure_role": "core",
            "fund_pos_streak": 2,
            "fund_score": 66,
            "leader_code": "002843",
            "core": ["000811"],
        },
        position_envelope={"max_position_pct": 0.09, "holding_horizon_days": 1},
    )
    ops = (pb.execution or {}).get("t1_ops") or {}
    assert ops.get("headline")
    phases = {p["id"]: p for p in (ops.get("phases") or [])}
    for key in ("pre", "auction", "open", "intraday", "exit"):
        assert key in phases
        assert phases[key]["steps"]
    assert any("甜区" in s for s in phases["auction"]["steps"])
    assert any("5%" in s for s in phases["intraday"]["steps"])
    assert any("中军" in s for s in phases["open"]["steps"])
    assert ops.get("checklist")
    assert any("【竞价】" in r for r in (pb.entry_rules or []))


def test_engine_emits_strategy_playbook():
    bars = [{"date": f"2026-01-{i + 1:02d}", "close": 100 + i * 0.3} for i in range(30)]
    ctx = ResearchContext(
        symbol="002843",
        bars=bars,
        news=[{"title": "行业政策加持"}],
        fundamentals={
            "pe_ratio": 18,
            "pb_ratio": 3,
            "roe": 12,
            "revenue_growth": 8,
            "debt_to_equity": 40,
        },
        macro={"cpi_yoy": 0.5, "pmi": 50.5, "lpr_1y": 3.0},
        factor_values={"mom_20": 0.02},
        case={
            "case_type": "theme_beta",
            "structure_role": "leader",
            "theme_label": "通用设备",
            "lifecycle": "ferment",
            "holding_horizon_days": 3,
            "kill_criteria": "题材退潮",
            "role_weights": {
                "market": 0.25,
                "risk": 0.25,
                "news": 0.2,
                "fundamentals": 0.15,
                "macro": 0.15,
            },
        },
        theme_ctx={
            "theme_name": "通用设备",
            "leader_code": "002843",
            "core": ["000811", "001306"],
            "lifecycle": "ferment",
            "fund_pos_streak": 2,
        },
    )
    report = ResearchEngine(
        [
            MarketAnalyst(),
            FundamentalsAnalyst(),
            NewsAnalyst(),
            MacroAnalyst(),
            RiskAnalyst(),
        ],
        debate_rounds=0,
    ).research(ctx)
    assert report.strategy_playbook
    assert report.strategy_playbook.get("action") in (
        "enter",
        "reduce",
        "veto",
        "watch",
    )
    assert "gates" in report.strategy_playbook
    assert "eligibility" in report.strategy_playbook
    assert "research_scale" in report.strategy_playbook
    assert report.synthesis.get("strategy_playbook")
