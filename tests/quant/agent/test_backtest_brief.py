from __future__ import annotations

import pytest

from quant.agent.backtest_brief import _grade, build_backtest_brief
from quant.agent.bridge import BacktestConfig
from quant.agent.engine import ResearchReport
from quant.agent.roles.base import AnalystReport


def _report(**kwargs):
    return ResearchReport(
        symbol=kwargs.get("symbol", "002815"),
        analyst_reports=kwargs.get("analyst_reports")
        or [
            AnalystReport(
                role="market",
                summary="tech",
                confidence=0.7,
                signals=["short_term_uptrend"],
            ),
            AnalystReport(
                role="fundamentals",
                summary="fund",
                confidence=0.6,
                signals=["high_growth"],
            ),
        ],
        recommendation=kwargs.get("recommendation", "positive"),
        confidence=kwargs.get("confidence", 0.7),
        case=kwargs.get("case")
        or {
            "case_type": "theme_beta",
            "holding_horizon_days": 1,
            "kill_criteria": "题材退潮",
        },
        hypothesis=kwargs.get("hypothesis")
        or {
            "metric": "next_open_premium",
            "horizon_days": 1,
            "kill": "题材退潮或龙头破位",
        },
        synthesis=kwargs.get("synthesis") or {},
        data_quality=kwargs.get("data_quality")
        or {
            "bars": {"status": "ok"},
            "fundamentals": {"status": "ok"},
            "news": {"status": "ok"},
            "macro": {"status": "ok"},
        },
        strategy_playbook=kwargs.get("playbook")
        or {
            "action": "enter",
            "max_position_pct": 0.01,
            "kill_criteria": "题材退潮",
            "execution": {"t1_ops": {"headline": "T+1"}},
        },
    )


def test_horizon_mismatch_fails_scale_and_emits_upgrades():
    cfg = BacktestConfig(
        symbol="002815",
        strategy_type="dual_ma",
        strategy_params={"short": 5, "long": 20, "cash": 100000},
        factor_weights={"revenue_growth": 0.5},
        risk_constraints={
            "max_position_pct": 0.0056,
            "stop_loss_pct": 0.05,
            "annual_volatility": 0.78,
            "max_drawdown": 0.66,
        },
        holding_horizon=1,
        entry_condition="题材生命周期非退潮",
        invalidation="主题退潮",
        benchmark="theme:PCB",
        case_type="theme_beta",
    )
    brief = build_backtest_brief(
        cfg,
        report=_report(),
        playbook=_report().strategy_playbook,
    )
    assert brief["mode"] == "research_audit"
    assert brief["grade"] in ("B", "C", "F")
    dim_map = {d["id"]: d for d in brief["dims"]}
    assert dim_map["horizon_scale"]["ok"] is False
    assert dim_map["t1_gap"]["ok"] is False
    assert any(u["id"] == "horizon_engine_gate" for u in brief["upgrades"])
    assert "研究" in brief["verdict"] or "回测" in brief["verdict"]


def test_short_breakout_after_gate_passes_scale_dims():
    cfg = BacktestConfig(
        symbol="002815",
        strategy_type="breakout",
        strategy_params={
            "lookback_high": 5,
            "lookback_low": 3,
            "volume_mult": 1.2,
            "cash": 100000,
        },
        factor_weights={"revenue_growth": 0.5},
        risk_constraints={
            "max_position_pct": 0.0,
            "action": "watch",
            "annual_volatility": 0.78,
        },
        holding_horizon=1,
        case_type="theme_beta",
        invalidation="主题退潮",
        meta={
            "primary_acceptance": "t1_replay",
            "horizon_engine_gate": {"triggered": True},
        },
    )
    pb = {
        "action": "watch",
        "kill_criteria": "题材退潮",
        "research_scale": {
            "envelope_floor_hit": True,
            "bt_question": "gap_limit_fail_rate",
        },
        "_bt_meta": cfg.meta,
    }
    brief = build_backtest_brief(cfg, report=_report(playbook=pb), playbook=pb)
    dim_map = {d["id"]: d for d in brief["dims"]}
    assert dim_map["horizon_scale"]["ok"] is True
    assert dim_map["t1_gap"]["ok"] is True
    assert dim_map["conflict"]["ok"] is True
    assert dim_map["envelope"]["ok"] is True


def test_veto_is_blocked_grade_f():
    cfg = BacktestConfig(
        symbol="600000",
        strategy_type="",
        holding_horizon=1,
        case_type="risk_off",
        risk_constraints={"action": "veto", "max_position_pct": 0.0},
        invalidation="风险回避",
    )
    pb = {"action": "veto", "kill_criteria": "风险回避"}
    brief = build_backtest_brief(
        cfg,
        report=_report(
            case={"case_type": "risk_off"},
            playbook=pb,
            recommendation="negative",
            hypothesis={"metric": "path_pnl", "horizon_days": 1, "kill": "风险回避"},
        ),
        playbook=pb,
    )
    assert brief["grade"] == "F"
    assert brief["readiness"] == "blocked"
    assert brief["executable"] is False


def test_aligned_event_can_reach_ready_band():
    cfg = BacktestConfig(
        symbol="600519",
        strategy_type="breakout",
        strategy_params={
            "lookback_high": 20,
            "lookback_low": 10,
            "volume_mult": 1.5,
            "cash": 100000,
        },
        holding_horizon=5,
        case_type="event",
        risk_constraints={"max_position_pct": 0.08, "stop_loss_pct": 0.05},
        invalidation="窗口结束或证伪标题",
        entry_condition="催化窗口内突破",
    )
    brief = build_backtest_brief(
        cfg,
        report=_report(
            case={"case_type": "event", "holding_horizon_days": 5},
            hypothesis={
                "metric": "path_pnl",
                "horizon_days": 5,
                "kill": "窗口结束或证伪标题",
            },
            playbook={"action": "enter", "max_position_pct": 0.08},
            recommendation="positive",
            confidence=0.55,
        ),
        playbook={"action": "enter", "max_position_pct": 0.08},
    )
    assert brief["grade"] in ("A", "B")
    assert brief["readiness"] in ("ready", "conditional")
    assert (
        any(
            "事件" in (u["title"] + u["body"]) or u["id"] == "event_sample_cut"
            for u in brief["upgrades"]
        )
        or brief["grade"] == "A"
    )


def test_missing_hypothesis_conflict_and_evidence_gap_fail_dimensions():
    cfg = BacktestConfig(
        symbol="600519",
        strategy_type="dual_ma",
        strategy_params={"short": 5, "long": 20, "cash": 100000},
        holding_horizon=5,
        case_type="trend",
        risk_constraints={"max_position_pct": 0.08},
    )
    report = _report(
        case={"case_type": "trend", "holding_horizon_days": 5},
        hypothesis={"metric": "", "horizon_days": 5, "kill": ""},
        synthesis={"conflicts": [{"name": "方向分歧"}]},
        data_quality={"news": {"status": "stale"}},
        playbook={"action": "enter"},
        confidence=0.7,
    )

    brief = build_backtest_brief(cfg, report=report, playbook={"action": "enter"})

    dims = {item["id"]: item for item in brief["dims"]}
    assert dims["hypothesis"]["ok"] is False
    assert dims["conflict"]["ok"] is False
    assert dims["evidence"]["ok"] is False
    upgrade_ids = {item["id"] for item in brief["upgrades"]}
    assert "add_metric" in upgrade_ids
    assert "kill_executable" in upgrade_ids
    assert "conflict_bind" in upgrade_ids
    assert "dq_to_scale" in upgrade_ids


def test_small_envelope_with_high_volatility_fails():
    cfg = BacktestConfig(
        symbol="600519",
        strategy_type="breakout",
        strategy_params={"lookback_high": 20, "lookback_low": 10},
        holding_horizon=5,
        case_type="event",
        risk_constraints={"max_position_pct": 0.01, "annual_volatility": 0.6},
    )

    brief = build_backtest_brief(cfg, report=_report(), playbook={"action": "enter"})

    dims = {item["id"]: item for item in brief["dims"]}
    assert dims["envelope"]["ok"] is False
    assert any(item["id"] == "envelope_floor" for item in brief["upgrades"])


@pytest.mark.parametrize(
    ("dims", "expected"),
    [
        ([], "F"),
        ([{"id": "factor_legit", "ok": True, "score": 1.0, "weight": 1.0}], "A"),
        ([{"id": "horizon_scale", "ok": False, "score": 0.0, "weight": 1.0}], "C"),
        (
            [
                {"id": "factor_legit", "ok": True, "score": 1.0, "weight": 7.0},
                {"id": "evidence", "ok": False, "score": 0.0, "weight": 3.0},
            ],
            "B",
        ),
        (
            [
                {"id": "factor_legit", "ok": True, "score": 1.0, "weight": 1.0},
                {"id": "evidence", "ok": False, "score": 0.0, "weight": 1.0},
            ],
            "C",
        ),
    ],
)
def test_grade_thresholds(dims, expected):
    assert _grade(dims, action="enter", strategy="dual_ma") == expected
