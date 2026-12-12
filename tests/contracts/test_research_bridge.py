"""Contracts for the research-to-backtest bridge."""

from __future__ import annotations

import pytest

from quant.agent.bridge import BacktestConfig, ResearchToBacktestBridge
from quant.agent.engine import ResearchReport
from quant.agent.roles.base import AnalystReport


def _make_report(
    articles: list[AnalystReport], symbol: str = "600519",
) -> ResearchReport:
    return ResearchReport(
        symbol=symbol,
        analyst_reports=articles,
        recommendation="positive",
        confidence=0.8,
    )


def _market_report(signals: list[str]) -> AnalystReport:
    return AnalystReport(role="market", summary="tech", confidence=0.7, signals=signals)


def _fundamentals_report(signals: list[str]) -> AnalystReport:
    return AnalystReport(
        role="fundamentals", summary="fund", confidence=0.6, signals=signals,
    )


def _risk_report(data: dict) -> AnalystReport:
    return AnalystReport(role="risk", summary="risk", confidence=0.8, data=data)


class TestBacktestConfig:
    def test_frozen(self):
        config = BacktestConfig(symbol="600519", strategy_type="dual_ma")
        with pytest.raises(AttributeError):
            config.symbol = "X"

    def test_validate_ok(self):
        config = BacktestConfig(
            symbol="600519", strategy_type="dual_ma",
            strategy_params={"cash": 100000},
        )
        assert config.validate() == []

    def test_validate_missing_symbol(self):
        config = BacktestConfig(symbol="", strategy_type="dual_ma")
        assert "missing symbol" in config.validate()

    def test_validate_missing_strategy(self):
        config = BacktestConfig(symbol="600519", strategy_type="")
        assert "missing strategy_type" in config.validate()

    def test_validate_rejects_unknown_strategy(self):
        config = BacktestConfig(
            symbol="600519",
            strategy_type="not_registered",
            strategy_params={"cash": 100000},
        )
        assert config.validate() == ["missing strategy_type"]

    def test_validate_rejects_invalid_factor_and_risk_ranges(self):
        config = BacktestConfig(
            symbol="600519",
            strategy_type="dual_ma",
            strategy_params={"cash": 100000},
            factor_weights={"pe_ratio": 1.5},
            risk_constraints={"max_position_pct": 1.5, "stop_loss_pct": -0.1},
        )
        errors = config.validate()
        assert "factor weight out of range: pe_ratio" in errors
        assert "max_position_pct must be in (0, 1]" in errors
        assert "stop_loss_pct must be in [0, 1]" in errors


class TestBridgeStrategyExtraction:
    def test_uptrend_to_dual_ma(self):
        bridge = ResearchToBacktestBridge()
        report = _make_report([_market_report(["short_term_uptrend"])])
        config = bridge.generate_config(report)
        assert config.strategy_type == "dual_ma"

    def test_near_high_to_breakout(self):
        bridge = ResearchToBacktestBridge()
        report = _make_report([_market_report(["near_high"])])
        config = bridge.generate_config(report)
        assert config.strategy_type == "breakout"
        assert config.strategy_params["lookback_high"] == 20
        assert config.strategy_params["lookback_low"] == 10
        assert config.strategy_params["volume_mult"] == 1.5

    def test_near_low_to_boll_squeeze(self):
        bridge = ResearchToBacktestBridge()
        report = _make_report([_market_report(["near_low"])])
        config = bridge.generate_config(report)
        assert config.strategy_type == "boll_squeeze"

    def test_no_signal_produces_no_executable_config(self):
        bridge = ResearchToBacktestBridge()
        report = _make_report([_market_report(["unknown_signal"])])
        config = bridge.generate_config(report)
        assert config.strategy_type == ""
        assert config.strategy_params == {}
        assert config.factor_weights == {}
        assert config.risk_constraints == {}


class TestBridgeFactorExtraction:
    def test_undervalued_pe(self):
        bridge = ResearchToBacktestBridge()
        report = _make_report([
            _market_report(["short_term_uptrend"]),
            _fundamentals_report(["undervalued_low_pe"]),
        ])
        config = bridge.generate_config(report)
        assert "pe_ratio" in config.factor_weights

    def test_strong_roe(self):
        bridge = ResearchToBacktestBridge()
        report = _make_report([
            _market_report(["short_term_uptrend"]),
            _fundamentals_report(["strong_profitability", "high_growth"]),
        ])
        config = bridge.generate_config(report)
        assert "roe" in config.factor_weights
        assert "revenue_growth" in config.factor_weights

    def test_no_fundamentals_gives_empty(self):
        bridge = ResearchToBacktestBridge()
        report = _make_report([_market_report(["short_term_uptrend"])])
        config = bridge.generate_config(report)
        assert config.factor_weights == {}


class TestBridgeRiskExtraction:
    def test_risk_constraints(self):
        bridge = ResearchToBacktestBridge()
        risk_data = {
            "suggested_max_position_pct": 0.15,
            "suggested_stop_loss_pct": 0.07,
            "annual_volatility": 0.35,
            "max_drawdown": 0.22,
        }
        report = _make_report([
            _market_report(["short_term_uptrend"]),
            _risk_report(risk_data),
        ])
        config = bridge.generate_config(report)
        assert config.risk_constraints["max_position_pct"] == 0.15
        assert config.risk_constraints["stop_loss_pct"] == 0.07
        assert config.risk_constraints["annual_volatility"] == 0.35

    def test_no_risk_analyst_gives_defaults(self):
        bridge = ResearchToBacktestBridge()
        report = _make_report([_market_report(["short_term_uptrend"])])
        config = bridge.generate_config(report)
        assert config.risk_constraints["max_position_pct"] == 0.10
        assert config.risk_constraints["stop_loss_pct"] == 0.05


class TestBridgeHorizonEngineGate:
    def test_short_horizon_forbids_dual_ma(self):
        bridge = ResearchToBacktestBridge()
        report = ResearchReport(
            symbol="002199",
            analyst_reports=[_market_report(["short_term_uptrend"])],
            recommendation="positive",
            confidence=0.7,
            case={"case_type": "theme_beta", "holding_horizon_days": 1},
            hypothesis={
                "metric": "next_open_premium", "horizon_days": 1, "kill": "退潮",
            },
            strategy_playbook={
                "action": "enter",
                "tradeable": True,
                "holding_horizon_days": 1,
                "max_position_pct": 0.08,
                "kill_criteria": "退潮",
            },
        )
        config = bridge.generate_config(report)
        assert config.strategy_type == "breakout"
        assert config.strategy_params.get("lookback_high") == 5
        assert config.meta.get("horizon_engine_gate", {}).get("triggered") is True
        assert "horizon_engine_gate" in (config.meta.get("upgrades_applied") or [])
        assert config.meta.get("kill_rules")
        assert config.meta.get("acceptance_legs")

    def test_factor_meta_is_filter_layer(self):
        bridge = ResearchToBacktestBridge()
        report = _make_report([
            _market_report(["short_term_uptrend"]),
            _fundamentals_report(["high_growth"]),
        ])
        config = bridge.generate_config(report)
        assert "revenue_growth" in config.factor_weights
        assert (config.meta.get("factor_meta") or {}).get("revenue_growth", {}).get(
            "layer"
        ) == "filter"


class TestBridgeFullPipeline:
    def test_full_report_with_all_roles(self):
        bridge = ResearchToBacktestBridge()
        report = _make_report([
            _market_report(["short_term_uptrend", "near_high"]),
            _fundamentals_report(["undervalued_low_pe", "strong_profitability"]),
            _risk_report({
                "suggested_max_position_pct": 0.12,
                "suggested_stop_loss_pct": 0.04,
            }),
        ])

        config = bridge.generate_config(report)

        assert config.strategy_type in ("dual_ma", "breakout")
        assert "pe_ratio" in config.factor_weights or "roe" in config.factor_weights
        assert config.risk_constraints["max_position_pct"] == 0.12
        assert config.validate() == []
        assert config.symbol == "600519"

    def test_empty_report_produces_no_default_config(self):
        bridge = ResearchToBacktestBridge()
        report = _make_report([])
        config = bridge.generate_config(report)
        assert config.symbol == "600519"
        assert config.strategy_type == ""
        assert config.strategy_params == {}
        assert config.factor_weights == {}
        assert config.risk_constraints == {}


class TestBridgeExecutionGuards:
    def test_conflicts_force_watch_and_observe_only(self):
        report = _make_report([_market_report(["short_term_uptrend"])])
        report.synthesis = {"conflicts": [{"topic": "direction"}]}
        report.strategy_playbook = {
            "action": "enter",
            "tradeable": True,
            "max_position_pct": 0.20,
        }

        config = ResearchToBacktestBridge().generate_config(report)

        assert config.strategy_type == "dual_ma"
        assert config.risk_constraints["action"] == "watch"
        assert config.risk_constraints["tradeable"] is False
        assert config.risk_constraints["conflict_bound"] is True
        assert config.risk_constraints["max_position_pct"] == 0.20
        assert config.meta["observe_only"] is True
        assert config.meta["bt_question"] == "gap_limit_fail_rate"
        assert config.meta["conflicts_n"] == 1
        assert "conflict_bind" in config.meta["upgrades_applied"]

    def test_veto_disables_strategy_and_preserves_audit_fields(self):
        report = _make_report([
            _market_report(["short_term_uptrend"]),
            _fundamentals_report(["high_growth"]),
        ])
        report.case = {"case_type": "event", "theme_label": "题材A"}
        report.strategy_playbook = {
            "action": "veto",
            "tradeable": False,
            "max_position_pct": 0.0,
            "kill_criteria": "风险回避",
            "entry_rules": ["规则一", "规则二", "规则三", "规则四"],
        }

        config = ResearchToBacktestBridge().generate_config(report)

        assert config.strategy_type == ""
        assert config.strategy_params == {}
        assert config.factor_weights == {}
        assert config.risk_constraints["action"] == "veto"
        assert config.entry_condition == "规则一；规则二；规则三"
        assert config.invalidation == "风险回避"
        assert config.benchmark == "theme:题材A"

    def test_envelope_floor_keeps_strategy_for_observation(self):
        report = _make_report([_market_report(["near_high"])])
        report.strategy_playbook = {
            "action": "enter",
            "tradeable": True,
            "research_scale": {"envelope_floor_hit": True},
        }

        config = ResearchToBacktestBridge().generate_config(report)

        assert config.strategy_type == "breakout"
        assert config.risk_constraints["tradeable"] is False
        assert config.meta["observe_only"] is True
        assert config.meta["bt_question"] == "gap_limit_fail_rate"
        assert "envelope_floor" in config.meta["upgrades_applied"]
