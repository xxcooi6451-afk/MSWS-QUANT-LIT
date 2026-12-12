"""组合引擎结果装配的测试（engine_summary + engine_types，此前 0% 覆盖）。"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from quant.portfolio.engine_summary import (
    append_nav,
    build_metrics,
    build_result,
    factor_activity,
)
from quant.portfolio.engine_types import ExecutionSetup, PortfolioResult


def _setup(close=(10.0, 11.0), ledger=None, risk_chain=None):
    return SimpleNamespace(
        sids=("A",),
        bars_map={"A": [{"close": c} for c in close]},
        ledger=ledger,
        risk_chain=risk_chain,
    )


def _execution(cash=1000.0, shares=None, nav=None, trades=None,
               cancelled=None, rejected=None, ledger=None, risk_chain=None):
    return SimpleNamespace(
        cash=cash,
        shares=shares if shares is not None else {"A": 0},
        setup=_setup(ledger=ledger, risk_chain=risk_chain),
        nav=nav if nav is not None else [],
        trades=trades if trades is not None else [],
        cancelled=cancelled if cancelled is not None else [],
        rejected=rejected if rejected is not None else [],
    )


class TestFactorActivity:
    def test_no_trades_yields_empty_stats(self):
        activity = factor_activity([])
        assert activity["entries"] == {}
        assert activity["exits"] == {}
        assert activity["entry_ratio"] == {}

    def test_single_named_entry_factor(self):
        activity = factor_activity(
            [{"side": "buy", "entry_factor": "mom", "qty": 100}])
        assert activity["entries"] == {"mom": 1}
        assert activity["entry_qty"] == {"mom": 100.0}
        assert activity["entry_ratio"] == {"mom": 1.0}

    def test_weighted_factors_are_split_by_quantity(self):
        activity = factor_activity(
            [{"side": "buy", "entry_factors": {"a": 60, "b": 40}}])
        assert activity["entries"] == {"a": 1, "b": 1}
        assert activity["entry_qty"] == {"a": 60.0, "b": 40.0}
        assert activity["entry_qty_ratio"] == {"a": 0.6, "b": 0.4}

    def test_sell_side_uses_exit_factors(self):
        activity = factor_activity(
            [{"side": "sell", "exit_factor": "rev", "qty": 50}])
        assert activity["exits"] == {"rev": 1}
        assert activity["exit_qty"] == {"rev": 50.0}
        assert activity["exit_qty_ratio"] == {"rev": 1.0}

    def test_counts_accumulate_across_trades(self):
        activity = factor_activity([
            {"side": "buy", "entry_factor": "f", "qty": 10},
            {"side": "buy", "entry_factor": "f", "qty": 20},
            {"side": "buy", "entry_factor": "g", "qty": 30},
        ])
        assert activity["entries"] == {"f": 2, "g": 1}
        assert activity["entry_qty"] == {"f": 30.0, "g": 30.0}
        assert activity["entry_ratio"] == {"f": 0.6667, "g": 0.3333}

    def test_unknown_side_is_ignored(self):
        activity = factor_activity(
            [{"side": "hold", "entry_factor": "x", "qty": 1}])
        assert activity["entries"] == {}

    def test_trade_without_factor_is_ignored(self):
        activity = factor_activity([{"side": "buy", "qty": 100}])
        assert activity["entries"] == {}


class TestAppendNav:
    def test_adds_holdings_marked_at_close(self):
        execution = _execution(cash=500.0, shares={"A": 100})
        append_nav(execution, "2024-01-03", 1)      # close=11 -> 500 + 1100
        assert execution.nav == [{"date": "2024-01-03", "value": 1600.0}]

    def test_cash_only_portfolio(self):
        execution = _execution(cash=250.0, shares={"A": 0})
        append_nav(execution, "2024-01-02", 0)
        assert execution.nav[0]["value"] == 250.0

    def test_appends_in_call_order(self):
        execution = _execution(cash=0.0, shares={"A": 0})
        append_nav(execution, "d1", 0)
        append_nav(execution, "d2", 1)
        assert [row["date"] for row in execution.nav] == ["d1", "d2"]


class TestBuildMetrics:
    def test_plain_execution_has_no_metrics(self):
        assert build_metrics(_execution()) == {}

    def test_ledger_equity_is_included(self):
        ledger = SimpleNamespace(snapshot=lambda: {"equity": 1234.0})
        assert build_metrics(_execution(ledger=ledger))["ledger_equity"] == 1234.0

    def test_rejected_only_when_risk_chain_present(self):
        assert "rejected" not in build_metrics(_execution(rejected=[{"x": 1}]))
        metrics = build_metrics(
            _execution(risk_chain=object(), rejected=[{"x": 1}]))
        assert metrics["rejected"] == [{"x": 1}]

    def test_factor_activity_only_when_present(self):
        assert "factor_activity" not in build_metrics(_execution())
        metrics = build_metrics(_execution(
            trades=[{"side": "buy", "entry_factor": "f", "qty": 1}]))
        assert "factor_activity" in metrics

    def test_metrics_does_not_mutate_execution(self):
        execution = _execution(ledger=SimpleNamespace(
            snapshot=lambda: {"equity": 1.0}))
        before = list(execution.nav)
        build_metrics(execution)
        assert execution.nav == before


class TestBuildResult:
    def test_assembles_immutable_result(self):
        context = SimpleNamespace(run_id="run-1")
        execution = _execution(
            nav=[{"date": "d", "value": 1.0}],
            trades=[{"side": "buy"}],
            cancelled=[{"reason": "cash"}],
        )
        result = build_result(context, "portfolio_engine-0.1", execution)
        assert isinstance(result, PortfolioResult)
        assert result.run_id == "run-1"
        assert result.engine_version == "portfolio_engine-0.1"
        assert isinstance(result.nav, tuple)
        assert isinstance(result.trades, tuple)
        assert isinstance(result.cancelled, tuple)
        assert result.nav == ({"date": "d", "value": 1.0},)

    def test_assigning_to_result_raises(self):
        result = build_result(
            SimpleNamespace(run_id="r"), "v", _execution())
        with pytest.raises(Exception):
            result.run_id = "other"


class TestExecutionSetupContract:
    def test_required_fields_have_no_defaults(self):
        with pytest.raises(TypeError):
            ExecutionSetup()

    def test_optional_factor_fields_default_to_none(self):
        setup = ExecutionSetup(
            context=None, strategy_config={}, bars_map={}, targets={},
            sids=(), dates=(), bar_count=0, cash0=0.0, ledger=None,
            timing_spec=None, price_field="open", fill_suffix="T09:30:00",
            same_bar_fill=False, cost_policy=None, slippage_rate=0.0,
            slippage_config=None, max_wait_bars=0, price_limit_policy=None,
            max_order_value_pct=1.0, max_position_pct=1.0, risk_chain=None)
        assert setup.entry_factor is None
        assert setup.exit_factor is None
        assert setup.factor_map is None
