"""组合引擎输入校验与执行配置构造的测试（此前 0% 覆盖）。"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from quant.exceptions import ConfigurationError
from quant.policies import EXECUTION_TIMING_SPECS, ExecutionTiming
from quant.portfolio.engine_config import (
    DEFAULT_MAX_POSITION_PCT,
    _fill_time_suffix,
    build_execution_setup,
    validate_calendar,
    validate_cash_and_policies,
    validate_factor_map,
    validate_targets,
)


def _bars(dates=("2024-01-02", "2024-01-03"), open_price=10.0):
    return [{"date": d, "open": open_price, "close": open_price} for d in dates]


def _context(bars=None, timing="next_open", **cost):
    base = {"slippage_rate": 0.001, "max_order_value_pct": 1.0}
    base.update(cost)
    return SimpleNamespace(
        data={"bars": bars if bars is not None else {"A": _bars()}},
        execution_policy=SimpleNamespace(timing=timing, max_wait_bars=2),
        cost_policy=SimpleNamespace(**base),
    )


class TestValidateTargets:
    def test_normalizes_and_returns_pair(self):
        context = _context()
        targets, bars_map = validate_targets(
            context, {"targets": {"A": [100, 100]}})
        assert targets == {"A": [100, 100]}
        assert set(bars_map) == {"A"}

    def test_strategy_config_must_be_dict(self):
        with pytest.raises(ConfigurationError, match="必须为 dict"):
            validate_targets(_context(), ["not", "a", "dict"])

    def test_bars_and_targets_required(self):
        context = SimpleNamespace(data={})
        with pytest.raises(ConfigurationError, match="data\\['bars'\\]"):
            validate_targets(context, {"targets": {"A": [1]}})

    def test_symbol_sets_must_match(self):
        with pytest.raises(ConfigurationError, match="标的集合不一致"):
            validate_targets(_context(), {"targets": {"B": [100, 100]}})


class TestValidateFactorMap:
    def test_none_is_allowed(self):
        assert validate_factor_map(None, {"A": [1, 2]}) is None

    def test_aligned_map_is_copied(self):
        result = validate_factor_map({"A": [{"entry_factor": "f"}]}, {"A": [1]})
        assert result == {"A": [{"entry_factor": "f"}]}
        assert result is not None

    def test_must_be_dict(self):
        with pytest.raises(ConfigurationError, match="必须为"):
            validate_factor_map(["A"], {"A": [1]})

    def test_symbol_sets_must_match(self):
        with pytest.raises(ConfigurationError, match="标的集合不一致"):
            validate_factor_map({"B": [{}]}, {"A": [1]})

    def test_entries_must_be_sequence(self):
        with pytest.raises(ConfigurationError, match="必须是序列"):
            validate_factor_map({"A": 5}, {"A": [1]})

    def test_lengths_must_match(self):
        with pytest.raises(ConfigurationError, match="长度"):
            validate_factor_map({"A": [{}]}, {"A": [1, 2]})


class TestValidateCalendar:
    def test_returns_dates_and_count(self):
        bars_map = {"A": _bars(), "B": _bars()}
        dates, count = validate_calendar({"A": [1, 1], "B": [1, 1]},
                                         bars_map, ("A", "B"))
        assert dates == ("2024-01-02", "2024-01-03")
        assert count == 2

    def test_target_length_must_match_bars(self):
        with pytest.raises(ConfigurationError, match="长度"):
            validate_calendar({"A": [1]}, {"A": _bars()}, ("A",))

    def test_date_sequences_must_align(self):
        bars_map = {"A": _bars(), "B": _bars(("2024-02-01", "2024-02-02"))}
        with pytest.raises(ConfigurationError, match="日期序列"):
            validate_calendar({"A": [1, 1], "B": [1, 1]}, bars_map, ("A", "B"))

    def test_empty_sids_are_rejected(self):
        with pytest.raises(ConfigurationError, match="至少需要一个标的"):
            validate_calendar({}, {}, ())


class TestCashAndPolicies:
    def test_defaults(self):
        policies = validate_cash_and_policies(_context(), {})
        assert policies["cash0"] == 1_000_000.0
        assert policies["max_position_pct"] == DEFAULT_MAX_POSITION_PCT
        assert policies["max_wait_bars"] == 2

    def test_explicit_cash_and_position_cap(self):
        policies = validate_cash_and_policies(
            _context(), {"cash": 50000, "max_position_pct": 0.5})
        assert policies["cash0"] == 50000.0
        assert policies["max_position_pct"] == 0.5

    def test_ledger_cash_must_agree(self):
        ledger = SimpleNamespace(snapshot=lambda: {"cash": 123.0})
        with pytest.raises(ConfigurationError, match="初始现金"):
            validate_cash_and_policies(_context(), {"cash": 100.0,
                                                    "ledger": ledger})

    def test_ledger_cash_agreement_passes(self):
        ledger = SimpleNamespace(snapshot=lambda: {"cash": 100.0})
        policies = validate_cash_and_policies(_context(), {"cash": 100.0,
                                                           "ledger": ledger})
        assert policies["ledger"] is ledger

    def test_max_order_value_pct_range(self):
        with pytest.raises(ConfigurationError, match="max_order_value_pct"):
            validate_cash_and_policies(_context(max_order_value_pct=1.5), {})

    def test_max_position_pct_range(self):
        with pytest.raises(ConfigurationError, match="max_position_pct"):
            validate_cash_and_policies(_context(), {"max_position_pct": 0.0})


class TestRiskChain:
    def test_absent_returns_none(self):
        assert validate_cash_and_policies(_context(), {})["risk_chain"] is None

    def test_built_from_plugin_list(self):
        from quant.portfolio.risk import RiskPlugin, RiskPluginChain

        class _Noop(RiskPlugin):
            name = "noop"

        chain = validate_cash_and_policies(
            _context(), {"risk_chain": [_Noop()]})["risk_chain"]
        assert isinstance(chain, RiskPluginChain)

    def test_existing_chain_is_reused_as_is(self):
        from quant.portfolio.risk import RiskPlugin, RiskPluginChain

        class _Noop(RiskPlugin):
            name = "noop"

        existing = RiskPluginChain([_Noop()])
        reused = validate_cash_and_policies(
            _context(), {"risk_chain": existing})["risk_chain"]
        assert reused is existing

    def test_empty_plugin_list_is_rejected(self):
        with pytest.raises(ConfigurationError, match="不允许为空"):
            validate_cash_and_policies(_context(), {"risk_chain": []})


class TestFillTimeSuffix:
    @pytest.mark.parametrize("timing,expected", [
        ("next_open", "T09:30:00"),
        ("next_close", "T15:00:00"),
        ("same_close", "T15:00:01"),
    ])
    def test_suffix_matches_timing(self, timing, expected):
        spec = EXECUTION_TIMING_SPECS[ExecutionTiming(timing)]
        assert _fill_time_suffix(spec) == expected


class TestBuildExecutionSetup:
    def test_full_setup(self):
        context = _context()
        setup = build_execution_setup(
            context, {"targets": {"A": [100, 200]}, "cash": 10000})
        assert setup.sids == ("A",)
        assert setup.dates == ("2024-01-02", "2024-01-03")
        assert setup.bar_count == 2
        assert setup.cash0 == 10000.0
        assert setup.price_field == "open"
        assert setup.same_bar_fill is False
        assert setup.fill_suffix == "T09:30:00"

    def test_same_close_sets_same_bar_fill(self):
        context = _context(timing="same_close")
        setup = build_execution_setup(
            context, {"targets": {"A": [100, 200]}})
        assert setup.same_bar_fill is True
        assert setup.fill_suffix == "T15:00:01"

    def test_factor_map_is_forwarded(self):
        context = _context()
        setup = build_execution_setup(context, {
            "targets": {"A": [1, 1]},
            "factor_map": {"A": [{"entry_factor": "f1"}, {}]},
        })
        assert setup.factor_map == {"A": [{"entry_factor": "f1"}, {}]}

    def test_empty_bars_map_is_rejected(self):
        context = SimpleNamespace(
            data={"bars": {}},
            execution_policy=SimpleNamespace(timing="next_open", max_wait_bars=1),
            cost_policy=SimpleNamespace(slippage_rate=0.0,
                                        max_order_value_pct=1.0),
        )
        with pytest.raises(ConfigurationError, match="至少需要一个标的"):
            build_execution_setup(context, {"targets": {}})
