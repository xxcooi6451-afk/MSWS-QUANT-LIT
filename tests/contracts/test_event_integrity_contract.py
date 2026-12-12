"""F09-F12 契约测试：Context / Events / ExecutionTiming / Integrity 薄入口。

PR-08 的引擎行为契约（defer/cancel 等）在 test_execution_contract.py，
本文件只管事件对象不变量与 Integrity 四个薄入口的硬失败语义。
"""
from dataclasses import FrozenInstanceError

import pytest

from quant.context import BacktestContext
from quant.events import Fill, Order, SignalEvent
from quant.exceptions import ContractViolation, LookAheadViolation, PITViolation
from quant.execution import ExecutionTiming, next_open_timing
from quant.integrity import LookAheadDetector
from quant.lineage import RunLineage
from quant.policies import CostPolicy, ExecutionPolicy

# ── F09 BacktestContext ───────────────────────────────────────────────────────

def _make_context():
    return BacktestContext(
        run_id="BT-1", strategy_id="ma", strategy_version="1",
        snapshot_id="SNAP-1", universe_id="A", universe_version="v1",
        calendar_id="CN_A", timezone="Asia/Shanghai",
        start_date="2026-01-01", end_date="2026-12-31",
        execution_policy=ExecutionPolicy(), cost_policy=CostPolicy(),
        random_seed=0, simulation_time="2026-01-01T15:00:00",
        data=None, lineage=RunLineage(run_id="BT-1", created_at="2026-01-01T00:00:00"),
    )


class TestBacktestContextF09:
    def test_context_is_frozen(self):
        ctx = _make_context()
        with pytest.raises(FrozenInstanceError):
            ctx.random_seed = 1

    def test_context_carries_simulation_time_and_seed(self):
        ctx = _make_context()
        assert ctx.simulation_time == "2026-01-01T15:00:00"
        assert ctx.random_seed == 0
        assert ctx.execution_policy.timing == "next_open"


# ── F10 Events ────────────────────────────────────────────────────────────────

def _signal(**kw):
    args = {
        "signal_id": "SIG-1", "run_id": "R1", "security_id": "600519",
        "factor_observation_time": "2018-03-31",
        "factor_available_time": "2018-04-28T08:00:00",
        "signal_time": "2018-06-01T15:00:00", "direction": 1, "score": 0.8,
    }
    args.update(kw)
    return SignalEvent(**args)


def _order(**kw):
    args = {
        "order_id": "ORD-1", "run_id": "R1", "signal_id": "SIG-1",
        "submitted_time": "2018-06-01T15:00:00",
        "security_id": "600519", "quantity": 100, "side": "buy", "direction": 1,
        "signal_time": "2018-06-01T15:00:00",
    }
    args.update(kw)
    return Order(**args)


def _fill(**kw):
    args = {
        "fill_id": "FILL-1", "run_id": "R1", "order_id": "ORD-1",
        "fill_time": "2018-06-04T09:30:00", "fill_price": 700.5,
        "quantity": 100, "commission": 21.0,
        "security_id": "600519", "side": "buy", "direction": 1,
        "submitted_time": "2018-06-01T15:00:00",
        "signal_time": "2018-06-01T15:00:00",
    }
    args.update(kw)
    return Fill(**args)


class TestEventsF10:
    def test_events_all_frozen(self):
        for ev in (_signal(), _order(), _fill()):
            with pytest.raises(FrozenInstanceError):
                ev.run_id = "HACK"

    def test_signal_fields_and_defaults(self):
        s = _signal()
        assert s.signal_id == "SIG-1" and s.run_id == "R1"
        assert s.factor_available_time <= s.signal_time
        assert _signal(score=0.5).score == 0.5

    def test_fill_defaults_source_execution(self):
        assert _fill().source == "execution"
        assert _fill(source="reconstructed").source == "reconstructed"

    def test_fill_uses_fill_price_name(self):
        f = _fill()
        assert f.fill_price == 700.5
        assert not hasattr(f, "price") or f.fill_price is not None


# ── F11 ExecutionTiming ───────────────────────────────────────────────────────

class TestExecutionTimingF11:
    def test_next_open_factory(self):
        t = next_open_timing()
        assert isinstance(t, ExecutionTiming)
        assert t.timing == "next_open" and t.max_wait_bars == 10
        assert next_open_timing(5).max_wait_bars == 5

    def test_timing_adapter_accepts_the_authoritative_catalog(self):
        assert ExecutionTiming(timing="next_close").timing == "next_close"
        assert ExecutionTiming(timing="same_close").timing == "same_close"
        with pytest.raises(ContractViolation, match="timing"):
            ExecutionTiming(timing="midnight_auction")
        with pytest.raises(ContractViolation):
            next_open_timing(0)
        with pytest.raises(ContractViolation):
            next_open_timing(-3)

    def test_timing_frozen(self):
        with pytest.raises(FrozenInstanceError):
            next_open_timing().max_wait_bars = 99


# ── F12 LookAheadDetector 四薄入口 ────────────────────────────────────────────

class TestLookAheadDetectorF12:
    def setup_method(self):
        self.det = LookAheadDetector()

    def test_validate_signal_ok(self):
        assert self.det.validate_signal(_signal()) is True

    def test_validate_signal_time_chain_violation(self):
        bad = _signal(factor_available_time="2019-01-01")
        with pytest.raises(LookAheadViolation):
            self.det.validate_signal(bad)

    def test_validate_order_ok_and_equal_time_legal(self):
        # IFC §30 裁决：signal_time == submitted_time 合法
        assert self.det.validate_order(_order()) is True

    def test_validate_order_submit_before_signal_fails(self):
        bad = _order(submitted_time="2018-05-31T15:00:00")
        with pytest.raises(LookAheadViolation):
            self.det.validate_order(bad)

    def test_validate_fill_ok(self):
        bars = ["2018-06-04T09:30:00", "2018-06-05T09:30:00"]
        assert self.det.validate_fill(_fill(), allowed_bar_times=bars) is True

    def test_validate_fill_fill_time_not_after_signal_fails(self):
        bad = _fill(fill_time="2018-06-01T15:00:00")  # == signal_time
        with pytest.raises(LookAheadViolation, match="fill_time"):
            self.det.validate_fill(bad)
        worse = _fill(fill_time="2018-05-31T15:00:00")  # < signal_time
        with pytest.raises(LookAheadViolation):
            self.det.validate_fill(worse)

    def test_validate_fill_price_timestamp_not_fill_bar_fails(self):
        bars = ["2018-06-05T09:30:00"]  # fill_time 不在合法 bar 时刻表
        with pytest.raises(LookAheadViolation, match="bar"):
            self.det.validate_fill(_fill(), allowed_bar_times=bars)

    def test_validate_fill_bad_price_fails(self):
        with pytest.raises(LookAheadViolation):
            self.det.validate_fill(_fill(fill_price=0.0))

    def test_validate_data_access_ok(self):
        assert self.det.validate_data_access("2018-06-01", "2018-06-02") is True
        assert self.det.validate_data_access("2018-06-01", "2018-06-01") is True

    def test_validate_data_access_future_fails_pit(self):
        with pytest.raises(PITViolation, match="simulation_time"):
            self.det.validate_data_access("2019-01-01", "2018-06-01")

    def test_legacy_check_signals_vs_fills_still_works(self):
        """薄入口不破坏存量 dict 检测路径。"""
        trades = [{"signal_time": "2018-06-01T15:00:00",
                   "submitted_time": "2018-06-01T15:00:00",
                   "fill_time": "2018-06-04T09:30:00"}]
        det = LookAheadDetector()
        det.check_signals_vs_fills(trades, ["2018-06-01", "2018-06-04"])
        assert det.ok()
