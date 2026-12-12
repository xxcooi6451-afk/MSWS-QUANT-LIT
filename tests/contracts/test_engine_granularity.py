"""P2 Task2：engine_v2 在分钟 bar 上的时间戳语义（next_open 口径）。"""
import pytest

from quant.engine_v2 import run_next_open
from quant.exceptions import ConfigurationError
from quant.policies import CostPolicy, ExecutionPolicy

_FLAT = CostPolicy(fee_rate=0.0, slippage_rate=0.0)


def _min_bars():
    return [
        {"date": "2026-09-15", "datetime": "2026-09-15 09:35",
         "open": 10.0, "close": 10.1, "high": 10.2, "low": 9.9,
         "volume": 10000},
        {"date": "2026-09-15", "datetime": "2026-09-15 09:40",
         "open": 10.2, "close": 10.3, "high": 10.4, "low": 10.1,
         "volume": 12000},
    ]


def _daily_bars():
    return [
        {"date": "2026-09-15", "open": 10.0, "close": 10.1,
         "high": 10.2, "low": 9.9, "volume": 10000},
        {"date": "2026-09-16", "open": 10.2, "close": 10.3,
         "high": 10.4, "low": 10.1, "volume": 12000},
    ]


def test_minute_bar_fill_time_uses_bar_datetime():
    exe = ExecutionPolicy(timing="next_open", max_wait_bars=5)
    nav, trades = run_next_open(_min_bars(), [1, 0], _FLAT, exe, 100000.0)
    assert len(trades) == 1
    assert trades[0]["fill_time"] == "2026-09-15T09:40"
    assert trades[0]["signal_time"] == "2026-09-15T09:35"


def test_daily_bar_fill_time_unchanged():
    exe = ExecutionPolicy(timing="next_open", max_wait_bars=5)
    nav, trades = run_next_open(_daily_bars(), [1, 0], _FLAT, exe, 100000.0)
    assert len(trades) == 1
    assert trades[0]["fill_time"] == "2026-09-16T09:30:00"
    assert trades[0]["signal_time"] == "2026-09-15T15:00:00"


def _min_bars_unavailable_at(idx):
    bars = _min_bars()
    bars.append({"date": "2026-09-15", "datetime": "2026-09-15 09:45",
                 "open": 10.3, "close": 10.4, "high": 10.5, "low": 10.2,
                 "volume": 9000})
    bars[idx]["available"] = False
    return bars


def test_defer_then_fill_uses_fill_bar_datetime():
    from quant.engine_v2 import _loop
    exe = ExecutionPolicy(timing="next_open", max_wait_bars=5)
    bars = _min_bars_unavailable_at(1)
    nav, trades, cancelled = _loop(
        bars, [1, 0, 0], _FLAT, exe, 100000.0)
    assert len(trades) == 1
    assert trades[0]["fill_time"] == "2026-09-15T09:45"
    assert trades[0]["signal_time"] == "2026-09-15T09:35"
    assert cancelled == []
    assert all(t["fill_time"] != "2026-09-15T09:40" for t in trades)


def test_cancel_minute_cancelled_at_not_before_submitted():
    from quant.engine_v2 import _loop
    exe = ExecutionPolicy(timing="next_open", max_wait_bars=1)
    bars = _min_bars_unavailable_at(1)
    bars[2]["available"] = False
    nav, trades, cancelled = _loop(
        bars, [1, 0, 0], _FLAT, exe, 100000.0)
    assert trades == []
    assert len(cancelled) == 1
    rec = cancelled[0]
    assert rec["reason"] == "max_wait_bars_exceeded"
    assert rec["cancelled_at"] >= rec["submitted_time"]
    assert rec["cancelled_at"] == "2026-09-15T09:45"


def test_same_close_minute_raises_via_engine_class():
    from quant.context import BacktestContext
    from quant.engine_v2 import BacktestEngineV2
    from quant.lineage import RunLineage
    ctx = BacktestContext(
        run_id='r-g1', strategy_id='st1', strategy_version='1',
        snapshot_id='s1', universe_id='u1', universe_version='1',
        calendar_id='CN_A', timezone='Asia/Shanghai',
        start_date='2026-09-15', end_date='2026-09-15',
        execution_policy=ExecutionPolicy(timing="same_close", max_wait_bars=5),
        cost_policy=CostPolicy(fee_rate=0.0, slippage_rate=0.0),
        random_seed=0, simulation_time='2026-09-15T15:00:00',
        data={'bars': _min_bars()},
        lineage=RunLineage(run_id='r-g1', created_at='2026-09-15T00:00:00'),
    )
    engine = BacktestEngineV2()
    with pytest.raises(ConfigurationError, match="same_close"):
        engine.run(context=ctx, strategy_config={"signals": [1, 0]})
