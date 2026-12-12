"""P1 接线：PortfolioEngine 接受一等 TargetPosition（targets 元素可为
int / TargetPosition / 混合），行为与纯 int 序列逐字节一致。"""
import pytest

from quant.context import BacktestContext
from quant.exceptions import ConfigurationError
from quant.lineage import RunLineage
from quant.policies import CostPolicy, ExecutionPolicy
from quant.portfolio.engine import PortfolioEngine
from quant.portfolio.target_position import TargetPosition, normalize_targets


def _ctx(data, timing='next_open'):
    return BacktestContext(
        run_id='r-tp', strategy_id='st1', strategy_version='1',
        snapshot_id='s1', universe_id='u1', universe_version='1',
        calendar_id='CN_A', timezone='Asia/Shanghai',
        start_date='2024-01-01', end_date='2024-01-10',
        execution_policy=ExecutionPolicy(timing=timing, max_wait_bars=5),
        cost_policy=CostPolicy(fee_rate=0.0, slippage_rate=0.0),
        random_seed=0, simulation_time='2024-01-01T15:00:00',
        data=data, lineage=RunLineage(run_id='r-tp', created_at='2024-01-01T00:00:00'))


def _bars(dates, price=10.0):
    return [{'date': d, 'open': price, 'close': price} for d in dates]


DATES3 = ['2024-01-01', '2024-01-02', '2024-01-03']


def _run(bars_map, targets):
    return PortfolioEngine().run(
        context=_ctx({'bars': bars_map}),
        strategy_config={'targets': targets, 'cash': 100000.0})


def test_normalize_targets_accepts_ints_and_target_positions():
    tps = [TargetPosition('AAA', 0), TargetPosition('AAA', 500), 1000]
    assert normalize_targets({'AAA': tps}) == {'AAA': [0, 500, 1000]}


def test_normalize_rejects_security_id_mismatch():
    with pytest.raises(ConfigurationError):
        normalize_targets({'AAA': [TargetPosition('BBB', 100)]})


def test_engine_accepts_target_positions_identical_output():
    bars = {'AAA': _bars(DATES3), 'BBB': _bars(DATES3, price=20.0)}
    int_run = _run(bars, {'AAA': [1000, 1000, 0], 'BBB': [500, 500, 500]})
    tp_run = _run(bars, {
        'AAA': [TargetPosition('AAA', q) for q in (1000, 1000, 0)],
        'BBB': [TargetPosition('BBB', q) for q in (500, 500, 500)],
    })
    assert int_run.trades == tp_run.trades
    assert int_run.nav == tp_run.nav
    assert int_run.metrics == tp_run.metrics


def test_engine_rejects_mismatched_target_position_sid():
    with pytest.raises(ConfigurationError):
        _run({'AAA': _bars(DATES3)},
             {'AAA': [TargetPosition('ZZZ', 100)] * 3})
