"""LOG-H-01 契约测试（审计第 4/6/8 轮）：末日残留挂单必须显式记录为 cancelled。

背景：`_loop` 在最后一个 bar 上创建的 pending 订单，原实现在循环结束后直接
`return nav, trades, cancelled`，该订单既不成也不记 cancelled——
用户无法区分"末日无信号"与"末日有信号但数据已尽"。

本测试锁定修复后行为：残留 pending 以 reason="end_of_data" 计入 cancelled。
"""
from __future__ import annotations

from quant.context import BacktestContext
from quant.engine_v2 import BacktestEngineV2
from quant.policies import CostPolicy, ExecutionPolicy
from tests.contracts.test_execution_timing import _ctx  # 复用现有上下文构造


def _run(timing, bars, signals, max_wait_bars=5):
    ctx = _ctx(timing)
    ctx = BacktestContext(
        run_id=ctx.run_id, strategy_id=ctx.strategy_id,
        strategy_version=ctx.strategy_version, snapshot_id=ctx.snapshot_id,
        universe_id=ctx.universe_id, universe_version=ctx.universe_version,
        calendar_id=ctx.calendar_id, timezone=ctx.timezone,
        start_date=ctx.start_date, end_date=ctx.end_date,
        execution_policy=ExecutionPolicy(
            timing=timing, max_wait_bars=max_wait_bars),
        cost_policy=CostPolicy(fee_rate=0.0, slippage_rate=0.0),
        random_seed=ctx.random_seed, simulation_time=ctx.simulation_time,
        data={'bars': bars}, lineage=ctx.lineage)
    return BacktestEngineV2().run(
        context=ctx, strategy_config={'signals': signals, 'cash': 100000.0})


class TestEndOfDataCancellation:
    def test_last_bar_signal_next_open_recorded_as_cancelled(self):
        # 末日信号 + next_open：无 T+1 bar 可成交 → 必须记入 cancelled
        bars = [{'date': '2024-01-0%d' % d, 'open': 10.0, 'close': 11.0}
                for d in (1, 2)]
        r = _run('next_open', bars, [0, 1])
        assert len(r.trades) == 0
        assert len(r.cancelled) == 1
        c = r.cancelled[0]
        assert c['reason'] == 'end_of_data'
        assert c['direction'] == 1
        assert c['signal_time'].startswith('2024-01-02')

    def test_last_bar_signal_next_close_recorded_as_cancelled(self):
        bars = [{'date': '2024-01-0%d' % d, 'open': 10.0, 'close': 11.0}
                for d in (1, 2)]
        r = _run('next_close', bars, [0, 1])
        assert len(r.trades) == 0
        assert len(r.cancelled) == 1
        assert r.cancelled[0]['reason'] == 'end_of_data'

    def test_same_close_last_bar_fills_no_cancellation(self):
        # SAME_CLOSE 当场成交，不应产生 end_of_data 记录
        bars = [{'date': '2024-01-0%d' % d, 'open': 10.0, 'close': 11.0}
                for d in (1, 2)]
        r = _run('same_close', bars, [0, 1])
        assert len(r.trades) == 1
        assert len(r.cancelled) == 0

    def test_mid_series_signal_unaffected(self):
        # 正常成交路径不得产生任何 cancelled
        bars = [{'date': '2024-01-0%d' % d, 'open': 10.0, 'close': 11.0}
                for d in (1, 2, 3)]
        r = _run('next_open', bars, [1, 0, 0])
        assert len(r.trades) == 1
        assert len(r.cancelled) == 0

    def test_deferred_then_end_of_data(self):
        # 末日信号 bar 不可用且之后无更多 bar：defer 到数据尽头 → end_of_data
        bars = [
            {'date': '2024-01-0%d' % d, 'open': 10.0, 'close': 11.0,
             'available': av}
            for d, av in ((1, True), (2, False))]
        r = _run('next_open', bars, [0, 1])
        assert len(r.trades) == 0
        assert len(r.cancelled) == 1
        assert r.cancelled[0]['reason'] == 'end_of_data'
