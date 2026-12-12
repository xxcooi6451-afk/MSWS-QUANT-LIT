"""A2：执行时点语义统一契约测试。

口径见 docs/superpowers/specs/2026-09-14-a2-execution-timing-design.md：
- 时点收敛为 ExecutionTiming 枚举，非法值构造期拒绝；
- 语义目录 EXECUTION_TIMING_SPECS 登记全部成员；
- 已定义未实现的时点运行期显式拒绝（不静默回退）；
- 既有 next_open 行为不变（I-T4）。
"""
from __future__ import annotations

import pytest

from quant.common.errors import ConfigurationError
from quant.context import BacktestContext
from quant.engine_v2 import BacktestEngineV2
from quant.lineage import RunLineage
from quant.policies import (
    EXECUTION_TIMING_SPECS,
    CostPolicy,
    ExecutionPolicy,
    ExecutionTiming,
    TimingSpec,
)


def _ctx(timing) -> BacktestContext:
    # 最小可运行上下文（next_open 语义下用流水 bar 即可）
    return BacktestContext(
        run_id='r-a2', strategy_id='st1', strategy_version='1',
        snapshot_id='s1', universe_id='u1', universe_version='1',
        calendar_id='CN_A', timezone='Asia/Shanghai',
        start_date='2024-01-01', end_date='2024-01-03',
        execution_policy=ExecutionPolicy(timing=timing, max_wait_bars=5),
        cost_policy=CostPolicy(fee_rate=0.0, slippage_rate=0.0),
        random_seed=0, simulation_time='2024-01-01T15:00:00',
        data={'bars': [
            {'date': '2024-01-01', 'open': 10.0, 'close': 10.0},
            {'date': '2024-01-02', 'open': 10.0, 'close': 10.0},
        ]},
        lineage=RunLineage(run_id='r-a2', created_at='2024-01-01T00:00:00'),
    )


class TestEnumAndNormalize:
    """枚举成员与字符串归一化。"""

    def test_enum_values(self):
        # 三个时点成员：next_open 已实现，其余仅定义语义
        assert ExecutionTiming.NEXT_OPEN.value == 'next_open'
        assert ExecutionTiming.NEXT_CLOSE.value == 'next_close'
        assert ExecutionTiming.SAME_CLOSE.value == 'same_close'

    def test_policy_accepts_enum_and_string(self):
        # 枚举与旧字符串输入均归一化为枚举成员（I-T4 兼容）
        for raw in (ExecutionTiming.NEXT_OPEN, 'next_open'):
            p = ExecutionPolicy(timing=raw)
            assert p.timing is ExecutionTiming.NEXT_OPEN

    def test_policy_rejects_unknown_timing(self):
        with pytest.raises(ConfigurationError):
            ExecutionPolicy(timing='midnight_auction')

    def test_policy_rejects_bad_wait_bars(self):
        with pytest.raises(ConfigurationError):
            ExecutionPolicy(timing='next_open', max_wait_bars=0)
        with pytest.raises(ConfigurationError):
            ExecutionPolicy(timing='next_open', delay_bars=0)


class TestSpecCatalog:
    """语义目录完整性与字段口径。"""

    def test_all_members_registered(self):
        assert set(EXECUTION_TIMING_SPECS) == set(ExecutionTiming)
        for spec in EXECUTION_TIMING_SPECS.values():
            assert isinstance(spec, TimingSpec)

    def test_next_open_semantics(self):
        s = EXECUTION_TIMING_SPECS[ExecutionTiming.NEXT_OPEN]
        assert s.signal_visibility == 'T_close'   # I-T1
        assert s.fill_bar == 'T+1'
        assert s.price_field == 'open'
        assert s.implemented is True

    def test_pending_semantics(self):
        # 第二 PR：撮合已实现，implemented 翻牌为 True
        nc = EXECUTION_TIMING_SPECS[ExecutionTiming.NEXT_CLOSE]
        assert (nc.signal_visibility, nc.fill_bar,
                nc.price_field, nc.implemented) == ('T_close', 'T+1', 'close', True)
        sc = EXECUTION_TIMING_SPECS[ExecutionTiming.SAME_CLOSE]
        assert (sc.signal_visibility, sc.fill_bar,
                sc.price_field, sc.implemented) == ('T_close', 'T', 'close', True)


class TestMatchingSemantics:
    """A2 第二 PR：NEXT_CLOSE / SAME_CLOSE 撮合行为。"""

    def _run(self, timing, bars, signals, cash=100000.0, fee=0.0, slip=0.0,
             max_wait_bars=5):
        ctx = _ctx(timing)
        ctx = BacktestContext(
            run_id=ctx.run_id, strategy_id=ctx.strategy_id,
            strategy_version=ctx.strategy_version, snapshot_id=ctx.snapshot_id,
            universe_id=ctx.universe_id, universe_version=ctx.universe_version,
            calendar_id=ctx.calendar_id, timezone=ctx.timezone,
            start_date=ctx.start_date, end_date=ctx.end_date,
            execution_policy=ExecutionPolicy(
                timing=timing, max_wait_bars=max_wait_bars),
            cost_policy=CostPolicy(fee_rate=fee, slippage_rate=slip),
            random_seed=ctx.random_seed, simulation_time=ctx.simulation_time,
            data={'bars': bars}, lineage=ctx.lineage)
        return BacktestEngineV2().run(
            context=ctx, strategy_config={'signals': signals, 'cash': cash})

    def test_next_close_fills_next_bar_close(self):
        # T 信号 → T+1 收盘价成交，fill_time 15:00
        bars = [{'date': '2024-01-0%d' % d, 'open': 10.0, 'close': 11.0}
                for d in (1, 2, 3)]
        r = self._run('next_close', bars, [1, 0, 0])
        assert len(r.trades) == 1
        t = r.trades[0]
        assert (t['date'], t['price']) == ('2024-01-02', 11.0)
        assert t['fill_time'].endswith('T15:00:00')
        assert t['side'] == 'buy'

    def test_same_close_fills_signal_bar_close(self):
        # T 信号 → 当场 T 收盘价成交
        bars = [{'date': '2024-01-0%d' % d, 'open': 10.0, 'close': 11.0}
                for d in (1, 2, 3)]
        r = self._run('same_close', bars, [1, 0, 0])
        assert len(r.trades) == 1
        t = r.trades[0]
        assert (t['date'], t['price']) == ('2024-01-01', 11.0)
        # SAME_CLOSE 成交回报严格晚于提交（15:00:01，收盘集合竞价回报口径）
        assert t['fill_time'].endswith('T15:00:01')

    def test_last_bar_signal_drop_only_for_next_close(self):
        # 末 bar 信号：NEXT_CLOSE 无 T+1 可成交；SAME_CLOSE 当场成交
        bars = [{'date': '2024-01-0%d' % d, 'open': 10.0, 'close': 11.0}
                for d in (1, 2)]
        assert len(self._run('next_close', bars, [0, 1]).trades) == 0
        assert len(self._run('same_close', bars, [0, 1]).trades) == 1

    def test_unavailable_bar_defers_then_cancel(self):
        # bar 不可用顺延；超出 max_wait_bars 作废（I-T3 不随时点变化）
        bars = [
            {'date': '2024-01-0%d' % d, 'open': 10.0, 'close': 11.0,
             'available': av}
            for d, av in ((1, False), (2, False), (3, True))]
        r = self._run('same_close', bars, [1, 0, 0])
        assert len(r.trades) == 1
        assert r.trades[0]['date'] == '2024-01-03'

        dead = [dict(b, available=False) for b in bars]
        r2 = self._run('next_close', dead, [1, 0, 0], max_wait_bars=1)
        assert len(r2.trades) == 0
        assert len(r2.cancelled) == 1
        assert r2.cancelled[0]['reason'] == 'max_wait_bars_exceeded'

    def test_fee_and_slippage_applied(self):
        # 费用/滑点作用于 close 基准价
        bars = [{'date': '2024-01-0%d' % d, 'open': 10.0, 'close': 11.0}
                for d in (1, 2, 3)]
        r = self._run('same_close', bars, [1, 0, 0], cash=100000.0,
                      fee=0.001, slip=0.01)
        t = r.trades[0]
        assert t['price'] == 11.0 * 1.01  # 买入方向加滑点
        assert t['fee'] > 0

    def test_nav_consistency_same_close(self):
        # 当场成交后 nav = cash + 持仓市值（市值按 close）
        bars = [{'date': '2024-01-0%d' % d, 'open': 10.0, 'close': 11.0}
                for d in (1, 2)]
        r = self._run('same_close', bars, [1, 0], cash=100000.0)
        assert r.nav[0]['value'] == r.nav[-1]['value']  # 收盘价不变，净值平稳


class TestEngineGuard:
    """全部时点已实现；未注册值在构造期已被拒绝。"""

    def test_all_timings_runnable(self):
        # 三个时点均可正常跑完一次最小回测
        for t in ExecutionTiming:
            r = BacktestEngineV2().run(
                context=_ctx(t),
                strategy_config={'signals': [1, 0], 'cash': 100000.0},
            )
            assert len(r.nav) == 2

    def test_next_open_still_runs(self):
        # I-T4：已实现的 next_open 语义不受影响
        r = BacktestEngineV2().run(
            context=_ctx('next_open'),
            strategy_config={'signals': [1, 0], 'cash': 100000.0},
        )
        assert len(r.nav) == 2
        assert len(r.trades) == 1
        assert r.trades[0]['price'] == 10.0
