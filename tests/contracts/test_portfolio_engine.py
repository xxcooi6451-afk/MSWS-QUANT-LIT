"""A3 契约测试：多标的 TargetPosition 组合引擎（PortfolioEngine）。

口径出自 docs/superpowers/specs/2026-09-14-a3-portfolio-engine-design.md：
- 目标持仓股数驱动；共享资金池；复用 A2 时点目录；
- 同 bar 多买单 sorted(sids) 确定性顺序作废（insufficient_cash）；
- I-P1 资金守恒 / I-P2 单标的对齐 / I-P3 构造校验 / I-P4 时点复用 / I-P5 账本一致。
"""
import pytest

from quant.context import BacktestContext
from quant.exceptions import ConfigurationError
from quant.lineage import RunLineage
from quant.policies import CostPolicy, ExecutionPolicy
from quant.portfolio.engine import PortfolioEngine


def _ctx(data, timing='next_open'):
    return BacktestContext(
        run_id='r-a3', strategy_id='st1', strategy_version='1',
        snapshot_id='s1', universe_id='u1', universe_version='1',
        calendar_id='CN_A', timezone='Asia/Shanghai',
        start_date='2024-01-01', end_date='2024-01-10',
        execution_policy=ExecutionPolicy(timing=timing, max_wait_bars=5),
        cost_policy=CostPolicy(
            fee_rate=0.0, slippage_rate=0.0, max_order_value_pct=1.0),
        random_seed=0, simulation_time='2024-01-01T15:00:00',
        data=data, lineage=RunLineage(run_id='r-a3', created_at='2024-01-01T00:00:00'))


def _bars(dates, price=10.0, available=True):
    return [{'date': d, 'open': price, 'close': price, 'available': available}
            for d in dates]


DATES3 = ['2024-01-01', '2024-01-02', '2024-01-03']


def _run(bars_map, targets, cash=100000.0, timing='next_open', ledger=None):
    cfg = {'targets': targets, 'cash': cash, 'max_position_pct': 1.0}
    if ledger is not None:
        cfg['ledger'] = ledger
    return PortfolioEngine().run(context=_ctx({'bars': bars_map}, timing),
                                 strategy_config=cfg)


class TestValidation:
    """I-P3：构造期校验失败一律 ConfigurationError。"""

    def test_negative_target_rejected(self):
        with pytest.raises(ConfigurationError):
            _run({'AAA': _bars(DATES3)}, {'AAA': [0, -100, 0]})

    def test_length_mismatch_rejected(self):
        with pytest.raises(ConfigurationError):
            _run({'AAA': _bars(DATES3)}, {'AAA': [0, 100]})

    def test_date_misalignment_rejected(self):
        b2 = _bars(['2024-01-01', '2024-01-09', '2024-01-03'])
        with pytest.raises(ConfigurationError):
            _run({'AAA': _bars(DATES3), 'BBB': b2},
                 {'AAA': [0, 0, 0], 'BBB': [0, 0, 0]})


class TestSingleAssetAlignment:
    """I-P2：单标的语义与 engine_v2 对齐。"""

    def test_zero_target_keeps_cash(self):
        r = _run({'AAA': _bars(DATES3)}, {'AAA': [0, 0, 0]})
        assert len(r.trades) == 0
        assert [n['value'] for n in r.nav] == [100000.0] * 3

    def test_buy_hold_sell_matches_next_open_semantics(self):
        # bar0 出现目标（信号等价物）→ bar1 open 成交；清仓同理
        r = _run({'AAA': _bars(DATES3)}, {'AAA': [1000, 0, 0]})
        assert len(r.trades) == 2
        buy, sell = r.trades
        assert (buy['security_id'], buy['side'], buy['date']) == (
            'AAA', 'buy', '2024-01-02')
        assert buy['price'] == 10.0
        assert buy['qty'] == 1000
        assert (sell['side'], sell['date'], sell['qty']) == (
            'sell', '2024-01-03', 1000)
        # 无费用无滑点：买入卖出同价，最终回到初始现金
        assert r.nav[-1]['value'] == 100000.0


class TestMatching:
    """多标的撮合与资金守恒。"""

    def test_two_buys_both_fill_when_cash_enough(self):
        r = _run({'AAA': _bars(DATES3), 'BBB': _bars(DATES3)},
                 {'AAA': [1000, 1000, 1000], 'BBB': [1000, 1000, 1000]})
        buys = [t for t in r.trades if t['side'] == 'buy']
        assert len(buys) == 2
        assert {t['security_id'] for t in buys} == {'AAA', 'BBB'}

    def test_insufficient_cash_deterministic_cancel(self):
        # 现金 10 万：AAA 需 8 万成交，BBB 需 6 万 → 只剩 2 万，整笔作废
        r = _run({'AAA': _bars(DATES3), 'BBB': _bars(DATES3)},
                 {'AAA': [8000, 8000, 8000], 'BBB': [6000, 6000, 6000]})
        buys = [t for t in r.trades if t['side'] == 'buy']
        assert len(buys) == 1
        assert buys[0]['security_id'] == 'AAA'  # sorted 顺序 AAA 先成交
        assert len(r.cancelled) == 1
        assert r.cancelled[0]['reason'] == 'insufficient_cash'
        assert r.cancelled[0]['security_id'] == 'BBB'

    def test_unavailable_bar_defers_to_next(self):
        bars_a = [dict(x, available=(d != '2024-01-02'))
                  for x, d in zip(_bars(DATES3), DATES3, strict=False)]
        r = _run({'AAA': bars_a}, {'AAA': [1000, 1000, 1000]})
        assert len(r.trades) == 1
        # bar1 open 不可用 → 顺延至 bar2 open 成交
        assert r.trades[0]['date'] == '2024-01-03'

    def test_nav_conservation(self):
        bars = {'AAA': _bars(DATES3, 10.0), 'BBB': _bars(DATES3, 20.0)}
        r = _run(bars, {'AAA': [1000, 1000, 1000],
                        'BBB': [500, 500, 500]})
        # I-P1：nav = cash + Σ shares*close；价格恒定 → 净值恒为初始资金
        assert all(n['value'] == pytest.approx(100000.0) for n in r.nav)


class TestTimingReuse:
    """I-P4：三时点复用 A2 目录语义。"""

    def test_same_close_fills_one_day_earlier(self):
        r_open = _run({'AAA': _bars(DATES3)}, {'AAA': [1000, 1000, 1000]})
        r_close = _run({'AAA': _bars(DATES3)}, {'AAA': [1000, 1000, 1000]},
                       timing='same_close')
        assert r_open.trades[0]['date'] == '2024-01-02'
        assert r_close.trades[0]['date'] == '2024-01-01'
        assert r_close.trades[0]['fill_time'].endswith('T15:00:01')


class TestLedgerIntegration:
    """I-P5：共享账本与 nav 口径一致。"""

    def test_ledger_equity_matches_nav(self):
        from quant.ledger import Ledger
        ledger = Ledger(cash=100000.0)
        r = _run({'AAA': _bars(DATES3), 'BBB': _bars(DATES3)},
                 {'AAA': [1000, 1000, 1000], 'BBB': [500, 500, 500]},
                 ledger=ledger)
        assert r.metrics['ledger_equity'] == pytest.approx(
            r.nav[-1]['value'])
        assert ledger.snapshot()['positions']['AAA']['qty'] == 1000
