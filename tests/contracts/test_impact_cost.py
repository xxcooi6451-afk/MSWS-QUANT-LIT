"""A5 契约测试：PortfolioEngine 接入冲击成本（隐含成交价）。

口径出自 docs/superpowers/specs/2026-09-16-a5-impact-cost-design.md：
- I-A5-1 未注入 _slippage_config → 固定滑点，A4 无回归；
- I-A5-2 model=fixed → 与旧版成交价数值一致；
- I-A5-3 冲击模型 + 缺 volume → 退化固定 base_rate；
- I-A5-4 order_value 用本单金额（qty×ref），非剩余现金；多标的独立计价；
- I-A5-5 风控基于冲击后成交价（fixed 时冲击价为原价）；
- I-A5-6 资金守恒（成交用冲击后 px）。
"""
import pytest

from quant.backtest.slippage import SlippageConfig, upgrade_cost_policy
from quant.context import BacktestContext
from quant.lineage import RunLineage
from quant.policies import CostPolicy, ExecutionPolicy
from quant.portfolio.engine import PortfolioEngine


def _ctx(data, cost_policy=None):
    cp = cost_policy or CostPolicy(
        fee_rate=0.0, slippage_rate=0.0, max_order_value_pct=1.0)
    return BacktestContext(
        run_id='r-a5', strategy_id='st1', strategy_version='1',
        snapshot_id='s1', universe_id='u1', universe_version='1',
        calendar_id='CN_A', timezone='Asia/Shanghai',
        start_date='2024-01-01', end_date='2024-01-10',
        execution_policy=ExecutionPolicy(timing='next_open', max_wait_bars=5),
        cost_policy=cp,
        random_seed=0, simulation_time='2024-01-01T15:00:00',
        data=data, lineage=RunLineage(run_id='r-a5', created_at='2024-01-01T00:00:00'))


def _bars(dates, price=10.0, volume=None, available=True):
    return [{'date': d, 'open': price, 'close': price, 'high': price,
             'low': price, 'available': available,
             **({'volume': volume} if volume is not None else {})}
            for d in dates]


def _no_vol(dates, price=10.0, available=True):
    return [{'date': d, 'open': price, 'close': price, 'available': available}
            for d in dates]


DATES3 = ['2024-01-01', '2024-01-02', '2024-01-03']


def _run(bars_map, targets, cost_policy, cash=100000.0):
    cfg = {'targets': targets, 'cash': cash, 'max_position_pct': 1.0}
    return PortfolioEngine().run(context=_ctx({'bars': bars_map}, cost_policy),
                                 strategy_config=cfg)


def _layered(base=0.0, eta=0.5, vol_beta=0.5):
    return upgrade_cost_policy(
        CostPolicy(fee_rate=0.0, slippage_rate=0.0, max_order_value_pct=1.0),
        SlippageConfig(model='layered', base_rate=base, eta=eta,
                       volatility_beta=vol_beta, max_impact=0.05))


def _fixed(base=0.0):
    return upgrade_cost_policy(
        CostPolicy(fee_rate=0.0, slippage_rate=0.0, max_order_value_pct=1.0),
        SlippageConfig(model='fixed', base_rate=base))


class TestNoConfigRegression:
    """I-A5-1/I-A5-2：未注入或 fixed → 与 A3 固定滑点数值一致。"""

    def test_no_slippage_config_keeps_v1_price(self):
        # 未注入 _slippage_config（普通 CostPolicy）→ 成交价 == open（slip=0）
        r = _run({'AAA': _bars(DATES3, volume=1_000_000)},
                 {'AAA': [1000, 0, 0]},
                 CostPolicy(fee_rate=0.0, slippage_rate=0.0))
        assert r.trades[0]['price'] == 10.0

    def test_fixed_model_same_as_legacy(self):
        # model=fixed → 成交价 == open，即使 bar 带 volume 也不计冲击
        r = _run({'AAA': _bars(DATES3, volume=1_000_000)},
                 {'AAA': [1000, 0, 0]},
                 _fixed(0.0))
        assert r.trades[0]['price'] == 10.0


class TestImpactPricing:
    """I-A5-3/I-A5-4：冲击价 = ref×(1+base+sqrt+vol)。"""

    def test_layered_with_volume_impacts_price_up(self):
        # 平 bar：vol_premium=0；sqrt = 0.5×√(1000×10 / 1e6) = 0.05
        # px = 10 × (1 + 0 + 0.05) = 10.5
        r = _run({'AAA': _bars(DATES3, price=10.0, volume=1_000_000)},
                 {'AAA': [1000, 0, 0]},
                 _layered())
        assert r.trades[0]['price'] == pytest.approx(10.5, abs=1e-4)

    def test_missing_volume_falls_back_to_base_rate(self):
        # bar 无 volume → compute_fill_price 退化 base_rate → px = 10×(1+0)=10
        r = _run({'AAA': _no_vol(DATES3)},
                 {'AAA': [1000, 0, 0]},
                 _layered())
        assert r.trades[0]['price'] == pytest.approx(10.0, abs=1e-4)

    def test_base_rate_part_of_price(self):
        # base_rate 参与：order_value=1000×10=10000，sqrt=0.5×√(10000/10e6)=0.01581
        # 总利率 = 0.01+0.01581 = 0.02581 → px = 10×1.02581 ≈ 10.2581
        r = _run({'AAA': _bars(DATES3, price=10.0, volume=10_000_000)},
                 {'AAA': [1000, 0, 0]},
                 _layered(base=0.01))
        assert r.trades[0]['price'] == pytest.approx(10.2581, abs=1e-4)

    def test_larger_order_higher_impact(self):
        # 大单冲击更高（I-A5-4 ordering）；大单 10000 股冲击被 cap 5% → px=10.5
        small = _run({'AAA': _bars(DATES3, price=10.0, volume=1_000_000)},
                     {'AAA': [100, 0, 0]}, _layered(), cash=200000.0)
        large = _run({'AAA': _bars(DATES3, price=10.0, volume=1_000_000)},
                     {'AAA': [10000, 0, 0]}, _layered(), cash=200000.0)
        assert small.trades[0]['price'] < large.trades[0]['price']

    def test_multi_asset_independent_order_value(self):
        # 两标的各按本单金额计价（I-A5-4），比对日1 买入成交价
        r = _run(
            {'AAA': _bars(DATES3, price=10.0, volume=1_000_000),
             'BBB': _bars(DATES3, price=10.0, volume=1_000_000)},
            {'AAA': [100, 0, 0], 'BBB': [10000, 0, 0]},
            _layered(), cash=200000.0)
        px = {t['security_id']: t['price'] for t in r.trades
              if t['side'] == 'buy'}
        # AAA 小单冲击低（~10.158）、BBB 大单冲击被 cap 5%（10.5）
        assert px['AAA'] < px['BBB']


class TestCashConservation:
    """I-A5-6：成交用冲击后 px，资金守恒仍成立。"""

    def test_buy_at_impact_price_reduces_cash(self):
        r = _run({'AAA': _bars(DATES3, price=10.0, volume=1_000_000)},
                 {'AAA': [1000, 0, 1000]},
                 _layered())
        buy = r.trades[0]
        assert buy['price'] == pytest.approx(10.5, abs=1e-4)
        sell_px = r.trades[1]['price']
        # 卖出同样计冲击 → px = 10×(1-0.05) = 9.5
        assert sell_px == pytest.approx(9.5, abs=1e-4)
        # 现金守恒：初始100000，买花10500，卖收回9500
        assert r.nav[-1]['value'] == pytest.approx(100000 - 10500 + 9500, abs=1e-2)
