"""执行层跨模块契约（plan 2.2：`quant/execution` 此前仅 1 处契约引用）。

断言的是模块之间的口径一致性，而不是重复 tests/quant/execution 的单测：

1. 5 种执行算法的输出都能被 TCA 适配器消化（算法 ↔ TCA）；
2. 费率模型算出的佣金进入 IS 后，股票/ETF 的差异**恰好等于印花税**（费率 ↔ TCA）；
3. 期货按手费与合约乘数各自生效、互不缩放（fee_model ↔ TCA）。
"""
from __future__ import annotations

import types
from datetime import datetime, timedelta

import pytest

from quant.execution.algorithms import (
    AlgorithmConfig,
    AlgorithmFactory,
    AlgorithmType,
)
from quant.execution.brokers import MockBroker
from quant.execution.fee_model import ASSET_FEE_PRESETS, estimate_commission
from quant.execution.tca import analyze_algorithm_result, analyze_execution

MOCK_PRICE = 150.0
ALGORITHMS = ("twap", "vwap", "pov", "iceberg", "implementation_shortfall")


def _run(algorithm: str, *, symbol: str = "600519", quantity: float = 10_000.0):
    broker = MockBroker()
    broker.connect()
    broker.set_market_price(symbol, MOCK_PRICE)
    # 把执行窗口放在过去：切片时间为历史 → 不触发真实等待（否则每秒 sleep）
    end = datetime.now() - timedelta(minutes=30)
    config = AlgorithmConfig(
        algorithm=AlgorithmType(algorithm),
        symbol=symbol,
        side="buy",
        total_quantity=quantity,
        min_order_size=100,
        start_time=end - timedelta(hours=1),
        end_time=end,
    )
    return AlgorithmFactory.create(config, broker).run()


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_algorithm_results_are_directly_tca_ready(algorithm):
    result = _run(algorithm)
    assert result.filled_quantity > 0

    tca = analyze_algorithm_result(result, arrival_price=MOCK_PRICE)

    assert 0.0 < tca.fill_rate <= 1.0
    assert tca.notional > 0.0
    assert tca.commission >= 0.0
    assert isinstance(tca.is_complete, bool)
    # 算法只暴露聚合成交，适配器必须如实说明这一限制
    assert any("聚合" in note for note in tca.notes)


def test_algorithm_wait_path_is_reachable(monkeypatch):
    """回归：切片时间未到时必须走等待分支。

    该分支曾因漏 `import time` 直接 NameError —— 而"窗口在过去"的用例不会触发它，
    所以这里用未来的窗口 + 注入的 clock 明确覆盖，且不真的 sleep。
    """
    from quant.execution import algorithms as algo_module

    slept: list[float] = []
    monkeypatch.setattr(
        algo_module, "time", types.SimpleNamespace(sleep=slept.append)
    )

    start = datetime.now() + timedelta(seconds=1)
    broker = MockBroker()
    broker.connect()
    broker.set_market_price("600519", MOCK_PRICE)
    config = AlgorithmConfig(
        algorithm=AlgorithmType("twap"),
        symbol="600519",
        side="buy",
        total_quantity=10_000.0,
        min_order_size=100,
        start_time=start,
        end_time=start + timedelta(minutes=10),
    )

    result = algo_module.AlgorithmFactory.create(config, broker).run()

    assert slept, "切片时间未到却没走等待分支"
    assert all(0 < seconds <= 60 for seconds in slept)  # 单次等待封顶 60s
    assert result.slices_executed >= 1


def test_fee_model_commission_flows_into_implementation_shortfall():
    fills = [{"price": 10.0, "quantity": 1000.0}]
    stock_fee = estimate_commission(
        side="sell", price=10.0, quantity=1000.0, asset_type="stock"
    )
    etf_fee = estimate_commission(
        side="sell", price=10.0, quantity=1000.0, asset_type="etf"
    )

    stock = analyze_execution(
        fills, side="sell", target_quantity=1000.0, arrival_price=10.0,
        commission=stock_fee,
    )
    etf = analyze_execution(
        fills, side="sell", target_quantity=1000.0, arrival_price=10.0,
        commission=etf_fee,
    )

    assert stock.commission > etf.commission  # 印花税只在股票卖出方向
    # 差额 = 印花税 5bps + 过户费 0.1bps（ETF 两项都免）：两处口径必须一致
    assert (
        stock.implementation_shortfall_bps - etf.implementation_shortfall_bps
    ) == pytest.approx(5.1, rel=1e-6)


def test_futures_multiplier_and_per_lot_fee_are_independent():
    fills = [{"price": 3010.0, "quantity": 2.0}]

    futures = analyze_execution(
        fills,
        side="buy",
        target_quantity=2.0,
        arrival_price=3000.0,
        multiplier=300.0,
        fee_schedule=ASSET_FEE_PRESETS["futures"],
    )
    assert futures.notional == pytest.approx(3000.0 * 2.0 * 300.0)
    assert futures.commission == pytest.approx(3.0 * 2.0)  # 按手，不随乘数放大

    # 同样的价格冲击在 multiplier=1 时 bps 相近，但因按手费是绝对金额而略有差异
    single = analyze_execution(
        fills, side="buy", target_quantity=2.0, arrival_price=3000.0, multiplier=1.0
    )
    assert futures.implementation_shortfall_bps > single.implementation_shortfall_bps
    assert futures.implementation_shortfall_bps - single.implementation_shortfall_bps < 0.1
