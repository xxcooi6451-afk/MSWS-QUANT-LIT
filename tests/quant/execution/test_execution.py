"""Tests for execution algorithms, broker adapters, and pre-trade risk."""
from __future__ import annotations

from datetime import datetime

import pytest

from quant.execution.algorithms import (
    AlgorithmConfig,
    AlgorithmFactory,
    AlgorithmType,
)
from quant.execution.brokers import (
    AccountInfo,
    BrokerRegistry,
    MockBroker,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
)
from quant.execution.risk import PreTradeRiskController, RiskLimits

# -- brokers -----------------------------------------------------------------

def test_mock_broker_order_lifecycle() -> None:
    broker = MockBroker({"fill_probability": 1.0})
    broker.connect()
    broker.set_market_price("AAA", 100.0)
    order = Order(symbol="AAA", side=OrderSide.BUY, order_type=OrderType.MARKET, quantity=200)
    report = broker.place_order(order)
    assert report.status == OrderStatus.FILLED
    assert order.filled_qty == 200
    assert order.avg_fill_price is not None
    positions = broker.get_positions()
    assert len(positions) == 1
    assert positions[0].symbol == "AAA"
    assert positions[0].quantity == 200


def test_mock_broker_rejects_below_min() -> None:
    broker = MockBroker()
    broker.connect()
    broker.set_market_price("AAA", 100.0)
    order = Order(symbol="AAA", side=OrderSide.BUY, order_type=OrderType.MARKET, quantity=1)
    report = broker.place_order(order)
    assert report.status == OrderStatus.REJECTED


def test_mock_broker_limit_not_filled() -> None:
    broker = MockBroker({"fill_probability": 1.0})
    broker.connect()
    broker.set_market_price("AAA", 100.0)
    # Buy limit below market -> should not fill.
    order = Order(symbol="AAA", side=OrderSide.BUY, order_type=OrderType.LIMIT,
                  quantity=200, price=90.0)
    report = broker.place_order(order)
    assert report.status == OrderStatus.SUBMITTED


def test_mock_broker_cancel() -> None:
    broker = MockBroker()
    broker.connect()
    broker.set_market_price("AAA", 100.0)
    order = Order(symbol="AAA", side=OrderSide.BUY, order_type=OrderType.LIMIT,
                  quantity=200, price=90.0)
    broker.place_order(order)
    assert broker.cancel_order(order.broker_order_id) is True
    assert broker.get_order(order.broker_order_id).status == OrderStatus.CANCELLED


def test_broker_registry_lists_builtins() -> None:
    for b in ("mock", "commission_bao", "yisheng", "ctp", "simnow"):
        assert b in BrokerRegistry.list_brokers()


# -- algorithms --------------------------------------------------------------

def _algo_config(algo: AlgorithmType, **kw) -> AlgorithmConfig:
    base = {
        "algorithm": algo,
        "symbol": "AAA",
        "side": "buy",
        "total_quantity": 10_000,
        "start_time": datetime(2024, 1, 2, 9, 30),
        "end_time": datetime(2024, 1, 2, 15, 0),
    }
    base.update(kw)
    return AlgorithmConfig(**base)


def test_twap_slices_sum_to_total() -> None:
    broker = MockBroker()
    broker.connect()
    algo = AlgorithmFactory.create(_algo_config(AlgorithmType.TWAP), broker)
    slices = algo.generate_slices()
    assert len(slices) >= 1
    assert sum(s.quantity for s in slices) == pytest.approx(10_000, rel=1e-6)
    # Slices are time-ordered.
    times = [s.scheduled_time for s in slices]
    assert times == sorted(times)


def test_vwap_slices_sum_to_total() -> None:
    broker = MockBroker()
    broker.connect()
    algo = AlgorithmFactory.create(_algo_config(AlgorithmType.VWAP), broker)
    slices = algo.generate_slices()
    assert sum(s.quantity for s in slices) == pytest.approx(10_000, rel=1e-6)


def test_iceberg_display_cap() -> None:
    broker = MockBroker()
    broker.connect()
    algo = AlgorithmFactory.create(
        _algo_config(AlgorithmType.ICEBERG, max_order_size=1000), broker, display_qty=1000
    )
    slices = algo.generate_slices()
    assert all(s.quantity <= 1000 + 1e-6 for s in slices)
    assert sum(s.quantity for s in slices) == pytest.approx(10_000, rel=1e-6)


def test_algorithm_factory_unknown_raises() -> None:
    broker = MockBroker()
    cfg = _algo_config(AlgorithmType.TWAP)
    cfg.algorithm = "nope"  # type: ignore[assignment]
    with pytest.raises(ValueError):
        AlgorithmFactory.create(cfg, broker)


def test_is_algorithm_generates_slices() -> None:
    broker = MockBroker()
    broker.connect()
    algo = AlgorithmFactory.create(
        _algo_config(AlgorithmType.IMPLEMENTATION_SHORTFALL), broker, sigma=0.02, eta=0.1
    )
    slices = algo.generate_slices()
    assert len(slices) >= 1


# -- pre-trade risk ----------------------------------------------------------

def _account(total: float = 1_000_000.0) -> AccountInfo:
    return AccountInfo(
        account_id="ACC",
        total_value=total,
        cash=total,
        buying_power=total,
        margin_used=0.0,
        margin_available=total,
        day_pnl=0.0,
        total_pnl=0.0,
    )


class _MktData:
    def get_mid_price(self, symbol):  # noqa: D102
        return 100.0

    def get_limit_prices(self, symbol):  # noqa: D102
        return 110.0, 90.0

    def get_adv(self, symbol):  # noqa: D102
        return 50_000_000


def test_risk_blacklist_rejects() -> None:
    ctrl = PreTradeRiskController(RiskLimits(blacklist=["BAD"]))
    order = Order(symbol="BAD", side=OrderSide.BUY, order_type=OrderType.LIMIT,
                  quantity=1000, price=100.0)
    ok, results = ctrl.check_order(order, _account(), [], _MktData())
    assert ok is False
    assert any("blacklist" in r.message.lower() for r in results)


def test_risk_position_limit() -> None:
    limits = RiskLimits(max_position_pct=0.05)
    ctrl = PreTradeRiskController(limits)
    # 20,000 shares * 100 = 2,000,000 on a 1,000,000 account => 200% >> 5%
    order = Order(symbol="AAA", side=OrderSide.BUY, order_type=OrderType.LIMIT,
                  quantity=20_000, price=100.0)
    ok, results = ctrl.check_order(order, _account(), [], _MktData())
    assert ok is False
    assert any("Position limit" in r.message for r in results)


def test_risk_accepts_small_order() -> None:
    limits = RiskLimits(max_position_pct=0.50, max_sector_pct=0.90,
                        max_turnover_daily=10.0, blacklist=[])
    ctrl = PreTradeRiskController(limits, {"AAA": "Tech"})
    order = Order(symbol="AAA", side=OrderSide.BUY, order_type=OrderType.LIMIT,
                  quantity=1000, price=100.0)
    ok, results = ctrl.check_order(order, _account(), [], _MktData())
    assert ok is True, [r.message for r in results]


def test_risk_price_limit_blocks() -> None:
    limits = RiskLimits(price_limit_buffer=0.05)
    ctrl = PreTradeRiskController(limits)
    # Limit price at 109 vs limit-up 110 (within 5% buffer) -> blocked.
    order = Order(symbol="AAA", side=OrderSide.BUY, order_type=OrderType.LIMIT,
                  quantity=100, price=109.5)
    ok, results = ctrl.check_order(order, _account(), [], _MktData())
    assert ok is False


def test_risk_sector_concentration() -> None:
    limits = RiskLimits(max_position_pct=1.0, max_sector_pct=0.05)
    ctrl = PreTradeRiskController(limits, {"AAA": "Tech", "BBB": "Tech"})
    positions = [Position(symbol="BBB", quantity=400, avg_cost=100.0,
                          market_value=40_000.0, unrealized_pnl=0.0, realized_pnl=0.0)]
    order = Order(symbol="AAA", side=OrderSide.BUY, order_type=OrderType.LIMIT,
                  quantity=1000, price=100.0)
    ok, results = ctrl.check_order(order, _account(), positions, _MktData())
    assert ok is False
    assert any("Sector" in r.message for r in results)


def test_pov_execute_slice_respects_target_participation():
    from quant.execution.algorithms import (
        AlgorithmConfig,
        AlgorithmType,
        POVAlgorithm,
    )

    class Broker:
        def place_order(self, order):
            return order

    class MarketData:
        @staticmethod
        def get_recent_volume(_symbol):
            return 5000.0

    config = AlgorithmConfig(
        algorithm=AlgorithmType.POV,
        symbol="TEST",
        side="buy",
        total_quantity=1000.0,
    )
    algorithm = POVAlgorithm(
        config,
        Broker(),
        market_data_provider=MarketData(),
        target_pov=0.1,
    )

    order = algorithm.execute_slice(algorithm.generate_slices()[0])

    assert order.quantity == 500.0
