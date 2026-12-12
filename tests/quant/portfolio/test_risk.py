"""风控链的测试（quant/portfolio/risk.py，此前 0% 覆盖）。"""
from __future__ import annotations

import pytest

from quant.exceptions import ConfigurationError
from quant.portfolio.risk import (
    CircuitBreaker,
    DrawdownGate,
    OrderIntent,
    PositionCap,
    RiskContext,
    RiskPlugin,
    RiskPluginChain,
)


def _ctx(shares=None, avg_cost=None, cash=100000.0, date="2024-01-02"):
    return RiskContext(bar={}, cash=cash, shares=shares or {},
                       avg_cost=avg_cost or {}, date=date)


def _order(sid="A", qty=100, price=10.0, side="buy", date="2024-01-02"):
    return OrderIntent(sid, qty, price, side, date)


class TestPositionCap:
    def test_allows_within_cap(self):
        dec = PositionCap(200).evaluate(_ctx(shares={"A": 50}), _order(qty=100))
        assert dec.action == "allow"

    def test_blocks_above_cap(self):
        dec = PositionCap(100).evaluate(_ctx(shares={"A": 50}), _order(qty=100))
        assert dec.action == "block"
        assert dec.plugin == "position_cap"

    def test_sell_is_not_capped(self):
        dec = PositionCap(1).evaluate(_ctx(shares={"A": 999}),
                                      _order(side="sell"))
        assert dec.action == "allow"

    def test_invalid_cap_is_rejected(self):
        with pytest.raises(ConfigurationError):
            PositionCap(0)


class TestDrawdownGate:
    def test_allows_without_cost_basis(self):
        assert DrawdownGate(0.1).evaluate(_ctx(), _order()).action == "allow"

    def test_blocks_when_drawdown_exceeds(self):
        ctx = _ctx(shares={"A": 100}, avg_cost={"A": 10.0})
        assert DrawdownGate(0.1).evaluate(ctx, _order(price=8.0)).action == "block"

    def test_allows_within_threshold(self):
        ctx = _ctx(shares={"A": 100}, avg_cost={"A": 10.0})
        assert DrawdownGate(0.1).evaluate(ctx, _order(price=9.8)).action == "allow"

    def test_sell_is_not_gated(self):
        ctx = _ctx(shares={"A": 100}, avg_cost={"A": 10.0})
        dec = DrawdownGate(0.1).evaluate(ctx, _order(side="sell", price=1.0))
        assert dec.action == "allow"

    def test_invalid_threshold_is_rejected(self):
        with pytest.raises(ConfigurationError):
            DrawdownGate(1.5)


class TestCircuitBreaker:
    def test_accumulates_within_the_day(self):
        cb = CircuitBreaker(1500)
        assert cb.evaluate(_ctx(), _order(qty=100, price=10)).action == "allow"
        assert cb.evaluate(_ctx(), _order(qty=40, price=10)).action == "allow"

    def test_blocks_when_exceeded(self):
        cb = CircuitBreaker(1500)
        cb.evaluate(_ctx(), _order(qty=100, price=10))          # 1000
        assert cb.evaluate(_ctx(), _order(qty=60, price=10)).action == "block"

    def test_resets_on_the_next_day(self):
        cb = CircuitBreaker(1500)
        cb.evaluate(_ctx(date="2024-01-02"), _order(qty=100, price=10))
        dec = cb.evaluate(_ctx(date="2024-01-03"), _order(qty=100, price=10))
        assert dec.action == "allow"

    def test_manual_reset_clears_state(self):
        cb = CircuitBreaker(1500)
        cb.evaluate(_ctx(), _order(qty=100, price=10))
        cb.reset()
        assert cb.notional == 0.0

    def test_sell_does_not_consume_budget(self):
        cb = CircuitBreaker(1500)
        cb.evaluate(_ctx(), _order(side="sell", qty=1000, price=10))
        assert cb.notional == 0.0

    def test_invalid_limit_is_rejected(self):
        with pytest.raises(ConfigurationError):
            CircuitBreaker(0)


class _Spy(RiskPlugin):
    name = "spy"

    def __init__(self):
        self.seen = []

    def evaluate(self, ctx, order):
        self.seen.append(order.security_id)
        return self._allow()


class TestChain:
    def test_allows_when_nothing_blocks(self):
        chain = RiskPluginChain([PositionCap(1000)])
        dec, event = chain.evaluate(_ctx(), _order(qty=100))
        assert dec.action == "allow"
        assert event is None

    def test_first_block_short_circuits_rest(self):
        spy = _Spy()
        chain = RiskPluginChain([PositionCap(1), spy])
        dec, _ = chain.evaluate(_ctx(), _order(qty=100))
        assert dec.action == "block"
        assert spy.seen == []

    def test_reject_event_is_recorded(self):
        chain = RiskPluginChain([PositionCap(1)])
        chain.evaluate(_ctx(), _order(qty=100))
        assert len(chain.rejected) == 1
        assert chain.rejected[0].plugin == "position_cap"

    def test_single_plugin_is_wrapped(self):
        assert len(RiskPluginChain(PositionCap(10)).plugins) == 1

    def test_empty_chain_is_rejected(self):
        with pytest.raises(ConfigurationError, match="不允许为空"):
            RiskPluginChain([])

    def test_non_plugin_is_rejected(self):
        with pytest.raises(ConfigurationError, match="非法风控插件"):
            RiskPluginChain([object()])

    def test_rejected_since_filters_by_date(self):
        chain = RiskPluginChain([PositionCap(1)])
        chain.evaluate(_ctx(date="2024-01-02"), _order(qty=10, date="2024-01-02"))
        chain.evaluate(_ctx(date="2024-01-03"), _order(qty=10, date="2024-01-03"))
        assert len(chain.rejected_since()) == 2
        assert len(chain.rejected_since("2024-01-03")) == 1
