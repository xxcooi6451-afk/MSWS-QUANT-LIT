"""Tests for the real-time event bus and its alerting integration."""
from __future__ import annotations

import pytest

from quant.exceptions import ConfigurationError
from quant.services.alerting import (
    AlertManager,
    AlertRuleEngine,
    ConnectivityRule,
)
from quant.services.realtime import (
    EventBus,
    EventTopics,
    TradingEventPublisher,
)


def test_publish_reaches_subscribers() -> None:
    bus = EventBus()
    received = []
    bus.subscribe(EventTopics.POSITION, received.append)
    bus.publish(EventTopics.POSITION, {"symbol": "AAA", "quantity": 100})
    assert len(received) == 1
    assert received[0].payload["symbol"] == "AAA"


def test_unsubscribe_stops_delivery() -> None:
    bus = EventBus()
    received = []
    unsub = bus.subscribe("t", received.append)
    bus.publish("t", {"a": 1})
    unsub()
    bus.publish("t", {"a": 2})
    assert len(received) == 1


def test_topic_isolation() -> None:
    bus = EventBus()
    a, b = [], []
    bus.subscribe("a", a.append)
    bus.subscribe("b", b.append)
    bus.publish("a", {})
    assert len(a) == 1 and len(b) == 0


def test_history_and_limit() -> None:
    bus = EventBus(history_size=3)
    for i in range(5):
        bus.publish("h", {"i": i})
    hist = bus.history("h")
    assert len(hist) == 3          # bounded by history_size
    assert hist[-1].payload["i"] == 4
    assert bus.history("h", limit=1)[0].payload["i"] == 4


def test_bad_subscriber_does_not_break_others() -> None:
    bus = EventBus()
    good = []

    def bad(event):
        raise RuntimeError("boom")

    bus.subscribe("t", bad)
    bus.subscribe("t", good.append)
    bus.publish("t", {"x": 1})
    assert len(good) == 1


def test_negative_history_size_rejected() -> None:
    with pytest.raises(ConfigurationError):
        EventBus(history_size=-1)


def test_publisher_helpers() -> None:
    bus = EventBus()
    pub = TradingEventPublisher(bus)
    pos, order, pnl, risk, health = [], [], [], [], []
    bus.subscribe(EventTopics.POSITION, pos.append)
    bus.subscribe(EventTopics.ORDER, order.append)
    bus.subscribe(EventTopics.PNL, pnl.append)
    bus.subscribe(EventTopics.RISK, risk.append)
    bus.subscribe(EventTopics.HEALTH, health.append)

    pub.publish_position("AAA", quantity=200, market_value=20_000)
    pub.publish_order("ord-1", "filled", price=100.0)
    pub.publish_pnl(total_pnl=12_000, day_pnl=500)
    pub.publish_risk(var=0.03, drawdown=0.05)
    pub.publish_health("healthy", latency_ms=4.2)

    assert pos[0].payload["symbol"] == "AAA"
    assert order[0].payload["status"] == "filled"
    assert pnl[0].payload["day_pnl"] == 500
    assert risk[0].payload["var"] == 0.03
    assert health[0].payload["status"] == "healthy"


def test_topics_listing() -> None:
    bus = EventBus()
    bus.subscribe("x", lambda e: None)
    bus.publish("y", {})
    assert set(bus.topics()) == {"x", "y"}


def test_alert_manager_publishes_to_bus() -> None:
    """AlertManager.on_dispatch bridges fired alerts onto the event bus."""
    bus = EventBus()
    pub = TradingEventPublisher(bus)
    alerts = []
    bus.subscribe(EventTopics.ALERT, alerts.append)

    from quant.services.alerting import ConsoleChannel

    mgr = AlertManager(
        [ConsoleChannel()],
        AlertRuleEngine([ConnectivityRule()]),
        on_dispatch=lambda rec: pub.publish_alert(rec.message) if rec.success else None,
    )
    mgr.evaluate_and_dispatch({"broker_connected": False})
    assert len(alerts) == 1
    assert alerts[0].payload["severity"] == "critical"
    assert alerts[0].payload["title"] == "Broker disconnected"
