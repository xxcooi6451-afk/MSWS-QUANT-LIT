"""In-process real-time event bus.

Provides a tiny publish/subscribe hub used to fan out live trading events
(positions, orders, PnL, alerts) to subscribers such as a WebSocket gateway.
It is deliberately transport-agnostic and thread-safe so it can be unit-tested
without a web server.
"""
from __future__ import annotations

import threading
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from quant.exceptions import ConfigurationError

Subscriber = Callable[["Event"], None]


@dataclass(frozen=True)
class Event:
    """A single real-time event."""

    topic: str
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)

    def as_dict(self) -> dict[str, Any]:
        return {
            "topic": self.topic,
            "payload": dict(self.payload),
            "timestamp": self.timestamp.isoformat(),
        }


class EventBus:
    """Thread-safe publish/subscribe hub with per-topic replay history."""

    def __init__(self, *, history_size: int = 100):
        if history_size < 0:
            raise ConfigurationError("history_size must be >= 0")
        self._subscribers: dict[str, list[Subscriber]] = defaultdict(list)
        self._history: dict[str, deque[Event]] = defaultdict(
            lambda: deque(maxlen=history_size)
        )
        self._lock = threading.RLock()

    # -- subscription --------------------------------------------------------

    def subscribe(self, topic: str, callback: Subscriber) -> Callable[[], None]:
        """Register ``callback`` for ``topic``; returns an unsubscribe function."""
        with self._lock:
            self._subscribers[topic].append(callback)

        def _unsubscribe() -> None:
            with self._lock:
                subs = self._subscribers.get(topic, [])
                if callback in subs:
                    subs.remove(callback)

        return _unsubscribe

    def subscriber_count(self, topic: str) -> int:
        with self._lock:
            return len(self._subscribers.get(topic, []))

    # -- publishing ----------------------------------------------------------

    def publish(self, topic: str, payload: dict[str, Any] | None = None) -> Event:
        """Publish an event to all topic subscribers."""
        event = Event(topic=topic, payload=dict(payload or {}))
        with self._lock:
            self._history[topic].append(event)
            subscribers = list(self._subscribers.get(topic, []))

        for cb in subscribers:
            try:
                cb(event)
            except Exception as exc:  # one bad subscriber must not break others
                print(f"event subscriber error on {topic}: {exc}")
        return event

    # -- history -------------------------------------------------------------

    def history(self, topic: str, limit: int | None = None) -> list[Event]:
        with self._lock:
            events = list(self._history.get(topic, []))
        return events[-limit:] if limit else events

    def topics(self) -> list[str]:
        with self._lock:
            return sorted(set(self._subscribers) | set(self._history))


class EventTopics:
    """Canonical topic names (avoid typos across publishers/subscribers)."""

    POSITION = "position"
    ORDER = "order"
    FILL = "fill"
    PNL = "pnl"
    ALERT = "alert"
    RISK = "risk"
    HEALTH = "health"


class TradingEventPublisher:
    """Typed helpers that wrap an :class:`EventBus`."""

    def __init__(self, bus: EventBus):
        self.bus = bus

    def publish_position(self, symbol: str, **fields: Any) -> Event:
        return self.bus.publish(EventTopics.POSITION, {"symbol": symbol, **fields})

    def publish_order(self, order_id: str, status: str, **fields: Any) -> Event:
        return self.bus.publish(
            EventTopics.ORDER, {"order_id": order_id, "status": status, **fields}
        )

    def publish_fill(
        self,
        order_id: str,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
        **fields: Any,
    ) -> Event:
        return self.bus.publish(
            EventTopics.FILL,
            {
                "order_id": order_id,
                "symbol": symbol,
                "side": side,
                "quantity": quantity,
                "price": price,
                **fields,
            },
        )

    def publish_pnl(self, total_pnl: float, day_pnl: float, **fields: Any) -> Event:
        return self.bus.publish(
            EventTopics.PNL,
            {"total_pnl": total_pnl, "day_pnl": day_pnl, **fields},
        )

    def publish_alert(self, message: Any) -> Event:
        payload = message.as_dict() if hasattr(message, "as_dict") else dict(message)
        return self.bus.publish(EventTopics.ALERT, payload)

    def publish_risk(self, **fields: Any) -> Event:
        return self.bus.publish(EventTopics.RISK, dict(fields))

    def publish_health(self, status: str, **fields: Any) -> Event:
        return self.bus.publish(EventTopics.HEALTH, {"status": status, **fields})


__all__ = ["Event", "EventBus", "EventTopics", "TradingEventPublisher"]
