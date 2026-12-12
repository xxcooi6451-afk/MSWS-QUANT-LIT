"""Alert manager: evaluate rules, deduplicate, and fan out to channels.

Deduplication suppresses repeated alerts sharing the same ``key`` within a
configurable window, which keeps a persistently-breached limit from spamming
every monitoring tick. An injectable ``clock`` makes the window deterministic
in tests.
"""
from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from .rules import AlertRuleEngine

if TYPE_CHECKING:
    from .channels import AlertChannel, AlertMessage


@dataclass(frozen=True)
class DispatchRecord:
    """Outcome of sending one alert to one channel."""

    message: AlertMessage
    channel: str
    success: bool
    timestamp: datetime


class AlertManager:
    """Coordinates rules and channels with dedup + history."""

    def __init__(
        self,
        channels: list[AlertChannel],
        rules: AlertRuleEngine | None = None,
        *,
        dedup_window_seconds: int = 300,
        clock: Callable[[], datetime] | None = None,
        on_dispatch: Callable[[DispatchRecord], None] | None = None,
    ):
        self.channels = list(channels)
        self.rules = rules if rules is not None else AlertRuleEngine()
        self.dedup_window = timedelta(seconds=int(dedup_window_seconds))
        self._clock = clock or datetime.now
        self._last_seen: dict[str, datetime] = {}
        self._history: list[DispatchRecord] = []
        self._on_dispatch = on_dispatch

    # -- deduplication -------------------------------------------------------

    def _is_duplicate(self, message: AlertMessage, now: datetime) -> bool:
        last = self._last_seen.get(message.key)
        if last is not None and (now - last) < self.dedup_window:
            return True
        self._last_seen[message.key] = now
        return False

    def reset_dedup(self) -> None:
        self._last_seen.clear()

    # -- dispatch ------------------------------------------------------------

    def dispatch(self, message: AlertMessage) -> list[DispatchRecord]:
        """Send one message to all accepting channels (no dedup)."""
        now = self._clock()
        records: list[DispatchRecord] = []
        for channel in self.channels:
            ok = False
            try:
                ok = bool(channel.send(message))
            except Exception as exc:  # a failing channel must not abort others
                print(f"channel {channel.name} failed: {exc}")
                ok = False
            record = DispatchRecord(message=message, channel=channel.name,
                                    success=ok, timestamp=now)
            records.append(record)
            self._history.append(record)
            if self._on_dispatch is not None:
                with suppress(Exception):  # pragma: no cover
                    self._on_dispatch(record)
        return records

    def evaluate_and_dispatch(self, context: dict[str, Any]) -> list[DispatchRecord]:
        """Run all rules on ``context`` and dispatch non-duplicate alerts."""
        now = self._clock()
        records: list[DispatchRecord] = []
        for message in self.rules.evaluate(context):
            if self._is_duplicate(message, now):
                continue
            records.extend(self.dispatch(message))
        return records

    def dispatch_message(self, message: AlertMessage) -> list[DispatchRecord]:
        """Dispatch a caller-built message with dedup applied.

        Unlike :meth:`dispatch`, a message whose ``key`` was seen inside the
        dedup window is suppressed. This is the entry point for alerts that do
        not come from a rule (e.g. daily risk-report breaches).
        """
        now = self._clock()
        if self._is_duplicate(message, now):
            return []
        return self.dispatch(message)

    # -- introspection -------------------------------------------------------

    @property
    def history(self) -> list[DispatchRecord]:
        return list(self._history)

    def successful_count(self) -> int:
        return sum(1 for r in self._history if r.success)

    def failed_count(self) -> int:
        return sum(1 for r in self._history if not r.success)

    def clear_history(self) -> None:
        self._history.clear()


__all__ = ["AlertManager", "DispatchRecord"]
