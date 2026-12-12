"""Alert rules and the rule engine.

Each rule inspects a context dict and either returns an :class:`AlertMessage`
(firing) or ``None`` (silent). Rules are pure and side-effect free, which keeps
them trivially unit-testable and safe to run on every monitoring tick.

Recognised context keys (all optional; a rule stays silent when its inputs are
absent):
  positions:          {symbol: {"market_value": float, "weight": float}}
  total_value:        float
  drawdown:           float (current drawdown as a positive fraction)
  var:                float (portfolio VaR as a fraction)
  daily_loss:         float (realized loss today as a positive fraction)
  order_value:        float
  adv_value:          float (average daily traded value)
  broker_connected:   bool
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from quant.exceptions import ConfigurationError

from .channels import AlertMessage


class AlertRule(ABC):
    """Abstract monitoring rule."""

    name: str = "base"
    severity: str = "warning"

    @abstractmethod
    def evaluate(self, context: dict[str, Any]) -> AlertMessage | None:
        """Return an alert when the condition fires, else ``None``."""
        ...

    def _msg(self, title: str, body: str, key: str,
             metadata: dict[str, Any] | None = None) -> AlertMessage:
        return AlertMessage(
            title=title, body=body, severity=self.severity,
            source=self.name, key=key, metadata=metadata or {},
        )


class PositionLimitRule(AlertRule):
    """Fire when any single position exceeds the weight limit."""

    name = "position_limit"
    severity = "warning"

    def __init__(self, max_position_pct: float = 0.10):
        if not 0 < max_position_pct <= 1:
            raise ConfigurationError("max_position_pct must be in (0, 1]")
        self.max_position_pct = float(max_position_pct)

    def evaluate(self, context: dict[str, Any]) -> AlertMessage | None:
        positions = context.get("positions") or {}
        total = context.get("total_value")
        if not positions:
            return None
        breached: list[str] = []
        for sym, pos in positions.items():
            weight = pos.get("weight")
            if weight is None and total:
                weight = float(pos.get("market_value", 0.0)) / float(total)
            if weight is not None and weight > self.max_position_pct:
                breached.append(f"{sym}={weight:.1%}")
        if not breached:
            return None
        return self._msg(
            title="Position limit breach",
            body=("Positions exceed "
                  f"{self.max_position_pct:.0%}: " + ", ".join(breached)),
            key="position_limit",
            metadata={"limit": self.max_position_pct, "breaches": breached},
        )


class DrawdownRule(AlertRule):
    """Fire when portfolio drawdown exceeds a threshold."""

    name = "drawdown"
    severity = "error"

    def __init__(self, max_drawdown: float = 0.10):
        if not 0 < max_drawdown < 1:
            raise ConfigurationError("max_drawdown must be in (0, 1)")
        self.max_drawdown = float(max_drawdown)

    def evaluate(self, context: dict[str, Any]) -> AlertMessage | None:
        dd = context.get("drawdown")
        if dd is None:
            return None
        dd = float(dd)
        if dd <= self.max_drawdown:
            return None
        return self._msg(
            title="Drawdown limit breach",
            body=f"Current drawdown {dd:.1%} exceeds limit {self.max_drawdown:.1%}",
            key="drawdown",
            metadata={"drawdown": dd, "limit": self.max_drawdown},
        )


class VaRBreachRule(AlertRule):
    """Fire when the day's loss exceeds VaR by a multiple."""

    name = "var_breach"
    severity = "critical"

    def __init__(self, threshold_mult: float = 1.0):
        if threshold_mult <= 0:
            raise ConfigurationError("threshold_mult must be > 0")
        self.threshold_mult = float(threshold_mult)

    def evaluate(self, context: dict[str, Any]) -> AlertMessage | None:
        var = context.get("var")
        loss = context.get("daily_loss")
        if var is None or loss is None:
            return None
        var, loss = float(var), float(loss)
        if var <= 0 or loss <= var * self.threshold_mult:
            return None
        return self._msg(
            title="VaR breach",
            body=(f"Daily loss {loss:.2%} exceeds VaR "
                  f"{var:.2%} x {self.threshold_mult:g}"),
            key="var_breach",
            metadata={"var": var, "daily_loss": loss},
        )


class LiquidityRule(AlertRule):
    """Fire when an order would consume too much of average daily volume."""

    name = "liquidity"
    severity = "warning"

    def __init__(self, max_participation: float = 0.10):
        if not 0 < max_participation <= 1:
            raise ConfigurationError("max_participation must be in (0, 1]")
        self.max_participation = float(max_participation)

    def evaluate(self, context: dict[str, Any]) -> AlertMessage | None:
        order_value = context.get("order_value")
        adv_value = context.get("adv_value")
        if not order_value or not adv_value:
            return None
        participation = float(order_value) / float(adv_value)
        if participation <= self.max_participation:
            return None
        return self._msg(
            title="Liquidity warning",
            body=(f"Order participation {participation:.1%} exceeds "
                  f"{self.max_participation:.1%} of ADV"),
            key="liquidity",
            metadata={"participation": participation, "limit": self.max_participation},
        )


class ConnectivityRule(AlertRule):
    """Fire when the broker connection drops."""

    name = "connectivity"
    severity = "critical"

    def evaluate(self, context: dict[str, Any]) -> AlertMessage | None:
        connected = context.get("broker_connected")
        if connected is None or connected:
            return None
        return self._msg(
            title="Broker disconnected",
            body="Broker connectivity check failed; trading is halted.",
            key="connectivity",
        )


class AlertRuleEngine:
    """Runs a set of rules against a context and collects fired alerts."""

    def __init__(self, rules: list[AlertRule] | None = None):
        self.rules: list[AlertRule] = list(rules) if rules else []

    def add_rule(self, rule: AlertRule) -> None:
        self.rules.append(rule)

    def remove_rule(self, name: str) -> None:
        self.rules = [r for r in self.rules if r.name != name]

    def evaluate(self, context: dict[str, Any]) -> list[AlertMessage]:
        out: list[AlertMessage] = []
        for rule in self.rules:
            try:
                msg = rule.evaluate(context)
            except Exception as exc:  # a broken rule must not stop the engine
                msg = AlertMessage(
                    title=f"Rule error: {rule.name}",
                    body=f"{type(exc).__name__}: {exc}",
                    severity="warning", source="rule_engine",
                    key=f"rule_error:{rule.name}",
                )
            if msg is not None:
                out.append(msg)
        return out


def default_rule_set(
    *, max_position_pct: float = 0.10, max_drawdown: float = 0.10,
    var_mult: float = 1.0, max_participation: float = 0.10,
) -> AlertRuleEngine:
    """A sensible default rule set for portfolio monitoring."""
    return AlertRuleEngine([
        PositionLimitRule(max_position_pct),
        DrawdownRule(max_drawdown),
        VaRBreachRule(var_mult),
        LiquidityRule(max_participation),
        ConnectivityRule(),
    ])


__all__ = [
    "AlertRule", "PositionLimitRule", "DrawdownRule", "VaRBreachRule",
    "LiquidityRule", "ConnectivityRule", "AlertRuleEngine", "default_rule_set",
]
