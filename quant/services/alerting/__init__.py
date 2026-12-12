"""Alerting subsystem: channels, rules, and a dispatching manager."""
from __future__ import annotations

from .channels import (
    AlertChannel,
    AlertMessage,
    ConsoleChannel,
    DingTalkChannel,
    EmailChannel,
    FeishuChannel,
    HttpTransport,
    TelegramChannel,
    WebhookChannel,
    create_channel,
)
from .manager import AlertManager, DispatchRecord
from .rules import (
    AlertRule,
    AlertRuleEngine,
    ConnectivityRule,
    DrawdownRule,
    LiquidityRule,
    PositionLimitRule,
    VaRBreachRule,
)

__all__ = [
    "AlertChannel", "AlertMessage", "ConsoleChannel", "DingTalkChannel",
    "EmailChannel", "FeishuChannel", "HttpTransport", "TelegramChannel",
    "WebhookChannel", "create_channel",
    "AlertRule", "AlertRuleEngine", "ConnectivityRule", "DrawdownRule",
    "LiquidityRule", "PositionLimitRule", "VaRBreachRule",
    "AlertManager", "DispatchRecord",
]
