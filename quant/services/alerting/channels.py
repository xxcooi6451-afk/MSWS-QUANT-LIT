"""Alert delivery channels.

Every channel implements :meth:`AlertChannel.send`. Network I/O goes through an
injectable :class:`HttpTransport` (default: ``urllib``), so channels are fully
testable offline by passing a fake transport.
"""
from __future__ import annotations

import json
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from quant.exceptions import ConfigurationError

SEVERITY_ORDER = ["info", "warning", "error", "critical"]


@dataclass(frozen=True)
class AlertMessage:
    """A single alert payload."""

    title: str
    body: str
    severity: str = "info"
    source: str = ""
    key: str = ""                 # dedup key; defaults to title
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.severity not in SEVERITY_ORDER:
            raise ConfigurationError(
                f"severity must be one of {SEVERITY_ORDER}, got {self.severity!r}"
            )
        if not self.key:
            object.__setattr__(self, "key", self.title)

    def as_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "body": self.body,
            "severity": self.severity,
            "source": self.source,
            "key": self.key,
            "metadata": dict(self.metadata),
        }

    def to_text(self) -> str:
        head = f"[{self.severity.upper()}] {self.title}"
        return f"{head}\n{self.body}" if self.body else head


class HttpTransport(Protocol):
    """Minimal transport contract: POST a JSON payload, return success."""

    def __call__(self, url: str, payload: dict[str, Any]) -> bool:  # pragma: no cover
        ...


def _default_transport(url: str, payload: dict[str, Any]) -> bool:
    """POST ``payload`` as JSON using urllib (no third-party deps)."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:  # noqa: S310
            status: int = resp.status
            return 200 <= status < 300
    except Exception as exc:  # pragma: no cover - network path
        print(f"alert transport error: {exc}")
        return False


class AlertChannel(ABC):
    """Abstract alert channel."""

    name: str = "base"

    def __init__(self, *, min_severity: str = "info"):
        if min_severity not in SEVERITY_ORDER:
            raise ConfigurationError(f"invalid min_severity: {min_severity!r}")
        self.min_severity = min_severity

    def accepts(self, message: AlertMessage) -> bool:
        return SEVERITY_ORDER.index(message.severity) >= SEVERITY_ORDER.index(self.min_severity)

    @abstractmethod
    def send(self, message: AlertMessage) -> bool:
        """Deliver ``message``; return True on success."""
        ...


class ConsoleChannel(AlertChannel):
    """Prints alerts (and records them) — useful for local runs and tests."""

    name = "console"

    def __init__(self, *, min_severity: str = "info"):
        super().__init__(min_severity=min_severity)
        self.sent: list[AlertMessage] = []

    def send(self, message: AlertMessage) -> bool:
        if not self.accepts(message):
            return False
        self.sent.append(message)
        print(message.to_text())
        return True


class WebhookChannel(AlertChannel):
    """Generic JSON webhook channel."""

    name = "webhook"

    def __init__(self, url: str, *, transport: Callable[[str, dict[str, Any]], bool] | None = None,
                 min_severity: str = "info"):
        super().__init__(min_severity=min_severity)
        if not url:
            raise ConfigurationError("webhook url required")
        self.url = url
        self._transport = transport or _default_transport

    def build_payload(self, message: AlertMessage) -> dict[str, Any]:
        return message.as_dict()

    def send(self, message: AlertMessage) -> bool:
        if not self.accepts(message):
            return False
        return bool(self._transport(self.url, self.build_payload(message)))


class TelegramChannel(WebhookChannel):
    """Telegram bot channel."""

    name = "telegram"

    def __init__(self, bot_token: str, chat_id: str, *,
                 transport: Callable[[str, dict[str, Any]], bool] | None = None, min_severity: str = "info"):
        if not bot_token or not chat_id:
            raise ConfigurationError("telegram bot_token and chat_id required")
        self.bot_token = bot_token
        self.chat_id = chat_id
        super().__init__(
            f"https://api.telegram.org/bot{bot_token}/sendMessage",
            transport=transport, min_severity=min_severity,
        )

    def build_payload(self, message: AlertMessage) -> dict[str, Any]:
        return {"chat_id": self.chat_id, "text": message.to_text()}


class DingTalkChannel(WebhookChannel):
    """DingTalk (钉钉) robot webhook channel."""

    name = "dingtalk"

    def build_payload(self, message: AlertMessage) -> dict[str, Any]:
        return {
            "msgtype": "markdown",
            "markdown": {
                "title": message.title,
                "text": f"### {message.title}\n\n{message.body}",
            },
        }


class FeishuChannel(WebhookChannel):
    """Feishu (飞书) custom-bot webhook channel."""

    name = "feishu"

    def build_payload(self, message: AlertMessage) -> dict[str, Any]:
        return {
            "msg_type": "text",
            "content": {"text": message.to_text()},
        }


class EmailChannel(AlertChannel):
    """SMTP email channel (transport injectable for tests)."""

    name = "email"

    def __init__(self, *, smtp_host: str, smtp_port: int = 587,
                 username: str = "", password: str = "",
                 sender: str = "", recipients: list[str] | None = None,
                 transport: Callable[[AlertMessage], bool] | None = None,
                 min_severity: str = "warning"):
        super().__init__(min_severity=min_severity)
        if not smtp_host or not recipients:
            raise ConfigurationError("email smtp_host and recipients required")
        self.smtp_host = smtp_host
        self.smtp_port = int(smtp_port)
        self.username = username
        self.password = password
        self.sender = sender or username
        self.recipients = list(recipients)
        self._transport = transport

    def send(self, message: AlertMessage) -> bool:
        if not self.accepts(message):
            return False
        if self._transport is not None:
            return bool(self._transport(message))
        return self._smtp_send(message)  # pragma: no cover - network path

    def _smtp_send(self, message: AlertMessage) -> bool:  # pragma: no cover
        import smtplib
        from email.mime.text import MIMEText

        msg = MIMEText(message.to_text())
        msg["Subject"] = message.title
        msg["From"] = self.sender
        msg["To"] = ", ".join(self.recipients)
        try:
            with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=10) as server:
                server.starttls()
                if self.username:
                    server.login(self.username, self.password)
                server.sendmail(self.sender, self.recipients, msg.as_string())
        except Exception as exc:
            print(f"email alert error: {exc}")
            return False
        else:
            return True


def create_channel(name: str, **params: Any) -> AlertChannel:
    """Factory for alert channels by name."""
    registry: dict[str, Callable[..., AlertChannel]] = {
        "console": ConsoleChannel,
        "webhook": WebhookChannel,
        "telegram": TelegramChannel,
        "dingtalk": DingTalkChannel,
        "feishu": FeishuChannel,
        "email": EmailChannel,
    }
    if name not in registry:
        raise ConfigurationError(
            f"unknown channel {name!r}; available: {sorted(registry)}"
        )
    return registry[name](**params)


__all__ = [
    "AlertMessage", "AlertChannel", "ConsoleChannel", "WebhookChannel",
    "TelegramChannel", "DingTalkChannel", "FeishuChannel", "EmailChannel",
    "HttpTransport", "create_channel", "SEVERITY_ORDER",
]
