"""Tests for the alerting subsystem (channels, rules, manager)."""
from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from quant.exceptions import ConfigurationError
from quant.services.alerting import (
    AlertManager,
    AlertMessage,
    AlertRuleEngine,
    ConnectivityRule,
    ConsoleChannel,
    DingTalkChannel,
    DrawdownRule,
    EmailChannel,
    FeishuChannel,
    LiquidityRule,
    PositionLimitRule,
    TelegramChannel,
    VaRBreachRule,
    WebhookChannel,
    create_channel,
)
from quant.services.alerting.rules import default_rule_set

# -- messages ----------------------------------------------------------------

def test_message_defaults_key_to_title() -> None:
    m = AlertMessage(title="Hi", body="body")
    assert m.key == "Hi"
    assert m.severity == "info"


def test_message_rejects_bad_severity() -> None:
    with pytest.raises(ConfigurationError):
        AlertMessage(title="x", body="y", severity="fatal")


# -- channels ----------------------------------------------------------------

def test_console_channel_records_and_filters() -> None:
    ch = ConsoleChannel(min_severity="warning")
    assert ch.send(AlertMessage(title="i", body="", severity="info")) is False
    assert ch.send(AlertMessage(title="w", body="", severity="warning")) is True
    assert len(ch.sent) == 1


def test_webhook_channel_uses_transport() -> None:
    captured = {}

    def fake(url, payload):
        captured["url"] = url
        captured["payload"] = payload
        return True

    ch = WebhookChannel("https://example.test/hook", transport=fake)
    ok = ch.send(AlertMessage(title="t", body="b", severity="error"))
    assert ok is True
    assert captured["url"] == "https://example.test/hook"
    assert captured["payload"]["title"] == "t"
    assert captured["payload"]["severity"] == "error"


def test_telegram_channel_payload() -> None:
    captured = {}

    def fake(url, payload):
        captured["url"], captured["payload"] = url, payload
        return True

    ch = TelegramChannel("TOKEN", "12345", transport=fake)
    ch.send(AlertMessage(title="boom", body="details"))
    assert "botTOKEN/sendMessage" in captured["url"]
    assert captured["payload"]["chat_id"] == "12345"
    assert "boom" in captured["payload"]["text"]


def test_dingtalk_and_feishu_payload_shapes() -> None:
    seen = {}

    def fake(url, payload):
        seen["payload"] = payload
        return True

    DingTalkChannel("https://oapi.dingtalk.com/robot/send", transport=fake).send(
        AlertMessage(title="T", body="B")
    )
    assert seen["payload"]["msgtype"] == "markdown"

    FeishuChannel("https://open.feishu.cn/hook", transport=fake).send(
        AlertMessage(title="T", body="B")
    )
    assert seen["payload"]["msg_type"] == "text"


def test_email_channel_with_transport() -> None:
    sent = []
    ch = EmailChannel(
        smtp_host="smtp.test", recipients=["a@test"],
        transport=lambda m: sent.append(m) or True,
        min_severity="warning",
    )
    assert ch.send(AlertMessage(title="i", body="", severity="info")) is False
    assert ch.send(AlertMessage(title="e", body="", severity="error")) is True
    assert len(sent) == 1


def test_create_channel_factory() -> None:
    assert isinstance(create_channel("console"), ConsoleChannel)
    with pytest.raises(ConfigurationError):
        create_channel("carrier_pigeon")


# -- rules -------------------------------------------------------------------

def test_position_limit_rule() -> None:
    rule = PositionLimitRule(max_position_pct=0.10)
    assert rule.evaluate({"positions": {"AAA": {"weight": 0.05}}}) is None
    msg = rule.evaluate({"positions": {"AAA": {"weight": 0.30}}})
    assert msg is not None and msg.severity == "warning"
    # weight derived from market_value/total_value when weight absent
    msg2 = rule.evaluate({"positions": {"BBB": {"market_value": 500_000}},
                          "total_value": 1_000_000})
    assert msg2 is not None


def test_drawdown_rule() -> None:
    rule = DrawdownRule(max_drawdown=0.10)
    assert rule.evaluate({"drawdown": 0.05}) is None
    msg = rule.evaluate({"drawdown": 0.20})
    assert msg is not None and msg.severity == "error"


def test_var_breach_rule() -> None:
    rule = VaRBreachRule(threshold_mult=1.0)
    assert rule.evaluate({"var": 0.03, "daily_loss": 0.02}) is None
    msg = rule.evaluate({"var": 0.03, "daily_loss": 0.05})
    assert msg is not None and msg.severity == "critical"


def test_liquidity_rule() -> None:
    rule = LiquidityRule(max_participation=0.10)
    assert rule.evaluate({"order_value": 1_000_000, "adv_value": 50_000_000}) is None
    msg = rule.evaluate({"order_value": 20_000_000, "adv_value": 50_000_000})
    assert msg is not None


def test_connectivity_rule() -> None:
    rule = ConnectivityRule()
    assert rule.evaluate({"broker_connected": True}) is None
    assert rule.evaluate({}) is None
    msg = rule.evaluate({"broker_connected": False})
    assert msg is not None and msg.severity == "critical"


def test_rule_engine_collects_and_survives_bad_rule() -> None:
    class Broken(ConnectivityRule):
        name = "broken"

        def evaluate(self, context):
            raise RuntimeError("boom")

    engine = AlertRuleEngine([PositionLimitRule(0.10), Broken()])
    msgs = engine.evaluate({"positions": {"AAA": {"weight": 0.5}}})
    titles = {m.title for m in msgs}
    assert "Position limit breach" in titles
    assert any("Rule error" in t for t in titles)


def test_rule_engine_add_remove() -> None:
    engine = AlertRuleEngine()
    engine.add_rule(DrawdownRule(0.1))
    assert len(engine.rules) == 1
    engine.remove_rule("drawdown")
    assert len(engine.rules) == 0


def test_default_rule_set() -> None:
    engine = default_rule_set()
    names = {r.name for r in engine.rules}
    assert {"position_limit", "drawdown", "var_breach", "liquidity", "connectivity"} <= names


# -- manager -----------------------------------------------------------------

def _fixed_clock(start: datetime):
    state = {"t": start}

    def now():
        return state["t"]

    def advance(seconds):
        state["t"] = state["t"] + timedelta(seconds=seconds)

    return now, advance


def test_manager_dedup_within_window() -> None:
    now, advance = _fixed_clock(datetime(2024, 1, 1, 9, 30))
    ch = ConsoleChannel()
    mgr = AlertManager([ch], AlertRuleEngine([DrawdownRule(0.10)]),
                       dedup_window_seconds=300, clock=now)
    ctx = {"drawdown": 0.25}

    first = mgr.evaluate_and_dispatch(ctx)
    assert len(first) == 1
    # Same breach again immediately -> suppressed.
    second = mgr.evaluate_and_dispatch(ctx)
    assert second == []
    # After the window -> fires again.
    advance(400)
    third = mgr.evaluate_and_dispatch(ctx)
    assert len(third) == 1


def test_manager_fanout_and_history() -> None:
    ch1, ch2 = ConsoleChannel(), ConsoleChannel()
    mgr = AlertManager([ch1, ch2])
    msg = AlertMessage(title="manual", body="b", severity="warning")
    records = mgr.dispatch(msg)
    assert len(records) == 2
    assert mgr.successful_count() == 2
    assert mgr.failed_count() == 0
    assert len(mgr.history) == 2
    mgr.clear_history()
    assert mgr.history == []


def test_manager_reset_dedup() -> None:
    ch = ConsoleChannel()
    mgr = AlertManager([ch], AlertRuleEngine([ConnectivityRule()]), dedup_window_seconds=9999)
    ctx = {"broker_connected": False}
    assert len(mgr.evaluate_and_dispatch(ctx)) == 1
    assert mgr.evaluate_and_dispatch(ctx) == []
    mgr.reset_dedup()
    assert len(mgr.evaluate_and_dispatch(ctx)) == 1


def test_manager_survives_failing_channel() -> None:
    class Exploding(ConsoleChannel):
        name = "exploding"

        def send(self, message):
            raise RuntimeError("nope")

    mgr = AlertManager([Exploding(), ConsoleChannel()])
    records = mgr.dispatch(AlertMessage(title="x", body=""))
    assert len(records) == 2
    assert mgr.failed_count() == 1
    assert mgr.successful_count() == 1
