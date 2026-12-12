"""Daily risk-report -> alerting bridge (plan 6.3: breaches reach channels)."""
from __future__ import annotations

from quant.risk.daily_report import RiskDailyReport
from quant.risk.risk_alerting import breach_alerts, dispatch_daily_risk_report
from quant.services.alerting import AlertManager, ConsoleChannel


def _report(*, as_of: str = "2026-11-11", breaches=None) -> RiskDailyReport:
    return RiskDailyReport(
        as_of=as_of,
        portfolio_value=1_000_000.0,
        var={"0.95": 0.031, "0.99": 0.052},
        cvar={"0.95": 0.041, "0.99": 0.068},
        annualized_volatility=0.22,
        max_drawdown=-0.11,
        breaches=list(breaches if breaches is not None else [
            "VaR 0.0520 exceeds limit 0.0500",
        ]),
    )


def test_breach_alerts_one_message_per_breach():
    report = _report(breaches=["VaR breach A", "Drawdown breach B"])
    messages = breach_alerts(report)
    assert len(messages) == 2
    assert [m.body for m in messages] == ["VaR breach A", "Drawdown breach B"]
    assert all(m.severity == "critical" for m in messages)
    assert all(m.source == "daily_risk_report" for m in messages)
    first = messages[0]
    assert first.metadata["as_of"] == "2026-11-11"
    assert first.metadata["worst_var"] == 0.052
    # keys are date + index stable, so re-rendering the same report is idempotent
    assert [m.key for m in messages] == [m.key for m in breach_alerts(report)]


def test_breach_alerts_skips_blank_and_empty():
    assert breach_alerts(_report(breaches=[])) == []
    assert breach_alerts(_report(breaches=["", "   "])) == []


def test_breach_alerts_severity_override():
    messages = breach_alerts(_report(), severity="warning")
    assert messages[0].severity == "warning"


def test_dispatch_sends_then_dedups_same_day():
    channel = ConsoleChannel()
    manager = AlertManager(channels=[channel])
    report = _report()

    first = dispatch_daily_risk_report(report, manager)
    assert len(first) == 1
    assert first[0].success is True
    assert channel.sent[0].body == report.breaches[0]

    # Same report (same day, same breach index) is suppressed by dedup.
    assert dispatch_daily_risk_report(report, manager) == []
    assert len(channel.sent) == 1


def test_dispatch_realerts_on_new_day():
    channel = ConsoleChannel()
    manager = AlertManager(channels=[channel])

    dispatch_daily_risk_report(_report(as_of="2026-11-11"), manager)
    dispatch_daily_risk_report(_report(as_of="2026-11-12"), manager)
    assert len(channel.sent) == 2


def test_dispatch_without_breaches_is_silent():
    channel = ConsoleChannel()
    manager = AlertManager(channels=[channel])
    assert dispatch_daily_risk_report(_report(breaches=[]), manager) == []
    assert channel.sent == []
