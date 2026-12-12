"""Bridge the daily risk report into the alerting subsystem (plan 6.3).

The daily risk report already collects limit breaches (VaR / drawdown / ...) as
plain strings. This module turns that list into :class:`AlertMessage` objects and
pushes them through the shared :class:`AlertManager`, so a breach reaches the
same channels (console / webhook / Telegram / ...) as the rest of monitoring
instead of only living inside an exported Markdown file.

The dedup key embeds the report date and the breach index, so a breach that
persists across days re-alerts once per day while repeated evaluations of the
same report stay quiet.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from quant.services.alerting import AlertManager, AlertMessage, DispatchRecord

if TYPE_CHECKING:
    from .daily_report import RiskDailyReport


def breach_alerts(
    report: RiskDailyReport,
    *,
    severity: str = "critical",
    source: str = "daily_risk_report",
) -> list[AlertMessage]:
    """Convert a report's breach strings into alert messages (no dispatch)."""
    messages: list[AlertMessage] = []
    for index, breach in enumerate(report.breaches):
        text = str(breach).strip()
        if not text:
            continue
        messages.append(
            AlertMessage(
                title=f"风控限额预警 {report.as_of}",
                body=text,
                severity=severity,
                source=source,
                key=f"risk_breach:{report.as_of}:{index}",
                metadata={
                    "as_of": report.as_of,
                    "breach": text,
                    "worst_var": report.worst_var,
                    "max_drawdown": report.max_drawdown,
                    "portfolio_value": report.portfolio_value,
                },
            )
        )
    return messages


def dispatch_daily_risk_report(
    report: RiskDailyReport,
    manager: AlertManager,
    *,
    severity: str = "critical",
) -> list[DispatchRecord]:
    """Push every breach in ``report`` to ``manager`` (deduplicated)."""
    records: list[DispatchRecord] = []
    for message in breach_alerts(report, severity=severity):
        records.extend(manager.dispatch_message(message))
    return records


__all__ = ["breach_alerts", "dispatch_daily_risk_report"]
