"""Alert rules and Alertmanager routing contracts (plan 5.2)."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from quant.common import monitoring

ROOT = Path(__file__).resolve().parents[2]
RULES = ROOT / "monitoring" / "prometheus-rules.yaml"
ALERTMANAGER = ROOT / "monitoring" / "alertmanager" / "alertmanager.yml"

VIBE_METRICS = (
    "orders_total",
    "backtest_runs_total",
    "backtest_duration_seconds",
    "data_freshness_seconds",
    "data_quality_issues_total",
    "ledger_consistency",
    "ledger_mismatches_total",
    "factor_scan_rows_total",
)


def _rules() -> list[dict]:
    payload = yaml.safe_load(RULES.read_text(encoding="utf-8"))
    return [rule for group in payload["groups"] for rule in group["rules"]]


def test_every_alert_has_severity_and_runbook_link():
    rules = _rules()
    assert rules
    for rule in rules:
        labels = rule.get("labels") or {}
        annotations = rule.get("annotations") or {}
        assert labels.get("severity") in {"critical", "warning"}, rule["alert"]
        assert labels.get("priority") in {"P1", "P2"}, rule["alert"]
        assert annotations.get("runbook_url"), rule["alert"]
        assert annotations.get("summary") and annotations.get("description")


def test_alert_names_are_unique():
    names = [rule["alert"] for rule in _rules()]
    assert len(names) == len(set(names))


def test_business_alerts_reference_exported_metrics():
    payload = yaml.safe_load(RULES.read_text(encoding="utf-8"))
    groups = {group["name"]: group for group in payload["groups"]}
    business = groups["vibe-trading-business-alerts"]["rules"]
    assert business

    referenced = set()
    for rule in business:
        referenced.update(re.findall(r"[a-z_]+_total|[a-z_]+_seconds\b", rule["expr"]))

    # touch every helper so the metric families exist in the registry
    monitoring.record_order("buy", "filled")
    monitoring.record_backtest("performance", "success", duration=0.1)
    monitoring.set_data_freshness("daily_bars", 1.0)
    monitoring.record_data_quality("daily_bars", "probe")
    monitoring.record_ledger_check("live_reconcile", 0)
    monitoring.record_factor_scan("daily_bars", 1)
    exported = monitoring.get_metrics().decode("utf-8", "replace")

    for metric in referenced & set(VIBE_METRICS):
        assert metric in exported, f"alert references {metric} but it is not exported"

    assert referenced & set(VIBE_METRICS), "business alerts must use the new metrics"


def test_alertmanager_routes_p1_and_p2_separately():
    payload = yaml.safe_load(ALERTMANAGER.read_text(encoding="utf-8"))
    receivers = {recv["name"]: recv for recv in payload["receivers"]}
    assert "p1-oncall" in receivers
    assert "p2-email" in receivers
    # P1 must page (webhook), P2 must not
    assert receivers["p1-oncall"].get("webhook_configs")
    assert not receivers["p2-email"].get("webhook_configs")

    routes = payload["route"]["routes"]
    p1 = [r for r in routes if (r.get("match") or {}).get("priority") == "P1"]
    p2 = [r for r in routes if (r.get("match") or {}).get("severity") == "warning"]
    assert p1 and p1[0]["receiver"] == "p1-oncall"
    assert p2 and p2[0]["receiver"] == "p2-email"


@pytest.mark.parametrize("path", [RULES, ALERTMANAGER])
def test_monitoring_configs_are_valid_yaml(path):
    assert yaml.safe_load(path.read_text(encoding="utf-8"))
