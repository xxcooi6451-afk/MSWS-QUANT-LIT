"""Grafana SLO dashboard contracts (plan 5.2 acceptance: SLO board online)."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from quant.common import monitoring

ROOT = Path(__file__).resolve().parents[2]
GRAFANA = ROOT / "monitoring" / "grafana"
PROVIDER = GRAFANA / "dashboards" / "dashboards.yml"
SLO = GRAFANA / "dashboards" / "vibe-trading-slo.json"
OVERVIEW = GRAFANA / "dashboards" / "vibe-trading-overview.json"
DATASOURCES = GRAFANA / "datasources" / "datasources.yml"
PROMETHEUS = ROOT / "monitoring" / "prometheus" / "prometheus.yml"

KNOWN_FAMILIES = (
    "orders_total",
    "ledger_consistency",
    "ledger_mismatches_total",
    "data_freshness_seconds",
    "data_quality_issues_total",
    "backtest_runs_total",
    "backtest_duration_seconds",
    "factor_scan_rows_total",
    "api_requests_total",
)


def _dashboard() -> dict:
    return json.loads(SLO.read_text(encoding="utf-8"))


def _expressions(panel: dict) -> list[str]:
    return [target.get("expr", "") for target in panel.get("targets", [])]


def _panel_by_title(dashboard: dict, needle: str) -> dict:
    for panel in dashboard["panels"]:
        if needle in panel["title"]:
            return panel
    raise AssertionError(f"panel containing {needle!r} not found")


# -- provisioning ------------------------------------------------------------


def test_provider_loads_dashboard_folder():
    payload = yaml.safe_load(PROVIDER.read_text(encoding="utf-8"))
    assert payload["apiVersion"] == 1
    provider = payload["providers"][0]
    assert provider["type"] == "file"
    # docker-compose mounts ./monitoring/grafana/dashboards here
    assert provider["options"]["path"] == "/etc/grafana/provisioning/dashboards"
    assert provider["disableDeletion"] is False


def test_prometheus_datasource_has_stable_uid():
    payload = yaml.safe_load(DATASOURCES.read_text(encoding="utf-8"))
    prometheus = next(d for d in payload["datasources"] if d["name"] == "Prometheus")
    assert prometheus["uid"] == "prometheus"
    assert prometheus["isDefault"] is True


def test_dashboard_metadata_is_stable():
    dashboard = _dashboard()
    assert dashboard["uid"] == "vibe-trading-slo"
    assert dashboard["title"] == "Vibe Trading SLO"
    assert dashboard["refresh"]
    assert len(dashboard["panels"]) >= 10


def test_all_panels_use_the_prometheus_datasource():
    for panel in _dashboard()["panels"]:
        datasource = panel.get("datasource") or {}
        assert datasource.get("uid") == "prometheus", panel["title"]
        assert panel.get("targets"), panel["title"]
        assert all(expr.strip() for expr in _expressions(panel)), panel["title"]


# -- metric contracts --------------------------------------------------------


def test_panel_queries_reference_exported_metrics():
    # touch every helper so the families exist in the registry
    monitoring.record_order("buy", "filled")
    monitoring.record_ledger_check("live_reconcile", 0)
    monitoring.set_data_freshness("daily_bars", 1.0)
    monitoring.record_data_quality("daily_bars", "probe")
    monitoring.record_backtest("performance", "success", duration=0.1)
    monitoring.record_factor_scan("daily_bars", 1)
    monitoring.API_REQUESTS.labels(method="GET", endpoint="/probe", status="200").inc()

    exported = monitoring.get_metrics().decode("utf-8", "replace")
    referenced: set[str] = set()
    for panel in _dashboard()["panels"]:
        for expr in _expressions(panel):
            hits = {family for family in KNOWN_FAMILIES if family in expr}
            assert hits, f"panel {panel['title']!r} references no known metric: {expr}"
            referenced |= hits

    # the board must cover the SLO metrics, and all of them must be exported
    assert {"orders_total", "ledger_consistency", "data_freshness_seconds"} <= referenced
    for family in sorted(referenced):
        assert family in exported, f"{family} is not exported by monitoring"


def test_slo_thresholds_match_canary_gates():
    dashboard = _dashboard()

    order_steps = _panel_by_title(dashboard, "订单成功率")["fieldConfig"]["defaults"][
        "thresholds"
    ]["steps"]
    assert order_steps[-1]["value"] == 0.95

    ledger_steps = _panel_by_title(dashboard, "账本一致性")["fieldConfig"]["defaults"][
        "thresholds"
    ]["steps"]
    assert ledger_steps[-1]["value"] == 1

    freshness_panel = _panel_by_title(dashboard, "数据新鲜度")
    freshness_steps = freshness_panel["fieldConfig"]["defaults"]["thresholds"]["steps"]
    assert freshness_steps[-1]["value"] == 86400
    assert freshness_panel["fieldConfig"]["defaults"]["unit"] == "s"


# -- overview dashboard drift ------------------------------------------------


def test_overview_dashboard_uses_real_metric_names():
    text = OVERVIEW.read_text(encoding="utf-8")
    for stale in (
        "http_requests_total",
        "http_request_duration_seconds_bucket",
        "factor_mining_tasks_total",
        'job="vibe-trading"',
    ):
        assert stale not in text, f"overview dashboard still references {stale}"

    joined = " ".join(
        expr for panel in json.loads(text)["panels"] for expr in _expressions(panel)
    )
    assert "api_requests_total" in joined
    assert "api_request_duration_seconds_bucket" in joined
    assert "factor_mining_runs_total" in joined
    assert 'job=~"vibe-trading-.*"' in joined


def test_overview_app_metrics_are_exported():
    monitoring.API_REQUESTS.labels(method="GET", endpoint="/probe", status="200").inc()
    monitoring.API_DURATION.labels(method="GET", endpoint="/probe").observe(0.01)
    monitoring.FACTOR_MINING_RUNS.labels(method="gp", status="success").inc()
    exported = monitoring.get_metrics().decode("utf-8", "replace")
    for family in (
        "api_requests_total",
        "api_request_duration_seconds",
        "factor_mining_runs_total",
    ):
        assert family in exported, f"{family} is not exported by monitoring"


def test_overview_job_selector_matches_scrape_configs():
    payload = yaml.safe_load(PROMETHEUS.read_text(encoding="utf-8"))
    jobs = [job["job_name"] for job in payload["scrape_configs"]]
    assert any(job.startswith("vibe-trading-") for job in jobs)
    # the regex used by the dashboard must match at least one configured job
    assert not any(job == "vibe-trading" for job in jobs)
