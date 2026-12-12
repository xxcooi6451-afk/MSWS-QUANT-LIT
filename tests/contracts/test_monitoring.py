"""Contract: monitoring infrastructure must define alerts and metrics."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MONITORING = ROOT / "monitoring"


def test_prometheus_rules_exist():
    rules = MONITORING / "prometheus-rules.yaml"
    assert rules.exists(), "prometheus-rules.yaml is required for alerting"


def test_alerting_rules_cover_critical_path():
    text = (MONITORING / "prometheus-rules.yaml").read_text(encoding="utf-8")
    for alert in ("VibeTradingPodDown", "VibeTradingHighMemory", "VibeTradingHealthCheckFailing"):
        assert alert in text, f"missing alert rule: {alert}"


def test_scrape_config_targets_app():
    text = (MONITORING / "prometheus-scrape.yaml").read_text(encoding="utf-8")
    assert "vibe-trading:8899" in text
    assert "/metrics" in text


def test_monitoring_readme_documents_rpo_rto():
    text = (MONITORING / "README.md").read_text(encoding="utf-8")
    assert "RPO" in text
    assert "RTO" in text


def test_deploy_pipeline_generates_sbom():
    deploy = ROOT / ".github" / "workflows" / "deploy.yml"
    text = deploy.read_text(encoding="utf-8")
    assert "sbom" in text.lower(), "CD pipeline must generate SBOM"
    assert "spdx" in text.lower(), "SBOM must use SPDX format"


def test_service_monitor_targets_metrics():
    sm = MONITORING / "servicemonitor.yaml"
    assert sm.exists(), "ServiceMonitor is required for Prometheus Operator"
    text = sm.read_text(encoding="utf-8")
    assert "kind: ServiceMonitor" in text
    assert "/metrics" in text
    assert "interval: 30s" in text


def test_deploy_pipeline_signs_image():
    deploy = ROOT / ".github" / "workflows" / "deploy.yml"
    text = deploy.read_text(encoding="utf-8")
    assert "cosign" in text.lower(), "CD pipeline must include image signing"
    assert "COSIGN_PRIVATE_KEY" in text, "must use cosign key secret"


def test_deploy_pipeline_scans_image_with_trivy():
    deploy = ROOT / ".github" / "workflows" / "deploy.yml"
    text = deploy.read_text(encoding="utf-8")
    assert "trivy" in text.lower(), "CD pipeline must scan images with Trivy"
    assert "HIGH,CRITICAL" in text, "Trivy must block HIGH and CRITICAL findings"
    assert "sarif" in text.lower(), "Trivy results must use SARIF format"


def test_deploy_pipeline_generates_slsa_provenance():
    deploy = ROOT / ".github" / "workflows" / "deploy.yml"
    text = deploy.read_text(encoding="utf-8")
    assert "slsa" in text.lower(), "CD pipeline must generate SLSA provenance"
    assert "slsa-github-generator" in text, "must use slsa-github-generator"
    assert "provenance" in text.lower(), "provenance job must be defined"


def test_deploy_pipeline_runs_osv_scanner():
    deploy = ROOT / ".github" / "workflows" / "deploy.yml"
    text = deploy.read_text(encoding="utf-8")
    assert "osv-scanner" in text.lower(), "CD pipeline must run OSV Scanner"
    assert "requirements-lock.txt" in text, "OSV must scan the lock file"
    assert "COSIGN_PRIVATE_KEY: ${{ secrets.COSIGN_PRIVATE_KEY }}" in text
    assert 'if [ -n "${{ secrets.COSIGN_PRIVATE_KEY }}" ]' not in text
