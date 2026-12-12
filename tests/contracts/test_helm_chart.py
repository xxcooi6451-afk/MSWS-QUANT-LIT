"""Contract: Helm chart must define a parameterizable deployment."""

from __future__ import annotations

from pathlib import Path

HELM = Path(__file__).resolve().parents[2] / "helm" / "vibe-trading"


def test_chart_metadata():
    chart = HELM / "Chart.yaml"
    assert chart.exists(), "Chart.yaml is required"
    text = chart.read_text(encoding="utf-8")
    assert "name: vibe-trading" in text
    assert "apiVersion: v2" in text


def test_values_file_defines_defaults():
    values = HELM / "values.yaml"
    assert values.exists()
    text = values.read_text(encoding="utf-8")
    for key in ("replicaCount", "image", "resources", "persistence", "env", "secrets"):
        assert key in text, f"values.yaml missing key: {key}"


def test_environment_overrides_exist():
    assert (HELM / "values-staging.yaml").exists()
    assert (HELM / "values-production.yaml").exists()

    staging = (HELM / "values-staging.yaml").read_text(encoding="utf-8")
    production = (HELM / "values-production.yaml").read_text(encoding="utf-8")
    assert "replicaCount: 1" in staging
    assert "replicaCount: 2" in production


def test_deployment_template_parameterizes():
    template = HELM / "templates" / "deployment.yaml"
    assert template.exists()
    text = template.read_text(encoding="utf-8")
    assert "{{ .Values.replicaCount }}" in text
    assert "{{ .Values.image.repository }}" in text
    assert "{{ .Values.image.tag }}" in text
    assert "livenessProbe" in text
    assert "readinessProbe" in text
    assert "runAsNonRoot" in text


def test_secret_template_no_hardcoded_credentials():
    template = HELM / "templates" / "secret.yaml"
    text = template.read_text(encoding="utf-8")
    # Secrets must be templated, not hardcoded
    assert "{{ .Values.secrets }}" in text or "range $key, $value := .Values.secrets" in text


def test_pvc_respects_persistence_flag():
    template = HELM / "templates" / "pvc.yaml"
    text = template.read_text(encoding="utf-8")
    assert "persistence.enabled" in text
    assert "{{ .Values.persistence.size }}" in text
