"""Contract: Kubernetes manifests must define a production-ready deployment."""

from __future__ import annotations

from pathlib import Path

import pytest

K8S = Path(__file__).resolve().parents[2] / "k8s"

REQUIRED_FILES = [
    "namespace.yaml",
    "serviceaccount.yaml",
    "configmap.yaml",
    "secret.yaml",
    "pvc.yaml",
    "deployment.yaml",
    "service.yaml",
]


def _read(name: str) -> str:
    return (K8S / name).read_text(encoding="utf-8")


@pytest.mark.parametrize("filename", REQUIRED_FILES)
def test_manifest_exists(filename: str):
    assert (K8S / filename).exists(), f"missing k8s manifest: {filename}"


def test_namespace_is_scoped():
    text = _read("namespace.yaml")
    assert "name: vibe-trading" in text
    assert "kind: Namespace" in text


def test_deployment_has_health_probes():
    text = _read("deployment.yaml")
    assert "livenessProbe:" in text
    assert "readinessProbe:" in text
    assert "/api/health" in text


def test_deployment_has_resource_limits():
    text = _read("deployment.yaml")
    assert "resources:" in text
    assert "limits:" in text
    assert "requests:" in text
    assert "memory: 2Gi" in text


def test_deployment_has_security_context():
    text = _read("deployment.yaml")
    assert "runAsNonRoot: true" in text
    assert "automountServiceAccountToken: false" in text


def test_service_exposes_app_port():
    text = _read("service.yaml")
    assert "port: 8899" in text
    assert "targetPort: 8899" in text


def test_pvc_specifies_storage():
    text = _read("pvc.yaml")
    assert "storage: 10Gi" in text
    assert "ReadWriteOnce" in text


def test_secret_covers_api_keys():
    text = _read("secret.yaml")
    for key in ("RDS_API_KEY", "RDS_PROMAX_API_KEY", "TUSHARE_TOKEN", "LLM_API_KEY"):
        assert key in text, f"missing secret key: {key}"
