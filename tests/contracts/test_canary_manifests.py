"""Canary (Argo Rollouts) manifest contracts for plan 5.1."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from quant.common import monitoring

ROOT = Path(__file__).resolve().parents[2]
CANARY_DIR = ROOT / "k8s" / "canary"
HELM = ROOT / "helm" / "vibe-trading"


def _load(path: Path) -> dict:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


@pytest.fixture(scope="module")
def rollout() -> dict:
    return _load(CANARY_DIR / "rollout.yaml")


@pytest.fixture(scope="module")
def analysis() -> dict:
    return _load(CANARY_DIR / "analysistemplate.yaml")


# -- rollout -----------------------------------------------------------------


def test_rollout_uses_canary_strategy_with_progressive_weights(rollout):
    assert rollout["kind"] == "Rollout"
    assert rollout["apiVersion"].startswith("argoproj.io/")

    canary = rollout["spec"]["strategy"]["canary"]
    weights = [
        step["setWeight"] for step in canary["steps"] if "setWeight" in step
    ]
    pauses = [step for step in canary["steps"] if "pause" in step]
    assert weights == [10, 25, 50, 100]
    assert len(pauses) == 3
    assert all("duration" in pause["pause"] for pause in pauses)
    assert canary["maxUnavailable"] == 0


def test_rollout_references_analysis_and_rollback(rollout):
    canary = rollout["spec"]["strategy"]["canary"]
    templates = canary["analysis"]["templates"]
    assert templates[0]["templateName"] == "vibe-trading-canary"
    assert canary["analysis"]["startingStep"] == 1

    annotations = rollout["metadata"]["annotations"]
    assert "helm rollback" in annotations["vibe-trading/rollback"]

    container = rollout["spec"]["template"]["spec"]["containers"][0]
    probe_path = container["readinessProbe"]["httpGet"]["path"]
    assert probe_path == "/api/health"


# -- analysis template -------------------------------------------------------


def test_analysis_gates_on_business_metrics(analysis):
    assert analysis["kind"] == "AnalysisTemplate"
    metrics = {metric["name"]: metric for metric in analysis["spec"]["metrics"]}
    assert {"order-success-rate", "ledger-consistency", "data-freshness"} <= set(metrics)

    for metric in metrics.values():
        provider = metric["provider"]["prometheus"]
        assert provider["address"].startswith("http")
        assert provider["query"].strip()
        assert metric["successCondition"]
        assert metric["failureLimit"] >= 1  # fail fast -> abort canary

    assert metrics["order-success-rate"]["successCondition"] == "result[0] >= 0.95"
    assert metrics["ledger-consistency"]["successCondition"] == "result[0] >= 1"


def test_analysis_queries_reference_exported_metrics(analysis):
    # touch each helper so the families exist in the registry
    monitoring.record_order("buy", "filled")
    monitoring.record_ledger_check("live_reconcile", 0)
    monitoring.set_data_freshness("daily_bars", 1.0)
    exported = monitoring.get_metrics().decode("utf-8", "replace")

    queries = " ".join(
        metric["provider"]["prometheus"]["query"]
        for metric in analysis["spec"]["metrics"]
    )
    for metric_name in ("orders_total", "ledger_consistency", "data_freshness_seconds"):
        assert metric_name in queries, f"{metric_name} missing from canary queries"
        assert metric_name in exported, f"{metric_name} is not exported by monitoring"


# -- kustomize + helm --------------------------------------------------------


def test_canary_kustomization_references_existing_files():
    kustomization = _load(CANARY_DIR / "kustomization.yaml")
    assert kustomization["kind"] == "Kustomization"
    for resource in kustomization["resources"]:
        target = (CANARY_DIR / resource).resolve()
        assert target.exists(), f"missing kustomize resource: {resource}"
    patches = kustomization["patchesStrategicMerge"]
    assert all((CANARY_DIR / patch).exists() for patch in patches)


def test_helm_rollout_is_opt_in_and_configured():
    values = _load(HELM / "values.yaml")
    rollout_values = values["rollout"]
    assert rollout_values["enabled"] is False  # default keeps plain Deployment

    weights = [
        step["setWeight"] for step in rollout_values["steps"] if "setWeight" in step
    ]
    assert weights == [10, 25, 50, 100]
    assert rollout_values["metrics"]["orderSuccessRate"]["query"].strip()
    assert rollout_values["metrics"]["ledgerConsistency"]["query"].strip()

    template = (HELM / "templates" / "rollout.yaml").read_text(encoding="utf-8")
    assert "kind: Rollout" in template
    assert "kind: AnalysisTemplate" in template
    assert ".Values.rollout.enabled" in template
    assert "setWeight" in template


def test_helm_template_uses_existing_helpers_only():
    template = (HELM / "templates" / "rollout.yaml").read_text(encoding="utf-8")
    helpers = (HELM / "templates" / "_helpers.tpl").read_text(encoding="utf-8")
    for helper in (
        "vibe-trading.name",
        "vibe-trading.fullname",
        "vibe-trading.labels",
    ):
        assert helper in template
        assert f'define "{helper}"' in helpers
    # helpers that do not exist in this chart must not be referenced
    assert 'include "vibe-trading.selectorLabels"' not in template
    assert 'include "vibe-trading.serviceAccountName"' not in template
