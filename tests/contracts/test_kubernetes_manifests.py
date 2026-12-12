"""Contracts for the local Kubernetes deployment manifests."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
K8S = ROOT / "k8s"


def _read(name: str) -> str:
    path = K8S / name
    assert path.is_file(), f"missing Kubernetes manifest: {name}"
    return path.read_text(encoding="utf-8")


def test_required_manifests_exist():
    expected = {
        "namespace.yaml",
        "configmap.yaml",
        "secret.yaml",
        "serviceaccount.yaml",
        "pvc.yaml",
        "backup-pvc.yaml",
        "service.yaml",
        "deployment.yaml",
        "networkpolicy.yaml",
    }
    actual = {path.name for path in K8S.glob("*.yaml")} if K8S.is_dir() else set()
    assert expected <= actual, f"missing manifests: {sorted(expected - actual)}"


def test_namespace_and_resources_use_vibe_trading_namespace():
    for name in (
        "configmap.yaml", "secret.yaml", "serviceaccount.yaml",
        "backup-pvc.yaml", "pvc.yaml", "service.yaml", "deployment.yaml",
    ):
        assert "namespace: vibe-trading" in _read(name), name


def test_runtime_security_defaults_are_enabled():
    config = _read("configmap.yaml")
    assert 'VIBE_AUTH_DISABLED: "0"' in config
    assert 'VIBE_DISABLE_CSRF: "0"' in config
    assert 'RDS_VERIFY_TLS: "true"' in config

    deployment = _read("deployment.yaml")
    assert "runAsNonRoot: true" in deployment
    assert "runAsUser: 1000" in deployment
    assert "automountServiceAccountToken: false" in deployment
    assert "serviceAccountName: vibe-trading" in deployment


def test_network_policy_restricts_ingress():
    policy = _read("networkpolicy.yaml")
    assert "kind: NetworkPolicy" in policy
    assert "policyTypes" in policy
    assert "Ingress" in policy
    assert "monitoring" in policy


def test_risk_report_cronjob_runs_the_daily_job():
    cronjob = _read("cronjob-risk-report.yaml")
    assert "kind: CronJob" in cronjob
    assert "deploy.daily_risk_report" in cronjob
    # A breach exits 1 on purpose; retrying would double-page.
    assert "backoffLimit: 0" in cronjob
    assert "restartPolicy: Never" in cronjob


def test_kustomization_registers_the_risk_report_cronjob():
    kustomization = _read("kustomization.yaml")
    assert "cronjob-risk-report.yaml" in kustomization


def test_data_inspection_cronjob_persists_its_report():
    cronjob = _read("cronjob-data-inspection.yaml")
    assert "kind: CronJob" in cronjob
    assert "deploy.daily_inspection" in cronjob
    # The report path is what backtest provenance records, so it must live on
    # the persistent data volume rather than an emptyDir.
    assert "/app/deploy/data/inspection" in cronjob
    assert "claimName: vibe-trading-data" in cronjob
    assert "restartPolicy: Never" in cronjob


def test_kustomization_registers_the_data_inspection_cronjob():
    kustomization = _read("kustomization.yaml")
    assert "cronjob-data-inspection.yaml" in kustomization


def test_audit_log_lives_on_a_persistent_volume():
    """Plan 3.5 F4: anchoring an emptyDir log would prove nothing."""
    deployment = _read("deployment.yaml")
    assert "subPath: runs" in deployment
    assert "claimName: vibe-trading-data" in deployment

    configmap = _read("configmap.yaml")
    assert "VIBE_AUDIT_LOG" in configmap


def test_compliance_cronjob_reports_and_anchors_the_chain():
    cronjob = _read("cronjob-compliance.yaml")
    assert "kind: CronJob" in cronjob
    assert "compliance/audit_report.py" in cronjob
    assert "--anchor" in cronjob
    # broken chain / truncated tail must surface as a failed Job
    assert "backoffLimit: 0" in cronjob
    assert "restartPolicy: Never" in cronjob
    assert "claimName: vibe-trading-data" in cronjob


def test_kustomization_registers_the_compliance_cronjob():
    assert "cronjob-compliance.yaml" in _read("kustomization.yaml")


def test_secret_template_contains_no_credentials():
    secret = _read("secret.yaml")
    for key in ("RDS_API_KEY", "RDS_PROMAX_API_KEY", "TUSHARE_TOKEN", "LLM_API_KEY"):
        assert f"{key}: \"\"" in secret, f"missing empty secret field: {key}"
    assert "sk-" not in secret.lower(), "secret template must not contain a real key"


def test_deployment_exposes_probes_and_persistent_paths():
    deployment = _read("deployment.yaml")
    assert "livenessProbe:" in deployment
    assert "readinessProbe:" in deployment
    assert "path: /api/health" in deployment
    for mount in ("/app/deploy/data", "/app/deploy/runs", "/app/logs"):
        assert f"mountPath: {mount}" in deployment, f"missing mount: {mount}"


def test_service_and_storage_contract():
    service = _read("service.yaml")
    assert "kind: Service" in service
    assert "port: 8899" in service
    assert "targetPort: 8899" in service

    pvc = _read("pvc.yaml")
    assert "kind: PersistentVolumeClaim" in pvc
    assert "storage: 10Gi" in pvc
    assert "ReadWriteOnce" in pvc
