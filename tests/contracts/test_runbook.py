"""Contract: RUNBOOK must document operational procedures."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNBOOK = ROOT / "docs" / "RUNBOOK.md"
DRILL = ROOT / "scripts" / "drill.sh"


def test_runbook_exists():
    assert RUNBOOK.exists(), "docs/RUNBOOK.md is required for operations"


def test_runbook_covers_quick_start():
    text = RUNBOOK.read_text(encoding="utf-8")
    assert "docker compose up" in text
    assert "kubectl apply" in text
    assert "helm install" in text


def test_runbook_documents_rpo_rto():
    text = RUNBOOK.read_text(encoding="utf-8")
    assert "RPO" in text
    assert "RTO" in text
    assert "24 hours" in text


def test_runbook_documents_monitoring():
    text = RUNBOOK.read_text(encoding="utf-8")
    assert "Prometheus" in text
    assert "/metrics" in text
    assert "PodDown" in text


def test_runbook_documents_troubleshooting():
    text = RUNBOOK.read_text(encoding="utf-8")
    assert "Troubleshooting" in text
    assert "docker compose logs" in text
    assert "kubectl logs" in text


def test_dr_drill_script_validates_cycle():
    assert DRILL.exists(), "scripts/drill.sh is required for DR drills"
    text = DRILL.read_text(encoding="utf-8")
    assert "tar -czf" in text, "must create backup"
    assert "tar -xzf" in text, "must test restore"
    assert "file count mismatch" in text, "must verify integrity"
    assert "PASSED" in text, "must report success"
