"""Round 1 threat-model documentation contract."""
from __future__ import annotations

from pathlib import Path

ROOT = Path()


def test_threat_model_document_exists():
    path = ROOT / "security" / "threat_model.md"
    assert path.exists(), "Round 1 requires a threat model document"


def test_threat_model_contains_dfd_and_trust_boundaries():
    path = ROOT / "security" / "threat_model.md"
    assert path.exists()
    text = path.read_text(encoding="utf-8")

    assert "## 数据流图" in text
    assert "```mermaid" in text
    for boundary in ("Engine", "Provider", "LLM", "Storage"):
        assert f"信任边界：{boundary}" in text

    assert "## STRIDE" in text
    for threat in ("Spoofing", "Tampering", "Repudiation", "Information disclosure",
                   "Denial of service", "Elevation of privilege"):
        assert threat in text

    for risk_id in ("SEC-M-01", "SEC-L-05", "SEC-L-06"):
        assert risk_id in text


def test_threat_model_covers_runtime_entrypoints_and_secrets():
    path = ROOT / "security" / "threat_model.md"
    assert path.exists()
    text = path.read_text(encoding="utf-8")

    assert "### 信任边界：HTTP API" in text
    assert "### 信任边界：Dashboard" in text
    for control in ("Bearer", "CSRF", "WebSocket", "_SENSITIVE_SETTINGS"):
        assert control in text
    for module in ("http_core.py", "http_get_routes.py", "http_post_routes.py"):
        assert module in text
