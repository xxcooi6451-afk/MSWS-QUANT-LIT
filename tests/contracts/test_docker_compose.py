"""Contract: docker-compose.yml must define a valid single-service stack."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COMPOSE = ROOT / "docker-compose.yml"


def test_compose_file_exists():
    assert COMPOSE.exists(), "docker-compose.yml is required for one-command startup"


def _compose_text() -> str:
    return COMPOSE.read_text(encoding="utf-8")


def test_compose_defines_main_service():
    text = _compose_text()
    assert "vibe-trading:" in text, "main service must be named vibe-trading"
    assert "build:" in text, "must build from local Dockerfile"
    assert "8899:8899" in text, "must expose port 8899"


def test_compose_service_configuration():
    text = _compose_text()
    assert "healthcheck:" in text, "must define healthcheck"
    assert "curl" in text, "must use curl for health check"
    assert "restart: unless-stopped" in text, "must auto-restart on failure"
    assert "volumes:" in text, "must persist data via volumes"


def test_compose_defines_persistent_volumes():
    text = _compose_text()
    for vol in ("vibe-data", "vibe-runs", "vibe-logs"):
        assert vol in text, f"missing persistent volume: {vol}"
