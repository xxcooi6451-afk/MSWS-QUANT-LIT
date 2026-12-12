"""Transport integrity contracts for production data paths."""

from __future__ import annotations

from pathlib import Path

import pytest

from quant.data.providers.rds import RdsProvider, default_rds_instances

ROOT = Path(__file__).resolve().parents[2]


def test_active_data_scripts_do_not_disable_tls_verification():
    for relative in ("home/update_sectors.py", "home/backfill_history.py"):
        text = (ROOT / relative).read_text(encoding="utf-8")
        assert "_create_unverified_context" not in text, relative
        assert "CERT_NONE" not in text, relative
        assert "verify=False" not in text, relative


def test_historical_data_source_urls_use_https():
    text = (ROOT / "home/backfill_history.py").read_text(encoding="utf-8")
    assert "THS_LINE = 'https://" in text
    assert "THS_LINE = 'http://" not in text


def test_rds_provider_rejects_http(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RDS_BASE_URL", raising=False)
    configs = default_rds_instances()
    assert configs["rds"]["base_url"].startswith("https://")

    with pytest.raises(ValueError, match="HTTPS"):
        RdsProvider("http://datahubco.test", "key")


def test_rds_provider_accepts_https() -> None:
    provider = RdsProvider("https://datahubco.test", "key")
    assert provider.provider_id == "rds"
