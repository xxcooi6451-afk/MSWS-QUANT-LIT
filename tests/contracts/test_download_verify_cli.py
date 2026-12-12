"""Offline CLI contracts for scripts/download_verify.py."""
from __future__ import annotations

import json
from typing import Any

from scripts.download_verify import main


def _report(
    *, completeness_ok: bool = True,
    crosscheck_enabled: bool = False,
    crosscheck_ok: bool = True,
) -> dict[str, Any]:
    return {
        "snapshot_id": "snap-test",
        "path": "data/snapshots/snap-test",
        "request": {"period": "1d"},
        "delivered": {
            "provider": "rds",
            "records": 3,
            "first_date": "2026-01-02",
            "last_date": "2026-01-06",
        },
        "checksum_verified": True,
        "completeness": {
            "ok": completeness_ok,
            "expected_trading_days": 3,
            "missing": [] if completeness_ok else ["2026-01-06"],
            "extra": [],
        },
        "crosscheck": {
            "enabled": crosscheck_enabled,
            "ok": crosscheck_ok,
            "independent": False,
            "checked_bars": 2,
            "mismatch_count": 0 if crosscheck_ok else 1,
            "missing_days": 0,
            "max_missing_days": 1,
            "crosscheck_provider": "akshare",
            "mismatches": [] if crosscheck_ok else [
                {
                    "reason": "mismatch",
                    "key": "2026-01-02",
                    "field": "close",
                    "primary": 10.0,
                    "alt": 11.0,
                    "rel_diff": 0.1,
                }
            ],
        },
    }


def test_download_verify_rejects_invalid_options(capsys):
    code = main(
        ["sh600519", "20260101", "20260110", "--crosscheck-size", "-1"]
    )

    assert code == 2
    assert "不能为负" in capsys.readouterr().err


def test_download_verify_success_outputs_json_and_returns_zero(
    monkeypatch, capsys
):
    report = _report()
    monkeypatch.setattr(
        "scripts.download_verify.download_and_verify", lambda *args, **kwargs: report
    )

    code = main(["sh600519", "20260101", "20260110", "--json"])

    captured = capsys.readouterr()
    parsed, _ = json.JSONDecoder().raw_decode(captured.out)
    assert code == 0
    assert parsed == report
    assert "交易日完整性：无偏差" in captured.out


def test_download_verify_incomplete_returns_one(monkeypatch, capsys):
    report = _report(completeness_ok=False)
    monkeypatch.setattr(
        "scripts.download_verify.download_and_verify", lambda *args, **kwargs: report
    )

    code = main(["sh600519", "20260101", "20260110"])

    captured = capsys.readouterr()
    assert code == 1
    assert "缺失 1 天" in captured.out
    assert "缺失交易日：2026-01-06" in captured.err


def test_download_verify_crosscheck_failure_returns_one(monkeypatch, capsys):
    report = _report(
        crosscheck_enabled=True,
        crosscheck_ok=False,
    )
    monkeypatch.setattr(
        "scripts.download_verify.download_and_verify", lambda *args, **kwargs: report
    )

    code = main(["sh600519", "20260101", "20260110"])

    captured = capsys.readouterr()
    assert code == 1
    assert "偏差 1" in captured.out
    assert "抽查偏差：2026-01-02 close" in captured.err
