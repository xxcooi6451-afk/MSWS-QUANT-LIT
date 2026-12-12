"""FFD 降级采集的完整性标记契约。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from home import update_sectors  # noqa: E402


def test_ffd_screen_partial_success_is_reported(monkeypatch):
    monkeypatch.setattr(update_sectors, "_ffd_screen_error", "SCREEN_HTTP(402): quota")
    status = {"errors": []}

    update_sectors._record_ffd_screen_result(
        status, [{"ts_code": "000001.SZ", "pct_chg": 1.0}]
    )

    assert status["partial"] is True
    assert status["errors"], "部分成功时也必须上报采集错误"
    assert "FFD screen 降级部分成功" in status["errors"][-1]
    assert "SCREEN_HTTP(402)" in status["errors"][-1]


def test_ffd_screen_total_failure_is_not_marked_partial(monkeypatch):
    monkeypatch.setattr(update_sectors, "_ffd_screen_error", "SCREEN_HTTP(402): quota")
    status = {"errors": []}

    update_sectors._record_ffd_screen_result(status, [])

    assert "partial" not in status
    assert "FFD screen 降级失败" in status["errors"][-1]
    assert "SCREEN_HTTP(402)" in status["errors"][-1]


def test_ffd_screen_success_has_no_error_or_partial(monkeypatch):
    monkeypatch.setattr(update_sectors, "_ffd_screen_error", None)
    status = {"errors": []}

    update_sectors._record_ffd_screen_result(status, [{"ts_code": "000001.SZ"}])

    assert "partial" not in status
    assert status["errors"] == []
