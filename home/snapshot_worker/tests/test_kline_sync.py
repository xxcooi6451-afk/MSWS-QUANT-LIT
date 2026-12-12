"""个股日K快照同步（kline_sync）单元测试。

全程使用 stub feed（不访问网络）+ tmp_path 快照根目录（不触碰真实 deploy/data）。
"""
from __future__ import annotations

import json

import pytest

from home.snapshot_worker.kline_sync import sync_daily_klines
from quant.data.provider import FetchResult
from quant.data.snapshot import SnapshotManager

BAR = {"date": "2026-09-15", "open": 10.0, "close": 10.5,
       "high": 11.0, "low": 9.9, "volume": 123456.0}


class StubFeed:
    """离线 stub：行为与 DataFeed.get_klines 一致，返回 FetchResult。"""

    provider_id = "stub"

    def __init__(self, behavior: dict[str, object]):
        # code -> ("ok", [bars]) / ("empty", None) / ("raise", Exception)
        self._behavior = behavior

    def get_klines(self, code: str, start: str, end: str) -> FetchResult:
        action, payload = self._behavior.get(code, ("empty", None))
        if action == "raise":
            raise payload
        if action == "ok":
            return FetchResult(bars=list(payload), provider=self.provider_id)
        return FetchResult(bars=[], provider=self.provider_id,
                           error="no data")


@pytest.fixture()
def mgr(tmp_path):
    return SnapshotManager(root=tmp_path)


def test_sync_ok_writes_snapshot_with_checksum(mgr):
    feed = StubFeed({"sh600519": ("ok", [BAR])})
    result = sync_daily_klines(["sh600519"], "2026-09-15", mgr,
                               feed=feed)

    assert result == {"ok": ["sh600519"], "skip": [], "fail": []}

    snap_id = "KL-sh600519-20260915"
    manifest = json.loads(
        (mgr.path(snap_id) / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source"] == "stub"
    assert manifest["record_count"] == 1
    # checksum 校验必须通过
    assert mgr.verify(snap_id) is True


def test_empty_skip_exception_fail_and_continue(mgr):
    feed = StubFeed({
        "sh600519": ("ok", [BAR]),
        "sz000001": ("empty", None),
        "sh600000": ("raise", RuntimeError("网络超时")),
    })
    result = sync_daily_klines(["sh600519", "sz000001", "sh600000"],
                               "2026-09-15", mgr, feed=feed)

    assert result["ok"] == ["sh600519"]
    assert result["skip"] == ["sz000001"]
    assert result["fail"] == ["sh600000"]
    # 异常标的未创建快照，其余标的正常
    assert not (mgr.path("KL-sh600000-20260915")).exists()
    assert mgr.verify("KL-sh600519-20260915") is True


def test_idempotent_second_run_goes_to_skip(mgr):
    feed = StubFeed({"sh600519": ("ok", [BAR])})

    first = sync_daily_klines(["sh600519"], "2026-09-15", mgr, feed=feed)
    second = sync_daily_klines(["sh600519"], "2026-09-15", mgr, feed=feed)

    assert first["ok"] == ["sh600519"]
    # 第二次不抛错，记入 skip
    assert second == {"ok": [], "skip": ["sh600519"], "fail": []}
    assert mgr.verify("KL-sh600519-20260915") is True


def test_non_exists_snapshot_error_goes_to_fail(mgr, monkeypatch):
    """非"已存在"类 SnapshotError（如校验失败）→ fail，不误记 skip。"""
    from quant.data.snapshot import SnapshotError
    feed = StubFeed({"sh600519": ("ok", [BAR])})

    def _boom(*args, **kwargs):
        raise SnapshotError("checksum 校验失败")

    monkeypatch.setattr(mgr, "create", _boom)
    result = sync_daily_klines(["sh600519"], "2026-09-15", mgr, feed=feed)
    assert result["fail"] == ["sh600519"]
    assert result["skip"] == []
