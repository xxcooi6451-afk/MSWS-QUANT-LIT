"""CSV snapshot provider."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..bars import validate_granularity
from .base import DataProvider, ProviderRequest, ProviderResult


def _symbol_key(value: str | None) -> str:
    """标的匹配键。

    优先用数据层的规范化（``600519`` 与 ``sh600519`` 视为同一标的）；板块代码
    （如 ``BK1229``）不在证券代码规范内，规范化会抛错，此时退化为大小写无关
    的文本比较。
    """
    text = str(value or "").strip()
    try:
        from ..contract import normalize_symbol
        return str(normalize_symbol(text)).lower()
    except Exception:
        return text.lower()


def _filter_by_symbol(bars: list[dict[str, Any]], code: str) -> list[dict[str, Any]]:
    """多标的快照按请求标的过滤；单标的快照（无 code 列）原样返回。"""
    if not bars or "code" not in bars[0]:
        return bars
    wanted = _symbol_key(code)
    return [b for b in bars if _symbol_key(b.get("code")) == wanted]


# ── CSV Provider（Snapshot）───────────────────────────────────────────────────

class CsvProvider(DataProvider):
    """CSV 快照 Provider（基于 SnapshotLoader）。

    用于离线回测，不联网。
    """

    def __init__(self, snapshot_root: str | Path | None = None,
                 min_interval_sec: float = 0.0):
        super().__init__(min_interval_sec=min_interval_sec)
        self._snapshot_root = Path(snapshot_root) if snapshot_root else None
        self._requests: list[ProviderRequest] = []
        if self._snapshot_root:
            from ..snapshot import SnapshotLoader
            self._loader = SnapshotLoader(root=self._snapshot_root)

    @property
    def provider_id(self) -> str:
        return "csv_snapshot"

    @property
    def provider_version(self) -> str:
        return "1.0.0"

    def fetch(self, code: str, start: str, end: str, *,
              period: str = "1d") -> ProviderResult:
        from ...db import now_shanghai
        from ..snapshot import SnapshotLoader

        period = validate_granularity(period)
        if self._snapshot_root:
            loader = SnapshotLoader(root=self._snapshot_root)
            # 找最新 snapshot
            snap_id = None
            for snap in loader.list_snapshots():
                snap_id = snap.snapshot_id
                # 取第一个
                break
            if snap_id:
                bars = loader.load_market_data(snap_id, granularity=period)
                # 多标的快照必须按请求标的过滤，否则所有标的的 bar 会混在
                # 一起返回（单标的快照没有 code 列，这里是空操作）。
                bars = _filter_by_symbol(bars, code)
                # 过滤日期范围
                bars = [b for b in bars if start <= b["date"] <= end]
            else:
                bars = []
        else:
            bars = []

        request_time = now_shanghai()
        response_time = now_shanghai()

        request = ProviderRequest(
            provider_id=self.provider_id,
            provider_version=self.provider_version,
            request_time=request_time,
            response_time=response_time,
            coverage=f"{code} {start}~{end}",
            source="csv_snapshot",
            records=len(bars),
        )
        self._requests.append(request)
        return ProviderResult(bars=bars, request=request)
