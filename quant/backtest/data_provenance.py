"""Data provenance recorded with every backtest (plan 3.5 finding F2).

Contract checks only prove a payload is *shaped* correctly; nothing proves a
number came from a trustworthy source. This module captures what the run
actually consumed — provider/source, fetch time, snapshot id, row count, date
range, symbols and a content hash — so a result can be traced back and two runs
built on different data are distinguishable.

Cross-source agreement is handled by ``deploy/daily_inspection.py`` (akshare vs
tencent, optional RDS); when it ran, pass its verdict through
``cross_checked``/``cross_check_report`` so it is recorded next to the data.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any


def bars_sha256(bars: Sequence[Mapping[str, Any]]) -> str:
    """Content hash of the exact bars a run consumed."""
    from quant.backtest.hashes import bars_sha256 as _bars_sha256

    return _bars_sha256(bars)


def cross_check_verdict(worst_status: str | None) -> bool:
    """``deploy.daily_inspection`` verdict -> "sources agree?" boolean."""
    return str(worst_status or "").strip().upper() == "OK"


def load_cross_check(report_path: str | Path) -> dict[str, Any]:
    """Read an inspection report JSON into provenance cross-check fields.

    Tolerates a missing/corrupt report (returns ``cross_checked=None``) — a
    provenance note must never break a backtest run.
    """
    path = Path(report_path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {
            "cross_checked": None,
            "cross_check_report": str(path),
            "worst_status": None,
        }
    worst = str(payload.get("worst_status") or "")
    return {
        "cross_checked": cross_check_verdict(worst),
        "cross_check_report": str(path),
        "worst_status": worst or None,
    }


def _symbols(bars: Sequence[Mapping[str, Any]]) -> list[str]:
    found = {
        str(bar.get("code") or bar.get("symbol"))
        for bar in bars
        if bar.get("code") or bar.get("symbol")
    }
    return sorted(found)


def _date_range(bars: Sequence[Mapping[str, Any]]) -> tuple[str | None, str | None]:
    dates = [str(bar["date"]) for bar in bars if bar.get("date")]
    return (dates[0], dates[-1]) if dates else (None, None)


def collect_data_provenance(
    bars: Sequence[Mapping[str, Any]] | None,
    *,
    provider: str | None = None,
    source: str | None = None,
    snapshot_id: str | None = None,
    fetched_at: str | None = None,
    dataset_sha256: str | None = None,
    cross_checked: bool | None = None,
    cross_check_report: str | None = None,
    inspection_report: str | Path | None = None,
) -> dict[str, Any]:
    """Snapshot where the run's data came from (no network access).

    ``inspection_report`` points at a ``deploy.daily_inspection`` JSON; when the
    caller has not set the cross-check fields explicitly they are filled from it,
    which closes the loop "inspection job -> run provenance -> report".
    """
    rows = list(bars or [])
    first_date, last_date = _date_range(rows)
    if inspection_report is not None:
        loaded = load_cross_check(inspection_report)
        if cross_checked is None:
            cross_checked = loaded["cross_checked"]
        if cross_check_report is None:
            cross_check_report = loaded["cross_check_report"]
    return {
        "provider": provider or source or "unknown",
        "source": source or provider or "unknown",
        "snapshot_id": snapshot_id or "UNKNOWN",
        "fetched_at": fetched_at or datetime.now().isoformat(timespec="seconds"),
        "row_count": len(rows),
        "symbols": _symbols(rows),
        "first_date": first_date,
        "last_date": last_date,
        "dataset_sha256": dataset_sha256 or (bars_sha256(rows) if rows else ""),
        "cross_checked": bool(cross_checked) if cross_checked is not None else None,
        "cross_check_report": cross_check_report,
    }


def provenance_hash(provenance: Mapping[str, Any]) -> str:
    """Stable fingerprint of a provenance snapshot."""
    canonical = json.dumps(
        dict(provenance), sort_keys=True, ensure_ascii=False, default=str
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def attach_data_provenance(
    run: Mapping[str, Any] | None,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a copy of ``run`` carrying the provenance + its hash."""
    enriched = dict(run or {})
    snapshot = dict(provenance) if isinstance(provenance, Mapping) else (
        enriched.get("data_provenance") or {}
    )
    enriched["data_provenance"] = snapshot
    enriched["data_provenance_hash"] = provenance_hash(snapshot)
    return enriched


def render_data_provenance(provenance: Mapping[str, Any]) -> list[str]:
    """Markdown section disclosing where the backtest data came from."""
    cross = provenance.get("cross_checked")
    if cross is True:
        cross_text = "已通过多源比对"
    elif cross is False:
        cross_text = "**多源比对不一致**"
    else:
        cross_text = "未做多源比对"
    dataset_sha = str(provenance.get("dataset_sha256") or "")
    lines = [
        "",
        "## 数据来源",
        "",
        "| 项目 | 值 |",
        "|---|---|",
        f"| 数据源 | {provenance.get('provider', 'unknown')} |",
        f"| 快照 | {provenance.get('snapshot_id', 'UNKNOWN')} |",
        f"| 抓取时间 | {provenance.get('fetched_at', '-')} |",
        f"| 行数 / 标的数 | {provenance.get('row_count', 0)} / "
        f"{len(provenance.get('symbols') or [])} |",
        f"| 日期范围 | {provenance.get('first_date', '-')} → "
        f"{provenance.get('last_date', '-')} |",
        f"| 数据指纹 | `{dataset_sha[:16]}{'…' if len(dataset_sha) > 16 else ''}` |",
        f"| 多源比对 | {cross_text} |",
    ]
    if provenance.get("cross_check_report"):
        lines.append(f"- 比对报告：{provenance['cross_check_report']}")
    return lines


__all__ = [
    "attach_data_provenance",
    "bars_sha256",
    "collect_data_provenance",
    "cross_check_verdict",
    "load_cross_check",
    "provenance_hash",
    "render_data_provenance",
]
