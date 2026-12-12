"""Snapshot 健康检查（供前端 /api/snapshot/health 使用）。"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .calendar import is_trading_day, next_trading_day
from .config import ROOT


def health_status() -> dict:
    """返回 Snapshot 系统的健康状态。

    Returns:
        {
          "status": "ok" | "stale" | "missing" | "non_trading_day",
          "latest_snapshot": str | None,
          "latest_age_days": int,
          "next_run": str,         # ISO 格式
          "snapshot_count": int,
          "snapshots": list[str],  # 所有快照 ID 列表
        }
    """
    snap_root = ROOT / "data" / "snapshots"

    # ── 1. 收集所有快照 ───────────────────────────────────────────────
    snapshots: list[Path] = []
    if snap_root.exists():
        snapshots = sorted(
            [d for d in snap_root.iterdir()
             if d.is_dir() and d.name.startswith("SNAP-")],
            key=lambda d: d.name,
            reverse=True,
        )

    # ── 2. 计算最新快照年龄 ──────────────────────────────────────────
    if not snapshots:
        return {
            "status": "missing",
            "latest_snapshot": None,
            "latest_age_days": -1,
            "next_run": _next_run_iso(),
            "snapshot_count": 0,
            "snapshots": [],
        }

    latest = snapshots[0]
    # SNAP-YYYYMMDD-001 → "YYYYMMDD"
    date_str = latest.name[5:13]
    try:
        latest_date = datetime.strptime(date_str, "%Y%m%d").date()
        age_days = (datetime.now().date() - latest_date).days
    except ValueError:
        age_days = -1

    # ── 3. 判断健康状态 ──────────────────────────────────────────────
    today = datetime.now().date()
    if not is_trading_day(datetime.combine(today, datetime.min.time())):
        status = "non_trading_day"
    elif age_days == 0:
        status = "ok"
    elif age_days <= 3:
        status = "stale"      # 1~3 天前的快照，警告但不阻塞
    else:
        status = "missing"    # 超过 3 天视为缺失

    return {
        "status": status,
        "latest_snapshot": latest.name,
        "latest_age_days": age_days,
        "next_run": _next_run_iso(),
        "snapshot_count": len(snapshots),
        "snapshots": [d.name for d in snapshots],
    }


def _next_run_iso() -> str:
    """返回下次执行时间的 ISO 字符串。"""
    now = datetime.now()
    today_18 = now.replace(hour=18, minute=0, second=0, microsecond=0)

    if now < today_18 and is_trading_day(now):
        return today_18.isoformat()

    # 下一个交易日 18:00
    next_d = next_trading_day(now)
    next_18 = next_d.replace(hour=18, minute=0, second=0, microsecond=0)
    return next_18.isoformat()


if __name__ == "__main__":
    import sys
    status = health_status()
    print(json.dumps(status, ensure_ascii=False, indent=2))
    sys.exit(0 if status["status"] in ("ok", "non_trading_day", "stale") else 1)
