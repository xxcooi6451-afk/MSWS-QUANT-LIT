"""题材 V2 运行监控快照：最近 runs 健康度（非完整运维平台）。"""
from __future__ import annotations

from typing import Any

from quant.theme.adapters.legacy_adapter import v2_envelope
from quant.theme.runs.theme_run import ThemeRunStore


def build_monitor_snapshot(*, limit: int = 50) -> dict[str, Any]:
    rows = ThemeRunStore().list_runs(limit=limit)
    by_pipeline: dict[str, int] = {}
    by_status: dict[str, int] = {}
    warn_n = 0
    fail_n = 0
    recent = []
    for r in rows:
        man = r.get("manifest") or {}
        if not isinstance(man, dict):
            man = {}
        pipe = str(man.get("pipeline") or "unknown")
        by_pipeline[pipe] = by_pipeline.get(pipe, 0) + 1
        st = str(r.get("status") or "UNKNOWN")
        by_status[st] = by_status.get(st, 0) + 1
        q = r.get("quality") or {}
        qs = str(q.get("status") or "")
        if qs == "WARN":
            warn_n += 1
        if qs == "FAIL" or st not in ("SUCCESS", "RUNNING", ""):
            if st not in ("SUCCESS", "RUNNING"):
                fail_n += 1
        recent.append(
            {
                "run_id": r.get("run_id"),
                "asof": r.get("asof"),
                "status": st,
                "pipeline": pipe,
                "quality_status": qs or None,
                "started_at": r.get("started_at"),
                "finished_at": r.get("finished_at"),
            }
        )

    health = "OK"
    if fail_n:
        health = "DEGRADED"
    elif warn_n >= max(3, len(rows) // 3):
        health = "WARN"

    return {
        "health": health,
        "n_runs": len(rows),
        "by_pipeline": by_pipeline,
        "by_status": by_status,
        "quality_warn_n": warn_n,
        "fail_n": fail_n,
        "recent_runs": recent[:20],
        "rule_version": "theme-monitor-p3-2026.12",
    }


def monitor_envelope(*, limit: int = 50) -> dict[str, Any]:
    payload = build_monitor_snapshot(limit=limit)
    qstatus = "PASS"
    if payload["health"] == "DEGRADED":
        qstatus = "FAIL"
    elif payload["health"] == "WARN":
        qstatus = "WARN"
    return v2_envelope(
        payload,
        quality={"status": qstatus, "missing_fields": [], "stale_sources": []},
    )
