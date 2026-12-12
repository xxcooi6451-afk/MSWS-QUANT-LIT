"""按交易日加载/缓存题材推荐投影 + 板块天梯。

选日切换时优先读日快照，缺失则 ensure 标签后 sync。
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from quant.pool.store import PoolStore
from quant.pool.theme_lanes import (
    INTENT_FLAG,
    POOL_ROOT,
    default_state_path,
    sync_theme_lanes,
)

logger = logging.getLogger(__name__)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def day_snapshot_dir() -> Path:
    return _repo_root() / "outputs" / "theme_lanes" / "days"


def day_snapshot_path(asof: str) -> Path:
    ymd = str(asof or "").replace("-", "")[:8]
    return day_snapshot_dir() / f"{ymd}.json"


def _ymd(asof: str) -> str:
    s = str(asof or "").replace("-", "")
    if len(s) == 8:
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return str(asof)[:10]


def ensure_day_labels(asof: str) -> dict[str, Any]:
    """补齐当日个股题材标签 + 板块天梯（缺则从个股聚合）。"""
    from deploy import theme_radar as tr

    d8 = str(asof).replace("-", "")[:8]
    ymd = _ymd(asof)
    out: dict[str, Any] = {"asof": ymd, "d8": d8}

    try:
        fill = tr.ensure_ladder_theme_labels(d8, force=False)
        out["theme_fill"] = {
            "total": (fill or {}).get("ladder_rows") or (fill or {}).get("total"),
            "filled": (fill or {}).get("theme_filled") or (fill or {}).get("filled"),
            "miss_n": (fill or {}).get("miss_n"),
            "concept_built": (fill or {}).get("concept_built"),
            "message": (fill or {}).get("message"),
        }
    except Exception as exc:
        logger.exception("ensure_ladder_theme_labels %s", d8)
        out["theme_fill_error"] = str(exc)

    concepts: list[dict[str, Any]] = []
    try:
        concepts = list(tr.load_concept_ladder(d8, fallback_latest=False) or [])
        if not concepts:
            concepts = list(tr.build_concept_ladder_from_stocks(d8, write=True) or [])
    except Exception as exc:
        logger.exception("concept ladder %s", d8)
        out["concept_error"] = str(exc)
    out["concept_n"] = len(concepts)
    # 挂同日概念净流入（有则写，缺则跳过）
    fund_by: dict[str, dict] = {}
    try:
        _fd, fund_by = tr._load_concept_fund_snapshot(ymd)
        out["fund_asof"] = _fd or ymd
        out["fund_n"] = len(fund_by or {})
    except Exception as exc:
        logger.debug("concept fund snapshot %s: %s", ymd, exc)
        fund_by = {}

    slim: list[dict[str, Any]] = []
    for c in concepts[:40]:
        name = str(c.get("name") or c.get("theme") or c.get("concept") or "").strip()
        if not name:
            continue
        row = {
            "name": name,
            "height": c.get("total_height") or c.get("height") or c.get("lbts"),
            "seal": c.get("seal"),
            "count": c.get("count") or c.get("n") or c.get("zt_count") or c.get("seal"),
            "pct": c.get("pct") or c.get("pct_chg"),
            "lead": c.get("lead_stock") or c.get("lead") or "",
        }
        if fund_by:
            try:
                snap = tr._match_fund_snap(name, fund_by)
                fields = tr._extract_fund_fields(snap) if snap else {}
                if fields.get("net_inflow") is not None:
                    row["net_inflow"] = fields.get("net_inflow")
                if row.get("pct") is None and fields.get("pct") is not None:
                    row["pct"] = fields.get("pct")
                if not row.get("lead") and fields.get("lead_stock"):
                    row["lead"] = fields.get("lead_stock")
            except Exception:
                pass
        slim.append(row)
    out["concepts"] = slim
    return out


def _snapshot_from_store(store: PoolStore, asof: str, concepts: list[dict[str, Any]]) -> dict[str, Any]:
    root = store.get(POOL_ROOT) or {}
    resolved = dict(root.get("resolved") or {})
    pools: dict[str, Any] = {}
    for p in store.list_pools("theme"):
        pid = p.get("id")
        if not pid:
            continue
        pools[pid] = {
            "members": list(p.get("members") or []),
            "resolved": _slim_resolved_for_snapshot(pid, p.get("resolved")),
        }
    return {
        "version": "theme_day_v1",
        "intent_flag": INTENT_FLAG,
        "asof": _ymd(asof),
        "ts": int(time.time()),
        "root_resolved": resolved,
        "pools": pools,
        "concepts": concepts,
        "concept_n": len(concepts),
    }


def save_day_snapshot(snap: dict[str, Any]) -> Path:
    path = day_snapshot_path(str(snap.get("asof") or ""))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        # 紧凑写入：选日加载要反复 parse，indent 只会放大 2～3×
        json.dump(snap, f, ensure_ascii=False, separators=(",", ":"))
    tmp.replace(path)
    return path


def load_day_snapshot(asof: str) -> dict[str, Any] | None:
    path = day_snapshot_path(asof)
    if not path.is_file():
        return None
    try:
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        logger.exception("load day snapshot failed %s", path)
        return None


def _slim_resolved_for_snapshot(pid: str, resolved: Any) -> Any:
    """子池不重复存 stock_digest（仅根池需要给前端成员表）。"""
    if not isinstance(resolved, dict):
        return resolved
    if pid == POOL_ROOT:
        return resolved
    if "stock_digest" not in resolved:
        return resolved
    out = dict(resolved)
    out.pop("stock_digest", None)
    return out


def apply_day_snapshot(store: PoolStore, snap: dict[str, Any]) -> None:
    """把日快照写回各题材池 runtime（单次 load/save）。"""
    pools = snap.get("pools") or {}
    patches: list[dict[str, Any]] = []
    for pid, body in pools.items():
        if not isinstance(body, dict):
            continue
        patch: dict[str, Any] = {"id": pid}
        if body.get("members") is not None:
            patch["members"] = body.get("members")
        resolved = body.get("resolved")
        if resolved is not None:
            if pid == POOL_ROOT:
                resolved = dict(resolved)
                resolved["concepts"] = snap.get("concepts") or []
                resolved["concept_n"] = snap.get("concept_n") or 0
                resolved["asof"] = snap.get("asof")
            patch["resolved"] = resolved
        if len(patch) > 1:
            patches.append(patch)
    try:
        store.apply_patches(patches)
    except Exception:
        logger.exception("apply_day_snapshot batch failed; falling back per-pool")
        for patch in patches:
            pid = patch["id"]
            try:
                if "members" in patch:
                    store.update(pid, {"members": patch["members"]})
                if "resolved" in patch:
                    store.set_runtime(pid, resolved=patch["resolved"])
            except Exception:
                logger.debug("fallback patch %s failed", pid, exc_info=True)


def _attach_dynamics(store: PoolStore, *, asof: str, concepts: list[dict[str, Any]] | None) -> dict[str, Any]:
    """选日后投影回流/掉出/衰减；失败不阻断主路径。"""
    try:
        from quant.pool.theme_dynamics import project_theme_dynamics

        return project_theme_dynamics(store, asof=asof, concepts=concepts)
    except Exception as exc:
        logger.exception("project_theme_dynamics %s", asof)
        return {"ok": False, "error": str(exc), "asof": asof, "intent_flag": INTENT_FLAG}


def load_or_sync_theme_day(
    store: PoolStore,
    *,
    asof: str,
    force: bool = False,
) -> dict[str, Any]:
    """选日加载：有快照且非 force 则套用；否则补标签 + sync + 落快照。"""
    ymd = _ymd(asof)
    if not force:
        snap = load_day_snapshot(ymd)
        if snap and snap.get("asof") == ymd:
            apply_day_snapshot(store, snap)
            dyn = _attach_dynamics(store, asof=ymd, concepts=list(snap.get("concepts") or []))
            return {
                "ok": True,
                "asof": ymd,
                "source": "snapshot",
                "path": str(day_snapshot_path(ymd)),
                "counts": (snap.get("root_resolved") or {}).get("counts"),
                "concept_n": snap.get("concept_n") or 0,
                "concepts": snap.get("concepts") or [],
                "dynamics": {
                    "counts": dyn.get("counts"),
                    "prev_asof": dyn.get("prev_asof"),
                    "n_stocks": dyn.get("n_stocks"),
                },
                "intent_flag": INTENT_FLAG,
            }

    labels = ensure_day_labels(ymd)
    # 按日独立状态，避免跨日选日时把历史票滚进当日投影
    day_state = day_snapshot_dir() / f"{str(ymd).replace('-', '')[:8]}_state.json"
    state = sync_theme_lanes(store, asof=ymd, state_path=day_state)
    try:
        from quant.pool.theme_lanes import save_state

        save_state(state, default_state_path())
    except Exception:
        logger.debug("mirror default theme state failed", exc_info=True)
    concepts = labels.get("concepts") or []
    # 根池再挂板块
    try:
        root = store.get(POOL_ROOT) or {}
        resolved = dict(root.get("resolved") or {})
        resolved["concepts"] = concepts
        resolved["concept_n"] = labels.get("concept_n") or len(concepts)
        resolved["asof"] = ymd
        store.set_runtime(POOL_ROOT, resolved=resolved)
    except Exception:
        logger.debug("attach concepts to root failed", exc_info=True)

    # 先落盘当日快照，再算差分（digest 索引依赖日文件）
    snap = _snapshot_from_store(store, ymd, concepts)
    path = save_day_snapshot(snap)
    dyn = _attach_dynamics(store, asof=ymd, concepts=concepts)
    # 变化轴写回后再刷新快照，便于下次选日带上
    try:
        snap2 = _snapshot_from_store(store, ymd, concepts)
        path = save_day_snapshot(snap2)
    except Exception:
        logger.debug("resave snapshot with dynamics failed", exc_info=True)
    return {
        "ok": True,
        "asof": ymd,
        "source": "sync",
        "path": str(path),
        "counts": state.get("counts"),
        "concept_n": labels.get("concept_n") or 0,
        "concepts": concepts,
        "theme_fill": labels.get("theme_fill"),
        "n_stocks": len(state.get("stocks") or {}),
        "dynamics": {
            "counts": dyn.get("counts"),
            "prev_asof": dyn.get("prev_asof"),
            "n_stocks": dyn.get("n_stocks"),
        },
        "intent_flag": INTENT_FLAG,
        "disclaimer": state.get("disclaimer"),
    }


def backfill_theme_days(
    store: PoolStore,
    *,
    days: int = 14,
    force: bool = False,
) -> dict[str, Any]:
    """补齐近 N 日题材/板块快照。"""
    from deploy.theme_radar import list_ladder_dates, _ymd as tr_ymd

    dated = [tr_ymd(d) for d in list_ladder_dates(limit=max(days * 2, 20))]
    # 取末尾 window
    pick = dated[-max(1, days) :] if dated else []
    results = []
    for ymd in pick:
        try:
            r = load_or_sync_theme_day(store, asof=ymd, force=force)
            results.append({
                "asof": ymd,
                "ok": True,
                "source": r.get("source"),
                "concept_n": r.get("concept_n"),
                "n_stocks": r.get("n_stocks") or (r.get("counts") or {}).get("stocks"),
            })
        except Exception as exc:
            logger.exception("backfill theme day %s", ymd)
            results.append({"asof": ymd, "ok": False, "error": str(exc)})
    return {
        "ok": True,
        "n": len(results),
        "days": results,
        "intent_flag": INTENT_FLAG,
    }


__all__ = [
    "apply_day_snapshot",
    "backfill_theme_days",
    "day_snapshot_path",
    "ensure_day_labels",
    "load_day_snapshot",
    "load_or_sync_theme_day",
    "save_day_snapshot",
]
