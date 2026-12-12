"""Factor Library Adapter.

Bridges the mined-factor library into the factor catalog service surface,
so factors produced by the GP v2.0 auto-mining pipeline show up alongside
builtin and stored factors.

The adapter is read-only and defensive: if the library database does not
exist or cannot be opened it returns empty results instead of raising, so
the catalog remains usable.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, cast

DEFAULT_DB_PATH = os.environ.get(
    "VIBE_FACTOR_LIBRARY_DB", "./data/factor_library.db")

MINED_CATEGORY = "mined"
MINED_ZOO = "gp_v2"

# Dual-write switch: when enabled, the legacy mining path also mirrors its
# factors into the new factor library so they show up under `mined`.
DUAL_WRITE_ENABLED = os.environ.get(
    "VIBE_FACTOR_LIBRARY_DUAL_WRITE", "1").lower() not in ("0", "false", "no")


def resolve_db_path(db_path: str | None = None) -> str:
    """Return the factor library database path (env-overridable)."""
    return db_path or DEFAULT_DB_PATH


def _open_storage(db_path: str | None = None) -> Any:
    """Open a FactorStorage, returning None when unavailable."""
    path = resolve_db_path(db_path)
    if not Path(path).exists():
        return None
    try:
        from quant.factors.mining.factor_library import FactorStorage
        return FactorStorage(path)
    except Exception:
        return None


def _record_to_summary(rec: Any) -> dict[str, Any]:
    """Convert a FactorRecord into a catalog listing entry."""
    m = rec.metrics
    return {
        "id": MINED_ZOO + "/" + rec.factor_id,
        "factor_id": rec.factor_id,
        "name": rec.name or rec.factor_id,
        "category": MINED_CATEGORY,
        "zoo": MINED_ZOO,
        "status": rec.status.value,
        "grade": m.grade,
        "formula": rec.formula.expression,
        "formula_latex": rec.formula.latex,
        "code": rec.formula.code,
        "description": rec.notes or "",
        "params": rec.params.template_params,
        "metrics": {
            "ic_mean": m.ic_mean,
            "ic_std": m.ic_std,
            "icir": m.icir,
            "t_stat": m.t_stat,
            "p_value": m.p_value,
            "turnover": m.turnover,
            "composite_score": m.composite_score,
            "stability_score": m.stability,
            "max_drawdown": m.max_drawdown,
        },
        "generated": True,
        "builtin": False,
        "source": rec.lineage.source,
        "effectiveness": rec.status.value,
        "summary": "",
        "score": m.composite_score,
        "created_at": rec.created_at.isoformat(),
        "validation_count": rec.validation_count,
        "tags": list(rec.tags),
    }


def list_mined_factors(
    status: str | None = None,
    category: str | None = None,
    limit: int = 500,
    order_by: str = "composite_score",
    db_path: str | None = None,
) -> list[dict[str, Any]]:
    """List mined factors in catalog format."""
    storage = _open_storage(db_path)
    if storage is None:
        return []
    try:
        status_enum = None
        if status:
            from quant.factors.mining.factor_library import FactorStatus
            try:
                status_enum = FactorStatus(status)
            except ValueError:
                status_enum = None
        category_enum = None
        if category:
            from quant.factors.mining.factor_library import FactorCategory
            try:
                category_enum = FactorCategory(category)
            except ValueError:
                category_enum = None
        records = storage.list_factors(
            status=status_enum, category=category_enum,
            limit=limit, order_by=order_by)
        return [_record_to_summary(r) for r in records]
    finally:
        storage.close()


def get_mined_factor(factor_id: str,
                     db_path: str | None = None) -> dict[str, Any] | None:
    """Return a mined factor's detail payload, or None when not found."""
    storage = _open_storage(db_path)
    if storage is None:
        return None
    try:
        fid = factor_id
        if "/" in fid:
            fid = fid.split("/", 1)[1]
        rec = storage.get(fid)
        if rec is None:
            return None
        payload = _record_to_summary(rec)
        payload["validation_history"] = rec.validation_history[-10:]
        payload["metrics_detail"] = rec.metrics.to_dict()
        payload["lineage"] = rec.lineage.to_dict()
        return payload
    finally:
        storage.close()


def mined_leaderboard(
    sort_by: str = "composite_score",
    limit: int = 50,
    status: str | None = None,
    db_path: str | None = None,
) -> dict[str, Any]:
    """Ranked mined factors for the catalog leaderboard view."""
    factors = list_mined_factors(status=status, limit=limit,
                                 order_by=sort_by, db_path=db_path)
    return {
        "factors": factors,
        "count": len(factors),
        "sort_by": sort_by,
    }


def library_stats(db_path: str | None = None) -> dict[str, Any]:
    """High-level statistics about the mined-factor library."""
    storage = _open_storage(db_path)
    if storage is None:
        return {"total": 0, "by_status": {}, "by_category": {},
                "by_source": {}, "avg_metrics": {}, "available": False}
    try:
        stats = storage.get_statistics()
        stats["available"] = True
        return dict(stats)
    finally:
        storage.close()


def available(db_path: str | None = None) -> bool:
    """Whether the mined-factor library database is present and readable."""
    storage = _open_storage(db_path)
    if storage is None:
        return False
    storage.close()
    return True


# ---------------------------------------------------------------- dual write

_EFFECTIVENESS_TO_STATUS = {
    "strong": "strong",
    "watch": "weak",
    "invalid": "failed",
    "decayed": "decayed",
    "valid": "valid",
}


def _open_storage_rw(db_path: str | None = None) -> Any:
    """Open (creating if needed) a FactorStorage for writing."""
    path = resolve_db_path(db_path)
    try:
        from quant.factors.mining.factor_library import FactorStorage
        return FactorStorage(path)
    except Exception:
        return None


def mirror_factor(
    name: str,
    formula: str,
    metrics: dict[str, Any] | None = None,
    code: str = "",
    latex: str = "",
    effectiveness: str = "unrated",
    source: str = "generated",
    db_path: str | None = None,
) -> str | None:
    """Mirror a factor produced by the legacy mining path into the library.

    Returns the new ``factor_id`` on success, or ``None`` when the switch is
    off or the library is unavailable. Never raises.

    Note: ``formula`` here is the legacy DSL expression, not a GP v2.0 Lisp
    expression. It is stored as-is for display; the maintenance scheduler will
    simply skip it if it cannot be evaluated.
    """
    if not DUAL_WRITE_ENABLED:
        return None
    if not formula:
        return None
    storage = _open_storage_rw(db_path)
    if storage is None:
        return None
    try:
        from quant.factors.mining.factor_library import (
            FactorCategory,
            FactorFormula,
            FactorLineage,
            FactorMetrics,
            FactorParams,
            FactorRecord,
            FactorStatus,
        )
        m = metrics or {}
        status = _EFFECTIVENESS_TO_STATUS.get(
            str(effectiveness).lower(), "pending")
        rec = FactorRecord(
            name=name,
            formula=FactorFormula(
                expression=formula, code=code or "", latex=latex or ""),
            params=FactorParams(template_name=source),
            lineage=FactorLineage(source=source),
            category=FactorCategory.OTHER,
            metrics=FactorMetrics(
                ic_mean=float(m.get("ic_mean") or 0.0),
                ic_std=float(m.get("ic_std") or 0.0),
                icir=float(m.get("icir") or 0.0),
                t_stat=float(m.get("t_stat") or 0.0),
                p_value=float(m.get("p_value") or 1.0),
                turnover=float(m.get("turnover") or 1.0),
                composite_score=float(m.get("composite_score") or 0.0),
            ),
            validation_count=1,
        )
        # Preserve the legacy effectiveness label when it maps to a status
        if status in FactorStatus._value2member_map_:
            rec.status = FactorStatus(status)
        else:
            rec.update_status()
        storage.save(rec)
    except Exception:
        return None
    else:
        return cast("str", rec.factor_id)
    finally:
        storage.close()


__all__ = [
    "DEFAULT_DB_PATH",
    "MINED_CATEGORY",
    "MINED_ZOO",
    "resolve_db_path",
    "list_mined_factors",
    "get_mined_factor",
    "mined_leaderboard",
    "library_stats",
    "available",
    "DUAL_WRITE_ENABLED",
    "mirror_factor",
]
