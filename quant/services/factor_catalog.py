
"""Factor Catalog Service.

Provides factor listing, detail, and leaderboard functionality.
Supports multi-dimensional sorting and extended metrics from M4 phase.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, cast

from quant.data.factor_store import _resolve_root, list_factors, load_factor
from quant.services.factor_ranking import (
    RankingCriteria,
    RankingDimension,
    evaluate_factor_batch,
    evaluate_factor_batch_extended,
    rank_factors,
)

# ─── Catalog Listing ───────────────────────────────────────────────────────────

_FLAT_METRIC_KEYS = (
    "factor_name", "ic_mean", "ic_std", "icir", "ic_positive_ratio",
    "t_stat", "p_value", "turnover", "composite_score", "stability_score",
    "quantile_spread", "crowding_score", "quality", "max_drawdown",
    "capacity", "score",
)


def _flat_metrics(meta: dict[str, Any]) -> dict[str, Any]:
    """把落盘元数据里的指标摊平为顶层可读结构。

    挖掘流水线把指标写在 ``meta["metrics"]`` 下，而部分历史/内置记录写在同一
    层级。这里两种形态都兼容，避免详情/排行读到 None。
    """
    nested = meta.get("metrics")
    merged: dict[str, Any] = dict(nested) if isinstance(nested, dict) else {}
    for key in _FLAT_METRIC_KEYS:
        if meta.get(key) is not None:
            merged[key] = meta[key]
    if merged.get("composite_score") is None and meta.get("score") is not None:
        merged["composite_score"] = meta["score"]
    return merged


def _builtin_zoo_names() -> tuple[str, ...]:
    """vendored 内置因子库（quant.factors_zoo）的 zoo 名称。"""
    try:
        from quant.factors_zoo import _ZOOS

        return tuple(_ZOOS)
    except Exception:
        return ("academic", "alpha101", "gtja191", "qlib158")


def _builtin_factor_summaries(zoo: str) -> list[dict[str, Any]]:
    """列出某个内置 zoo 的因子摘要（不加载 compute）。"""
    from quant.factors_zoo import iter_alphas

    summaries: list[dict[str, Any]] = []
    for entry in iter_alphas():
        if entry["zoo"] != zoo:
            continue
        meta = entry["meta"] or {}
        summaries.append({
            "id": f"{zoo}/{entry['file']}",
            "name": entry["file"],
            "category": zoo,
            "family": zoo,
            "zoo": zoo,
            "formula": meta.get("formula_latex") or meta.get("formula", ""),
            "description": meta.get("description", ""),
            "params": meta.get("params", {}),
            "metrics": {},
            "generated": False,
            "builtin": True,
            "effectiveness": "unrated",
            "summary": "",
        })
    return summaries


def list_factor_catalog(category: str = "all", root: Any = None) -> dict[str, Any]:
    """列出因子目录，含 vendored 内置因子库与已挖掘因子。root 缺省回退默认目录。"""
    if not isinstance(category, str) or "/" in category or "\\" in category or ".." in category:
        raise ValueError(f"非法的因子分类: {category!r}")

    records = list_factors(root=root)
    builtin_zoos = _builtin_zoo_names()
    manifest_categories = {rec.class_ or rec.zoo for rec in records}
    valid_categories = set(builtin_zoos) | manifest_categories | {"all", "generated"}
    valid_categories = valid_categories | {"mined"}
    if category not in valid_categories:
        raise ValueError(f"未知的因子分类: {category!r}")

    def _matches(name: str) -> bool:
        return category == "all" or name == category

    factors: list[dict[str, Any]] = []
    categories_set: set[str] = set()
    families_set: set[str] = set()
    for rec in records:
        rec_category = rec.class_ or rec.zoo
        if not (_matches(rec.zoo) or _matches(rec_category)):
            continue
        meta = rec.meta or {}
        flat = _flat_metrics(meta)
        factors.append({
            "id": f"{rec.zoo}/{rec.id}",
            "name": rec.id,
            "category": rec.zoo,
            "family": rec_category,
            "zoo": rec.zoo,
            "formula": meta.get("formula", ""),
            "description": meta.get("description", ""),
            "params": meta.get("params", {}),
            "created_at": rec.created_at,
            "rows": rec.rows,
            "cols": rec.cols,
            "metrics": {
                "factor_name": flat.get("factor_name") or rec.id,
                "ic_mean": flat.get("ic_mean"),
                "ic_std": flat.get("ic_std"),
                "icir": flat.get("icir"),
                "turnover": flat.get("turnover"),
                "composite_score": flat.get("composite_score"),
                "stability_score": flat.get("stability_score"),
                "quantile_spread": flat.get("quantile_spread"),
                "crowding_score": flat.get("crowding_score"),
                "quality": flat.get("quality"),
            },
            "decay": meta.get("decay"),
            "score": flat.get("composite_score"),
            "generated": rec.zoo == "generated",
            "builtin": False,
            "effectiveness": meta.get("effectiveness", "unrated"),
            "summary": meta.get("summary", ""),
        })
        categories_set.add(rec.zoo)
        families_set.add(rec_category)

    for zoo in builtin_zoos:
        if not _matches(zoo):
            continue
        summaries = _builtin_factor_summaries(zoo)
        if summaries:
            factors.extend(summaries)
            categories_set.add(zoo)
            families_set.add(zoo)

    # Mined factors from the GP v2.0 factor library (best-effort).
    # Only merged for explicit `mined` / `all` so the legacy `generated`
    # leaderboard contract stays intact.
    if category in ("all", "mined"):
        try:
            from quant.services.factor_library_adapter import (
                list_mined_factors,
            )
            mined = list_mined_factors()
            if mined:
                factors.extend(mined)
                categories_set.add("mined")
                families_set.add("mined")
        except Exception:
            pass

    return {
        "factors": factors,
        "categories": sorted(categories_set),
        "families": sorted(families_set),
        "count": len(factors),
    }


def _builtin_factor(zoo: str, fid: str) -> dict[str, Any] | None:
    """从 vendored 因子库（quant.factors_zoo）解析内置因子详情。"""

    from quant.factors_zoo import iter_alphas

    for entry in iter_alphas():
        if entry["zoo"] != zoo or entry["file"] != fid:
            continue
        meta = entry["meta"] or {}
        source = Path(entry["module"].__file__).read_text(encoding="utf-8")
        return {
            "id": f"{zoo}/{fid}",
            "name": fid,
            "category": zoo,
            "generated": False,
            "formula": meta.get("formula_latex") or meta.get("formula", ""),
            "code": source,
            "description": meta.get("description", ""),
            "params": meta.get("params", {}),
            "metrics": {},
            "effectiveness": "unrated",
            "summary": "",
        }
    return None


def factor_detail(factor_id: str, *, root: Any = None) -> dict[str, Any]:
    """获取单个因子详情。root 缺省回退默认因子目录。"""
    if "/" not in factor_id and "." not in factor_id:
        records = list_factors(root=root)
        for rec in records:
            if rec.id == factor_id:
                factor_id = f"{rec.zoo}/{rec.id}"
                break
        else:
            # Try the mined-factor library before giving up
            mined = get_mined_factor_safe(factor_id)
            if mined is not None:
                return mined
            raise KeyError(f"Factor not found: {factor_id}")
    if "/" in factor_id:
        zoo, fid = factor_id.split("/", 1)
    else:
        zoo, fid = factor_id.split(".", 1)
    rec = next((r for r in list_factors(root=root) if r.zoo == zoo and r.id == fid), None)
    if not rec:
        builtin = _builtin_factor(zoo, fid)
        if builtin is not None:
            return builtin
        # Fall back to the mined-factor library
        mined = get_mined_factor_safe(factor_id)
        if mined is not None:
            return mined
        raise KeyError(f"Factor not found: {factor_id}")
    meta = rec.meta or {}
    frame = load_factor(zoo, fid, root=root)
    data_stats = {
        "rows": int(frame.shape[0]),
        "cols": int(frame.shape[1]),
        "date_range": [str(frame.index[0]), str(frame.index[-1])] if len(frame) > 0 else [],
        "mean": float(frame.values.mean()) if frame.size > 0 else 0,
        "std": float(frame.values.std()) if frame.size > 0 else 0,
        "min": float(frame.values.min()) if frame.size > 0 else 0,
        "max": float(frame.values.max()) if frame.size > 0 else 0,
        "null_pct": float(frame.isnull().mean().mean()) if frame.size > 0 else 0,
    }
    preview = frame.tail(5).to_dict(orient="index")
    preview = {str(k): v for k, v in preview.items()}
    flat = _flat_metrics(meta)
    return {
        "id": f"{zoo}/{fid}",
        "name": fid,
        "category": zoo,
        "family": rec.class_ or zoo,
        "zoo": zoo,
        "formula": meta.get("formula", ""),
        "code": meta.get("code", ""),
        "description": meta.get("description", ""),
        "params": meta.get("params", {}),
        "created_at": rec.created_at,
        "checksum": rec.checksum,
        "effectiveness": meta.get("effectiveness", "unrated"),
        "decay": meta.get("decay"),
        "metrics": {
            "factor_name": flat.get("factor_name") or fid,
            "ic_mean": flat.get("ic_mean"),
            "ic_std": flat.get("ic_std"),
            "icir": flat.get("icir"),
            "ic_positive_ratio": flat.get("ic_positive_ratio"),
            "t_stat": flat.get("t_stat"),
            "p_value": flat.get("p_value"),
            "turnover": flat.get("turnover"),
            "composite_score": flat.get("composite_score"),
            "stability_score": flat.get("stability_score"),
            "quantile_spread": flat.get("quantile_spread"),
            "crowding_score": flat.get("crowding_score"),
            "quality": flat.get("quality"),
            "max_drawdown": flat.get("max_drawdown"),
            "capacity": flat.get("capacity"),
        },
        "extended_metrics": {
            "quantile": meta.get("quantile"),
            "turnover": meta.get("turnover_metrics"),
            "crowding": meta.get("crowding"),
            "stability": meta.get("stability"),
            "scorecard": meta.get("scorecard"),
            "decay": meta.get("decay"),
        },
        "data_stats": data_stats,
        "preview": preview,
    }


def get_mined_factor_safe(factor_id: str) -> dict[str, Any] | None:
    """Safe wrapper for get_mined_factor that handles exceptions."""
    try:
        from quant.services.factor_library_adapter import get_mined_factor
        mined: dict[str, Any] | None = get_mined_factor(factor_id)
    except Exception:
        return None
    else:
        return mined


# ─── Leaderboard with Multi-field Sorting ──────────────────────────────────────

VALID_SORT_FIELDS = {
    "icir": "icir", "ic_mean": "ic_mean", "ic_std": "ic_std",
    "turnover": "turnover", "name": "name", "score": "score",
    "stability": "stability_score", "stability_score": "stability_score",
    "quantile_spread": "quantile_spread", "crowding": "crowding_score",
    "crowding_score": "crowding_score", "composite": "composite_score",
    "composite_score": "composite_score", "quality": "quality",
    "capacity": "capacity", "max_drawdown": "max_drawdown",
    "half_life": "half_life", "decay_half_life": "half_life",
}

def _parse_sort_spec(sort_by: str) -> list[tuple[str, bool]]:
    fields: list[tuple[str, bool]] = []
    for part in sort_by.split(","):
        part = part.strip()
        if not part:
            continue
        descending = True
        if part.startswith("-"):
            descending = False
            part = part[1:]
        elif part.startswith("+"):
            descending = True
            part = part[1:]
        if part not in VALID_SORT_FIELDS:
            raise ValueError("不支持的排序字段: " + part + ". 可用字段: " + ", ".join(sorted(VALID_SORT_FIELDS.keys())))
        field_key = VALID_SORT_FIELDS[part]
        fields.append((field_key, descending))
    if not fields:
        fields = [("composite_score", True)]
    return fields

def _get_sort_value(factor: dict[str, Any], field: str) -> Any:
    metrics = factor.get("metrics") or {}
    ext_metrics = factor.get("extended_metrics") or {}
    if field in metrics and metrics[field] is not None:
        return metrics[field]
    if field == "half_life":
        decay = ext_metrics.get("decay") or {}
        if not isinstance(decay, dict):
            return None
        return decay.get("half_life_days")
    if field == "stability_score" and ext_metrics.get("stability"):
        return ext_metrics["stability"].get("ic_stability")
    if field == "quantile_spread" and ext_metrics.get("quantile"):
        return ext_metrics["quantile"].get("quantile_spread")
    if field == "crowding_score" and ext_metrics.get("crowding"):
        return ext_metrics["crowding"].get("crowding_score")
    if field == "composite_score" and ext_metrics.get("scorecard"):
        return ext_metrics["scorecard"].get("total_score")
    if field == "capacity" and ext_metrics.get("turnover"):
        return ext_metrics["turnover"].get("capacity_estimate")
    if field == "turnover" and metrics.get("turnover") is not None:
        return metrics["turnover"]
    if field == "score" and metrics.get("composite_score") is not None:
        return metrics["composite_score"]
    if field == "quality":
        quality_map = {"excellent": 5, "good": 4, "average": 3, "poor": 2, "reject": 1, "unrated": 0}
        q = metrics.get("quality") or "unrated"
        return quality_map.get(str(q).lower(), 0)
    return None

def _parse_leaderboard_options(limit: int | str, offset: int | str, sort_by: str) -> tuple[int, int, list[tuple[str, bool]]]:
    try:
        limit = max(1, min(100, int(limit)))
    except Exception as exc:
        raise ValueError("limit 参数非法，应为 1-100 的整数") from exc
    try:
        offset = max(0, int(offset))
    except Exception as exc:
        raise ValueError("offset 参数非法，应为非负整数") from exc
    try:
        sort_specs = _parse_sort_spec(sort_by)
    except ValueError as exc:
        raise ValueError(str(exc)) from exc
    return limit, offset, sort_specs


def _searchable_text(identifier: str, meta: dict[str, Any]) -> str:
    return " ".join([
        identifier,
        str(meta.get("formula", "")),
        str(meta.get("description", "")),
        str(meta.get("params", {})),
    ]).lower()


def _leaderboard_factor_dict(rec: Any) -> dict[str, Any]:
    meta = rec.meta or {}
    flat = _flat_metrics(meta)
    return {
        "id": f"{rec.zoo}/{rec.id}", "name": rec.id,
        "category": rec.zoo, "family": rec.class_ or rec.zoo, "zoo": rec.zoo,
        "formula": meta.get("formula", ""), "description": meta.get("description", ""),
        "params": meta.get("params", {}), "created_at": rec.created_at,
        "metrics": {
            "factor_name": flat.get("factor_name") or rec.id,
            "ic_mean": flat.get("ic_mean"), "ic_std": flat.get("ic_std"),
            "icir": flat.get("icir"), "ic_positive_ratio": flat.get("ic_positive_ratio"),
            "t_stat": flat.get("t_stat"), "p_value": flat.get("p_value"),
            "turnover": flat.get("turnover"), "composite_score": flat.get("composite_score"),
            "stability_score": flat.get("stability_score"), "quantile_spread": flat.get("quantile_spread"),
            "crowding_score": flat.get("crowding_score"), "quality": flat.get("quality"),
            "max_drawdown": flat.get("max_drawdown"), "capacity": flat.get("capacity"),
        },
        "extended_metrics": {
            "quantile": meta.get("quantile"), "turnover": meta.get("turnover_metrics"),
            "crowding": meta.get("crowding"), "stability": meta.get("stability"),
            "scorecard": meta.get("scorecard"), "decay": meta.get("decay"),
        },
        "score": flat.get("composite_score"),
        "effectiveness": meta.get("effectiveness", "unrated"),
        "summary": meta.get("summary", ""),
    }


def _append_mined_factors(factors: list[dict[str, Any]], category: str, query: str) -> None:
    if category not in ("all", "mined"):
        return
    try:
        from quant.services.factor_library_adapter import list_mined_factors

        for mf in list_mined_factors(limit=500):
            if query and query.lower() not in _searchable_text(str(mf.get("id", "")), mf):
                continue
            mf.setdefault("extended_metrics", {})
            factors.append(mf)
    except Exception:
        pass


def list_factor_leaderboard(
    category: str = "generated", limit: int = 20, query: str = "",
    sort_by: str = "composite_score", offset: int = 0,
    root: Any = None,
) -> dict[str, Any]:
    limit, offset, sort_specs = _parse_leaderboard_options(limit, offset, sort_by)
    records = list_factors(root=root)
    factors = []
    for rec in records:
        if category != "all" and rec.zoo != category and rec.class_ != category:
            continue
        if query and query.lower() not in _searchable_text(rec.id, rec.meta or {}):
            continue
        factors.append(_leaderboard_factor_dict(rec))

    # Mined factors from the GP v2.0 factor library (best-effort).
    # Only merged for explicit `mined` / `all` so the legacy `generated`
    # leaderboard contract stays intact.
    _append_mined_factors(factors, category, query)

    total = len(factors)
    # 多字段稳定排序：按优先级倒序逐字段排序；缺失值始终排在末尾，
    # 且尊重每个字段的升/降序（历史实现用 (val, descending) 元组，恒为升序）。
    for field, descending in reversed(sort_specs):
        present = [f for f in factors if _get_sort_value(f, field) is not None]
        missing = [f for f in factors if _get_sort_value(f, field) is None]
        present.sort(key=lambda f, _field=field: _get_sort_value(f, _field), reverse=descending)  # type: ignore[misc]
        factors = present + missing
    paginated = factors[offset:offset + limit]
    return {
        "ok": True, "count": len(paginated), "total": total,
        "offset": offset, "limit": limit, "sort_by": sort_by,
        "factors": paginated,
    }


# ─── Batch Ranking API ────────────────────────────────────────────────────────

_RankSortBy = Literal[
    "icir", "ic_mean", "name", "performance", "stability", "cost", "risk", "composite"
]
_RANK_SORT_VALUES = (
    "icir", "ic_mean", "name", "performance", "stability", "cost", "risk", "composite"
)


def rank_factors_batch(
    category: str = "generated", sort_by: str = "composite", top_n: int = 20,
    min_ic: float = 0.0, max_turnover: float = 1.0, include_extended: bool = True
) -> dict[str, Any]:
    from quant.data.factor_store import load_factor_panel, load_price_panel

    sort_by_literal = cast(
        "_RankSortBy",
        sort_by if sort_by in _RANK_SORT_VALUES else "composite",
    )
    criteria = RankingCriteria(
        sort_by=sort_by_literal, top_n=top_n, min_ic=min_ic, max_turnover=max_turnover,
        category=category,
        dimension=RankingDimension(sort_by_literal) if sort_by_literal in [d.value for d in RankingDimension] else RankingDimension.COMPOSITE,
    )
    catalog = list_factor_catalog(category=category)
    factors_data = catalog.get("factors", [])
    factor_panels = {}
    categories = {}
    for f in factors_data:
        try:
            panel = load_factor_panel(f["id"])
            if panel is not None and not panel.empty:
                factor_panels[f["id"]] = panel
                categories[f["id"]] = f["category"]
        except Exception:
            continue
    if not factor_panels:
        return {"ok": True, "count": 0, "rankings": []}
    all_symbols = set()
    for panel in factor_panels.values():
        all_symbols.update(panel.columns)
    price_panel = load_price_panel(list(all_symbols))
    if price_panel is None or price_panel.empty:
        return {"ok": True, "count": 0, "rankings": [], "error": "价格数据不可用"}
    forward_returns = price_panel.pct_change(5).shift(-5)
    if include_extended:
        evaluations, extended_metrics = evaluate_factor_batch_extended(factor_panels, forward_returns, categories=categories)
    else:
        evaluations = evaluate_factor_batch(factor_panels, forward_returns, categories)
        extended_metrics = None
    rankings = rank_factors(evaluations, criteria, extended_metrics)
    results = [
        {
            "factor": entry.factor_name, "category": entry.category,
            "ic_mean": entry.ic_mean, "ic_std": entry.ic_std, "icir": entry.icir,
            "turnover": entry.turnover, "score": entry.score,
            "performance_score": entry.performance_score, "stability_score": entry.stability_score,
            "cost_score": entry.cost_score, "risk_score": entry.risk_score,
            "composite_score": entry.composite_score,
            "quantile_long_short": entry.quantile_long_short, "quantile_monotonicity": entry.quantile_monotonicity,
            "ic_stability": entry.ic_stability, "oos_ic": entry.oos_ic,
            "capacity_estimate": entry.capacity_estimate, "crowding_score": entry.crowding_score,
            "max_drawdown": entry.max_drawdown,
        }
        for entry in rankings
    ]
    return {"ok": True, "count": len(results), "sort_by": sort_by, "rankings": results}


# ─── Persistence Helpers ──────────────────────────────────────────────────────

def _save_selected_factors(
    factor_id: str, zoo: str, formula: str, params: dict[str, Any], ic_report: Any,
    turnover: float, extended_metrics: dict[str, Any] | None = None
) -> None:
    from quant.db import now_shanghai
    meta = {
        "formula": formula, "params": params,
        "ic_mean": float(ic_report.ic_mean) if ic_report.ic_mean else 0.0,
        "ic_std": float(ic_report.ic_std) if ic_report.ic_std else 0.0,
        "icir": float(ic_report.icir) if ic_report.icir else 0.0,
        "ic_positive_ratio": float(ic_report.ic_positive_ratio) if ic_report.ic_positive_ratio else 0.5,
        "t_stat": float(ic_report.t_stat) if ic_report.t_stat else 0.0,
        "p_value": float(ic_report.p_value) if ic_report.p_value else 1.0,
        "turnover": float(turnover), "effectiveness": "unrated",
        "summary": f"ICIR={ic_report.icir:.3f}, Turnover={turnover:.4f}",
    }
    if extended_metrics:
        if "quantile" in extended_metrics:
            q = extended_metrics["quantile"]
            meta["quantile"] = q
            meta["quantile_spread"] = q.get("quantile_spread")
            meta["long_short_return"] = q.get("long_short_return")
            meta["long_short_tstat"] = q.get("long_short_tstat")
            meta["monotonicity_score"] = q.get("monotonicity_score")
        if "turnover" in extended_metrics:
            t = extended_metrics["turnover"]
            meta["turnover_metrics"] = t
            meta["capacity"] = t.get("capacity_estimate")
            meta["liquidity_score"] = t.get("liquidity_score")
            meta["transaction_cost_bps"] = t.get("transaction_cost_bps")
            meta["net_return_after_cost"] = t.get("net_return_after_cost")
        if "crowding" in extended_metrics:
            c = extended_metrics["crowding"]
            meta["crowding"] = c
            meta["crowding_score"] = c.get("crowding_score")
            meta["max_similarity"] = c.get("max_similarity")
            meta["crowded_warning"] = c.get("crowded_warning")
        if "stability" in extended_metrics:
            s = extended_metrics["stability"]
            meta["stability"] = s
            meta["stability_score"] = s.get("robustness_score")
            meta["ic_stability"] = s.get("ic_stability")
            meta["out_of_sample_ic"] = s.get("out_of_sample_ic")
            meta["param_sensitivity"] = s.get("param_sensitivity")
            meta["subperiod_consistency"] = s.get("subperiod_consistency")
        if "scorecard" in extended_metrics:
            sc = extended_metrics["scorecard"]
            meta["scorecard"] = sc
            meta["composite_score"] = sc.get("total_score")
            meta["quality"] = sc.get("quality")
            meta["ic_score"] = sc.get("ic_score")
            meta["quantile_score"] = sc.get("quantile_score")
            meta["turnover_score"] = sc.get("turnover_score")
            meta["crowding_score"] = sc.get("crowding_score")
    root = _resolve_root(None)
    manifest_path = root / "manifest.json"
    manifest = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {"factors": {}}
    key = f"{zoo}/{factor_id}"
    if "factors" not in manifest:
        manifest["factors"] = {}
    existing = manifest["factors"].get(key, {})
    manifest["factors"][key] = {
        "zoo": zoo, "id": factor_id, "class_": existing.get("class_", "generated"),
        "prep": existing.get("prep", ""), "checksum": existing.get("checksum", ""),
        "created_at": existing.get("created_at", now_shanghai()),
        "rows": existing.get("rows", 0), "cols": existing.get("cols", 0),
        "meta": meta,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


__all__ = [
    "list_factor_catalog", "factor_detail", "list_factor_leaderboard",
    "rank_factors_batch", "_save_selected_factors",
]
