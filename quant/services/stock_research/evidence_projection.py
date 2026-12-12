"""StockEvidenceBundle 投影：把研究上下文投影为可引用证据条目。"""
from __future__ import annotations

import logging
from datetime import date, datetime, timezone
from typing import Any
from uuid import uuid4

from quant.services.stock_research.asset_catalog import DEFINITION_VERSION, get_asset

logger = logging.getLogger(__name__)

BUNDLE_VERSION = "stock_evidence_bundle_v1"
_FACT = "FACT"
_DERIVED = "DERIVED"
_MODEL = "MODEL"
_META = "META"


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _code6(symbol: str) -> str:
    digits = "".join(ch for ch in str(symbol or "") if ch.isdigit())
    return digits[-6:] if len(digits) >= 6 else digits


def _dq(context: Any, name: str) -> dict[str, Any]:
    dq = getattr(context, "data_quality", None)
    if dq is None and isinstance(context, dict):
        dq = context.get("data_quality")
    if not isinstance(dq, dict):
        return {}
    item = dq.get(name) or {}
    return dict(item) if isinstance(item, dict) else {}


def _attr(context: Any, name: str, default: Any = None) -> Any:
    if hasattr(context, name):
        return getattr(context, name)
    if isinstance(context, dict):
        return context.get(name, default)
    return default


def _entry(
    *,
    asset_id: str,
    evidence_type: str,
    value: Any,
    unit: str = "",
    source_module: str,
    available_time: str = "",
    quality_status: str = "ok",
    label: str = "",
    extras: dict[str, Any] | None = None,
) -> dict[str, Any]:
    asset = get_asset(asset_id) or {}
    eid = f"ev_{asset_id.replace('.', '_')}_{uuid4().hex[:10]}"
    out: dict[str, Any] = {
        "evidence_id": eid,
        "asset_id": asset_id,
        "type": evidence_type,
        "value": value,
        "unit": unit or str(asset.get("unit") or ""),
        "source_module": source_module,
        "available_time": available_time or "",
        "collected_at": _now_iso(),
        "quality_status": quality_status,
        "definition_version": str(
            asset.get("definition_version") or DEFINITION_VERSION
        ),
        "label": label or asset_id,
    }
    if extras:
        out["extras"] = extras
    return out


def _project_bars(symbol: str, context: Any, as_of: str) -> list[dict[str, Any]]:
    bars = list(_attr(context, "bars") or [])
    dq = _dq(context, "bars")
    status = str(dq.get("status") or ("ok" if bars else "empty"))
    last = bars[-1] if bars else {}
    close = last.get("close")
    bar_date = str(last.get("date") or last.get("datetime") or "")[:10]
    return [
        _entry(
            asset_id="bars.daily",
            evidence_type=_FACT,
            value={
                "bars": len(bars),
                "last_close": close,
                "last_date": bar_date,
            },
            unit="CNY/share",
            source_module="research_context.bars",
            available_time=bar_date or as_of,
            quality_status=status,
            label="日线收盘",
            extras={"symbol": symbol},
        )
    ]


def _project_fundamentals(symbol: str, context: Any, as_of: str) -> list[dict[str, Any]]:
    fund = dict(_attr(context, "fundamentals") or {})
    dq = _dq(context, "fundamentals")
    status = str(dq.get("status") or ("ok" if fund else "empty"))
    observed = str(dq.get("observed_at") or fund.get("report_date") or "")[:10]
    pe = fund.get("pe") if fund.get("pe") is not None else fund.get("pe_ratio")
    pb = fund.get("pb") if fund.get("pb") is not None else fund.get("pb_ratio")
    return [
        _entry(
            asset_id="fundamentals.basic",
            evidence_type=_FACT,
            value={"pe": pe, "pb": pb, "roe": fund.get("roe"), "growth": fund.get("growth")},
            unit="ratio",
            source_module="research_context.fundamentals",
            available_time=observed or as_of,
            quality_status=status,
            label="基本面摘要",
            extras={"symbol": symbol},
        )
    ]


def _project_news(symbol: str, context: Any, as_of: str) -> list[dict[str, Any]]:
    news = list(_attr(context, "news") or [])
    dq = _dq(context, "news")
    status = str(dq.get("status") or ("ok" if news else "empty"))
    observed = str(dq.get("observed_at") or "")[:10]
    return [
        _entry(
            asset_id="news.events",
            evidence_type=_FACT,
            value={"count": len(news)},
            unit="count",
            source_module="research_context.news",
            available_time=observed or as_of,
            quality_status=status,
            label="新闻事件数",
            extras={"symbol": symbol},
        )
    ]


def _project_macro(context: Any, as_of: str) -> list[dict[str, Any]]:
    macro = dict(_attr(context, "macro") or {})
    dq = _dq(context, "macro")
    status = str(dq.get("status") or ("ok" if macro else "empty"))
    observed = str(dq.get("observed_at") or macro.get("date") or "")[:10]
    return [
        _entry(
            asset_id="macro.context",
            evidence_type=_FACT,
            value={"keys": sorted(macro.keys())[:12], "has_data": bool(macro)},
            unit="mixed",
            source_module="research_context.macro",
            available_time=observed or as_of,
            quality_status=status,
            label="宏观背景",
        )
    ]


def _project_theme(symbol: str, context: Any, as_of: str) -> list[dict[str, Any]]:
    theme = dict(_attr(context, "theme_ctx") or {})
    case = dict(_attr(context, "case") or {})
    has_theme = bool(
        theme.get("theme_name")
        or theme.get("theme")
        or case.get("theme_label")
        or theme.get("rank") is not None
    )
    role_status = "ok" if has_theme else "empty"
    lifecycle = (
        theme.get("lifecycle")
        or theme.get("theme_stage")
        or theme.get("stage")
        or None
    )
    entries = [
        _entry(
            asset_id="theme.role",
            evidence_type=_FACT if has_theme else _META,
            value={
                "theme_name": theme.get("theme_name") or case.get("theme_label") or "",
                "rank": theme.get("rank"),
                "role": theme.get("role") or case.get("structure_role") or "",
                "applicable": has_theme,
                "skip_reason": None if has_theme else "NOT_APPLICABLE",
            },
            unit="label",
            source_module="theme_ctx",
            available_time=str(theme.get("asof") or as_of)[:10],
            quality_status=role_status,
            label="题材角色",
            extras={"symbol": symbol},
        ),
        _entry(
            asset_id="theme.lifecycle",
            evidence_type=_FACT if lifecycle else _META,
            value={"lifecycle": lifecycle, "applicable": lifecycle is not None},
            unit="label",
            source_module="theme_ctx",
            available_time=str(theme.get("asof") or as_of)[:10],
            quality_status="ok" if lifecycle else "empty",
            label="题材生命周期",
            extras={"symbol": symbol, "skip_reason": None if lifecycle else "NOT_APPLICABLE"},
        ),
    ]
    return entries


def _project_quality(context: Any, as_of: str) -> list[dict[str, Any]]:
    dq = _attr(context, "data_quality") or {}
    coverage = {
        name: {
            "status": (meta or {}).get("status") if isinstance(meta, dict) else None,
            "error": (meta or {}).get("error") if isinstance(meta, dict) else None,
            "observed_at": (meta or {}).get("observed_at") if isinstance(meta, dict) else None,
        }
        for name, meta in (dq.items() if isinstance(dq, dict) else [])
    }
    gaps = [
        name
        for name, meta in coverage.items()
        if (meta or {}).get("status") not in ("ok", None)
    ]
    return [
        _entry(
            asset_id="quality.coverage",
            evidence_type=_META,
            value={"coverage": coverage, "gaps": gaps},
            unit="status",
            source_module="research_context.data_quality",
            available_time=as_of,
            quality_status="ok",
            label="数据覆盖",
        )
    ]


def collect_stock_evidence(
    symbol: str,
    as_of: str | date | None = None,
    context: Any = None,
    *,
    extras: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """从研究上下文投影 StockEvidenceBundle。

    Parameters
    ----------
    symbol:
        证券代码。
    as_of:
        研究时点（ISO date）；缺省今天。
    context:
        ``ResearchContext`` 或同构 dict。
    extras:
        可选已算好的域结果（如 main_force / valuation / snapshot）。
    """
    code = _code6(symbol)
    as_of_s = (
        as_of.isoformat()
        if isinstance(as_of, date)
        else (str(as_of)[:10] if as_of else date.today().isoformat())
    )
    context = context or {}
    extras = dict(extras or {})
    items: list[dict[str, Any]] = []

    try:
        items.extend(_project_bars(code, context, as_of_s))
        items.extend(_project_fundamentals(code, context, as_of_s))
        items.extend(_project_news(code, context, as_of_s))
        items.extend(_project_macro(context, as_of_s))
        items.extend(_project_theme(code, context, as_of_s))
        items.extend(_project_quality(context, as_of_s))
    except Exception:
        logger.exception("evidence projection core failed for %s", code)

    snapshot = extras.get("snapshot") or {}
    if snapshot:
        items.append(
            _entry(
                asset_id="snapshot.price",
                evidence_type=_DERIVED,
                value={
                    "current": snapshot.get("current"),
                    "ma5": snapshot.get("ma5"),
                    "ma20": snapshot.get("ma20"),
                    "vol_ratio": snapshot.get("vol_ratio"),
                    "ret5": snapshot.get("ret5"),
                    "dist_ma20": snapshot.get("dist_ma20"),
                },
                unit="mixed",
                source_module="tracks.stock_snapshot",
                available_time=as_of_s,
                quality_status="ok" if snapshot.get("current") is not None else "empty",
                label="价格快照",
                extras={"symbol": code},
            )
        )

    main_force = extras.get("main_force")
    if isinstance(main_force, dict) and main_force:
        items.append(
            _entry(
                asset_id="capital.main_force",
                evidence_type=_MODEL,
                value={
                    "primary_behavior": main_force.get("primary_behavior"),
                    "confidence": main_force.get("confidence"),
                    "ok": main_force.get("ok"),
                    "intent_flag": main_force.get("intent_flag") or "NOT_REAL_INTENT",
                    "conflict_note": main_force.get("conflict_note"),
                    "timeframes": main_force.get("timeframes") or {},
                    "layers_status": main_force.get("layers_status") or {},
                    "layer_digest": main_force.get("layer_digest") or {},
                    "trajectory_path": main_force.get("trajectory_path"),
                    "rule_version": main_force.get("rule_version"),
                    "data_source": main_force.get("data_source"),
                },
                unit="label",
                source_module="main_force_behavior",
                available_time=as_of_s,
                quality_status="ok" if main_force.get("ok") else "empty",
                label="主力行为",
                extras={
                    "symbol": code,
                    "summary": main_force.get("summary"),
                    "disclaimer": main_force.get("disclaimer")
                    or "推断≠真实主力意图",
                },
            )
        )

    valuation = extras.get("valuation")
    if isinstance(valuation, dict) and valuation:
        items.append(
            _entry(
                asset_id="valuation.summary",
                evidence_type=_MODEL if valuation.get("ok") else _META,
                value=valuation.get("summary") or valuation,
                unit="mixed",
                source_module=str(valuation.get("source_module") or "valuation.adapter"),
                available_time=str(valuation.get("available_time") or as_of_s)[:10],
                quality_status="ok" if valuation.get("ok") else "empty",
                label="估值摘要",
                extras={"symbol": code, "gap": valuation.get("gap")},
            )
        )

    quant_ml = extras.get("quant_ml")
    if isinstance(quant_ml, dict) and quant_ml:
        items.append(
            _entry(
                asset_id="factors.snapshot",
                evidence_type=_DERIVED if quant_ml.get("ok") else _META,
                value={
                    "factors": quant_ml.get("factors") or {},
                    "top": quant_ml.get("top") or [],
                    "ok": quant_ml.get("ok"),
                },
                unit="score",
                source_module=str(
                    quant_ml.get("source_module") or "research_context.factors"
                ),
                available_time=str(quant_ml.get("observed_at") or as_of_s)[:10],
                quality_status="ok" if quant_ml.get("ok") else "empty",
                label="因子截面",
                extras={
                    "symbol": code,
                    "gap": quant_ml.get("gap"),
                    "disclaimer": quant_ml.get("disclaimer")
                    or "因子截面只读投影，非交易指令",
                },
            )
        )

    by_asset = {str(e.get("asset_id")): e for e in items if e.get("asset_id")}
    gaps = [
        aid
        for aid, e in by_asset.items()
        if str(e.get("quality_status") or "") not in ("ok",)
    ]
    return {
        "schema_version": BUNDLE_VERSION,
        "symbol": code,
        "as_of": as_of_s,
        "collected_at": _now_iso(),
        "definition_version": DEFINITION_VERSION,
        "items": items,
        "by_asset": {k: v.get("evidence_id") for k, v in by_asset.items()},
        "data_gaps": gaps,
        "item_count": len(items),
    }


def bundle_summary(bundle: dict[str, Any] | None, *, max_items: int = 12) -> dict[str, Any]:
    """API 透出用截断摘要（避免巨型 payload）。"""
    if not isinstance(bundle, dict):
        return {}
    items = list(bundle.get("items") or [])[: max(0, int(max_items))]
    slim = []
    for e in items:
        slim.append({
            "evidence_id": e.get("evidence_id"),
            "asset_id": e.get("asset_id"),
            "type": e.get("type"),
            "label": e.get("label"),
            "quality_status": e.get("quality_status"),
            "value": e.get("value"),
            "source_module": e.get("source_module"),
        })
    return {
        "schema_version": bundle.get("schema_version"),
        "symbol": bundle.get("symbol"),
        "as_of": bundle.get("as_of"),
        "item_count": bundle.get("item_count"),
        "data_gaps": list(bundle.get("data_gaps") or []),
        "by_asset": dict(bundle.get("by_asset") or {}),
        "items": slim,
    }


__all__ = [
    "BUNDLE_VERSION",
    "bundle_summary",
    "collect_stock_evidence",
]
