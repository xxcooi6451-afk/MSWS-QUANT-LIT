"""把 Legacy radar 主题行挂上稳定 theme_id；不改分数。"""
from __future__ import annotations

from typing import Any

from quant.theme.master.data_quality import assess_theme_data_quality
from quant.theme.master.theme_master import ThemeMasterStore, get_default_store
from quant.theme.runs.theme_run import RULE_VERSION, SCORE_VERSION


def ensure_theme_ids(
    themes: list[dict[str, Any]],
    store: ThemeMasterStore | None = None,
    *,
    create_missing: bool = True,
) -> list[dict[str, Any]]:
    """为每条 theme 写入 theme_id；缺主数据时可播种。"""
    st = store or get_default_store()
    out: list[dict[str, Any]] = []
    for raw in themes or []:
        row = dict(raw)
        label = str(
            row.get("label") or row.get("theme_name") or row.get("name") or ""
        ).strip()
        if not label:
            out.append(row)
            continue
        hit = st.resolve(label)
        if hit is None and create_missing:
            hit = st.upsert_theme(label, source="legacy_adapter", theme_level="L3")
        if hit:
            row["theme_id"] = hit["theme_id"]
            row["theme_name"] = hit.get("theme_name") or label
            row.setdefault("theme_level", hit.get("theme_level"))
        out.append(row)
    return out


def enrich_radar_payload(
    radar: dict[str, Any],
    store: ThemeMasterStore | None = None,
    *,
    fund_ready: bool | None = None,
) -> dict[str, Any]:
    """非破坏增强：追加 theme_id / quality / rule 版本。"""
    data = dict(radar or {})
    themes = ensure_theme_ids(list(data.get("themes") or []), store)
    data["themes"] = themes
    asof = (
        data.get("asof")
        or data.get("trade_date")
        or data.get("date")
        or ""
    )
    fund_asof = data.get("fund_asof") or data.get("fund_date")
    fill = data.get("ladder_theme_fill_ratio")
    if fill is None:
        fill = (data.get("meta") or {}).get("ladder_theme_fill_ratio")
    fr = fund_ready
    if fr is None and data.get("fund_ready") is not None:
        fr = bool(data.get("fund_ready"))
    quality = assess_theme_data_quality(
        asof=str(asof) if asof else None,
        ladder_asof=str(data.get("ladder_asof") or asof or "") or None,
        fund_asof=str(fund_asof) if fund_asof else None,
        ladder_theme_fill_ratio=fill,
        fund_ready=fr,
    )
    data["quality"] = quality
    data["score_version"] = data.get("score_version") or SCORE_VERSION
    data["rule_version"] = RULE_VERSION
    data["v2_enrichment"] = "theme_id_only"
    return data


def v2_envelope(
    data: Any,
    *,
    asof: str | None = None,
    run_id: str | None = None,
    quality: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
    errors: list[str] | None = None,
    ok: bool = True,
) -> dict[str, Any]:
    q = quality or {"status": "PASS", "missing_fields": [], "stale_sources": []}
    return {
        "ok": ok,
        "asof": asof,
        "run_id": run_id,
        "version": "2.0",
        "data": data,
        "quality": q,
        "warnings": list(warnings or q.get("warnings") or []),
        "errors": list(errors or []),
        "rule_version": RULE_VERSION,
    }
