"""P2 编排：结构角色 + 四通道候选 + 风险过滤。"""
from __future__ import annotations

from typing import Any

from quant.theme.adapters.legacy_adapter import enrich_radar_payload, v2_envelope
from quant.theme.candidates.industry_chain_candidates import (
    discover_industry_chain_candidates,
)
from quant.theme.candidates.limitup_candidates import (
    adapt_legacy_pipeline_rows,
    discover_limitup_candidates,
)
from quant.theme.candidates.low_position_candidates import (
    discover_low_position_candidates,
)
from quant.theme.candidates.pool import merge_candidate_pool
from quant.theme.candidates.trend_candidates import discover_trend_candidates
from quant.theme.master.theme_master import ThemeMasterStore
from quant.theme.risk.theme_risk import apply_risk_to_pool
from quant.theme.runs.theme_run import ThemeRunStore
from quant.theme.services.p1_analyze import analyze_themes_p1
from quant.theme.structure.theme_diffusion import analyze_structure_diffusion
from quant.theme.structure.theme_roles import classify_theme_roles


def _theme_stocks(theme: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("stocks", "members", "universe", "stock_list"):
        v = theme.get(key)
        if isinstance(v, list) and v:
            return list(v)
    # structure.leader/core/followers → 扁平
    st = theme.get("structure") or {}
    rows: list[dict[str, Any]] = []
    if isinstance(st.get("leader"), dict):
        rows.append(dict(st["leader"]))
    rows.extend(dict(x) for x in st.get("core") or [] if isinstance(x, dict))
    rows.extend(dict(x) for x in st.get("followers") or [] if isinstance(x, dict))
    return rows


def _stocks_by_key(themes: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    indexed: dict[str, list[dict[str, Any]]] = {}
    for theme in themes:
        stocks = _theme_stocks(theme)
        for key in (
            str(theme.get("theme_id") or ""),
            str(theme.get("label") or theme.get("theme_name") or ""),
        ):
            if key:
                indexed[key] = stocks
    return indexed


def _analyze_p2_theme(
    theme: dict[str, Any], stocks: list[dict[str, Any]], asof: Any
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    tid = str(theme.get("theme_id") or "")
    name = str(theme.get("theme_name") or theme.get("label") or "")
    roles = classify_theme_roles(stocks, theme_id=tid, theme_name=name)
    diffusion = analyze_structure_diffusion(
        stocks, roles_payload=roles, theme_id=tid, theme_name=name
    )
    row = dict(theme)
    row["structure"] = diffusion
    row["roles"] = roles
    limitup = discover_limitup_candidates(stocks, theme_id=tid, theme_name=name, asof=asof)
    trend = discover_trend_candidates(stocks, theme_id=tid, theme_name=name, asof=asof)
    low = discover_low_position_candidates(stocks, theme_id=tid, theme_name=name, asof=asof)
    chain = discover_industry_chain_candidates(stocks, theme_id=tid, theme_name=name, asof=asof)
    return row, diffusion, limitup, trend, low, chain


def analyze_themes_p2(
    radar: dict[str, Any],
    *,
    store: ThemeMasterStore | None = None,
    persist_rows: list[dict[str, Any]] | None = None,
    pipeline: dict[str, Any] | list | None = None,
    market_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """在 P1 包之上挂载 structure + candidates。"""
    p1 = analyze_themes_p1(radar, store=store, persist_rows=persist_rows)
    enriched = enrich_radar_payload(dict(radar), store=store)
    asof = p1.get("asof") or enriched.get("asof")
    themes_p1 = list(p1.get("themes") or [])
    market = market_override or p1.get("market")

    # 原始主题股票：按 label / theme_id 索引
    raw_themes = list(enriched.get("themes") or [])
    stocks_by_key: dict[str, list[dict[str, Any]]] = {}
    stocks_by_key = _stocks_by_key(raw_themes)

    structures: list[dict[str, Any]] = []
    limitup_all: list[dict[str, Any]] = []
    trend_all: list[dict[str, Any]] = []
    low_all: list[dict[str, Any]] = []
    chain_all: list[dict[str, Any]] = []
    themes_out: list[dict[str, Any]] = []
    themes_by_id: dict[str, dict[str, Any]] = {}

    for t in themes_p1:
        tid = str(t.get("theme_id") or "")
        stocks = stocks_by_key.get(tid) or stocks_by_key.get(
            str(t.get("theme_name") or t.get("label") or "")
        ) or []
        row, diffusion, limitup, trend, low, chain = _analyze_p2_theme(t, stocks, asof)
        structures.append(diffusion)

        limitup_all.extend(limitup)
        trend_all.extend(trend)
        low_all.extend(low)
        chain_all.extend(chain)

        themes_out.append(row)
        if tid:
            themes_by_id[tid] = row

    # Legacy 连板管道补充
    if pipeline is not None:
        limitup_all.extend(
            adapt_legacy_pipeline_rows(pipeline, asof=asof)
        )

    pool = merge_candidate_pool(
        limitup_all, trend_all, low_all, chain_all, asof=asof
    )
    pool = apply_risk_to_pool(pool, market=market, themes_by_id=themes_by_id)

    return {
        "asof": asof,
        "market": market,
        "themes": themes_out,
        "structures": structures,
        "candidates": pool.get("candidates") or [],
        "candidate_pool": pool,
        "risk": pool.get("risk"),
        "rule_version": "p2-analyze-2026.12",
    }


def run_p2_and_record(
    radar: dict[str, Any],
    *,
    persist_rows: list[dict[str, Any]] | None = None,
    pipeline: dict[str, Any] | list | None = None,
    record: bool = True,
) -> dict[str, Any]:
    store = ThemeMasterStore()
    result = analyze_themes_p2(
        radar,
        store=store,
        persist_rows=persist_rows,
        pipeline=pipeline,
    )
    asof = result.get("asof")
    run_id = None
    quality = {"status": "PASS", "missing_fields": [], "stale_sources": []}
    # 资金缺失等：WARN 但不清零（沿用 P1 思路）
    if radar.get("fund_ready") is False:
        quality = {
            "status": "WARN",
            "missing_fields": ["fund"],
            "stale_sources": [],
            "notes": ["fund_missing_not_zero"],
        }
    if record:
        try:
            runs = ThemeRunStore()
            run = runs.start(
                str(asof or "unknown"),
                quality=quality,
                manifest={"pipeline": "p2_analyze"},
            )
            run_id = run.get("run_id")
            runs.finish(
                run_id,
                status="SUCCESS",
                integrity_status=quality.get("status") or "OK",
                quality=quality,
                manifest={
                    "pipeline": "p2_analyze",
                    "n_themes": len(result.get("themes") or []),
                    "n_candidates": len(result.get("candidates") or []),
                    "by_channel": (result.get("candidate_pool") or {}).get(
                        "by_channel"
                    ),
                    "risk_level": (result.get("risk") or {}).get("level"),
                    "rule_version": result.get("rule_version"),
                },
            )
        except Exception:
            run_id = None
    return v2_envelope(
        {
            "market": result.get("market"),
            "themes": result.get("themes"),
            "structures": result.get("structures"),
            "candidates": result.get("candidates"),
            "candidate_pool": {
                "n": (result.get("candidate_pool") or {}).get("n"),
                "by_channel": (result.get("candidate_pool") or {}).get("by_channel"),
            },
            "risk": result.get("risk"),
            "p2_rule_version": result.get("rule_version"),
        },
        asof=asof,
        run_id=run_id,
        quality=quality,
    )
