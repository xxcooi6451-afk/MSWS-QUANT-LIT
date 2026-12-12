"""从 Legacy radar/persistence 输入编排 P1 分析包。"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from quant.theme.adapters.legacy_adapter import enrich_radar_payload, v2_envelope
from quant.theme.lifecycle.activity_rank import classify_activity_rank
from quant.theme.lifecycle.theme_mainline import classify_mainline
from quant.theme.market.market_regime import classify_market_regime
from quant.theme.runs.theme_run import ThemeRunStore
from quant.theme.scoring.triple_scores import score_theme_triple

if TYPE_CHECKING:
    from quant.theme.master.theme_master import ThemeMasterStore


def _present_hist_from_theme(theme: dict[str, Any], n: int = 10) -> list[bool]:
    hist = theme.get("zt_count_hist") or theme.get("present_hist")
    if isinstance(hist, list) and hist:
        out = []
        for x in hist[-n:]:
            if isinstance(x, bool):
                out.append(x)
            else:
                try:
                    out.append(int(x) > 0)
                except (TypeError, ValueError):
                    out.append(False)
        return out
    # 退化：用 streak / rotation tag
    streak = int(theme.get("streak") or 0)
    active = (theme.get("zt_count") or 0) > 0 or streak > 0
    if streak <= 0:
        return [False] * (n - 1) + [active]
    return [False] * max(0, n - streak - 1) + [True] * min(streak, n - 1) + [active]


def _rank_hist(theme: dict[str, Any], n: int = 10) -> list[int | None]:
    rh = theme.get("rank_hist")
    if isinstance(rh, list) and rh:
        out: list[int | None] = []
        for x in rh[-n:]:
            try:
                out.append(int(x) if x is not None else None)
            except (TypeError, ValueError):
                out.append(None)
        return out
    rank = theme.get("rank")
    try:
        r = int(rank) if rank is not None else None
    except (TypeError, ValueError):
        r = None
    return [None] * (n - 1) + [r]


def _merge_persistence(
    theme: dict[str, Any], persistence: dict[str, Any]
) -> dict[str, Any]:
    merged = dict(theme)
    for key in (
        "streak",
        "max_streak",
        "rank",
        "active_days_5",
        "active_days_10",
        "active_days_20",
        "structure",
        "lifecycle",
    ):
        if merged.get(key) is None and persistence.get(key) is not None:
            merged[key] = persistence.get(key)
    if persistence.get("streak") is not None:
        merged["streak"] = persistence.get("streak")
    if persistence.get("max_streak") is not None:
        merged["max_streak"] = persistence.get("max_streak")
    return merged


def _analyze_theme(
    theme: dict[str, Any], persistence: dict[str, Any], quality: dict[str, Any], asof: Any
) -> dict[str, Any]:
    merged = _merge_persistence(theme, persistence)
    activity = classify_activity_rank(
        present_hist=_present_hist_from_theme(merged),
        rank_hist=_rank_hist(merged),
        heat_now=merged.get("score"),
        heat_prev=merged.get("score_prev"),
    )
    triple = score_theme_triple(merged)
    mainline = classify_mainline(
        daily_heat=triple["daily_heat_score"],
        persistence=triple["persistence_score"],
        structure_quality=triple["structure_quality_score"],
        streak=int(merged.get("streak") or 0),
        max_streak=int(merged.get("max_streak") or 0),
        zt_count=int(merged.get("zt_count") or merged.get("overlap_count") or 0),
        max_lbts=int(merged.get("max_lbts") or merged.get("height") or 0),
        activity_state=activity["activity_state"],
        rank_state=activity["rank_state"],
        rotation_tag=str(merged.get("rotation_tag") or merged.get("tag") or ""),
        break_rate=merged.get("break_rate"),
        promote_rate=merged.get("promote_rate"),
        data_quality_status=quality.get("status"),
        fund_missing=bool(triple.get("heat", {}).get("fund_missing")),
        theme_id=merged.get("theme_id"),
        asof=str(asof)[:10] if asof else None,
    )
    return {
        **triple,
        "activity_rank": activity,
        "mainline": mainline,
        "legacy_score": merged.get("score"),
        "rotation_tag": merged.get("rotation_tag") or merged.get("tag"),
    }


def _market_from_enriched(
    enriched: dict[str, Any], themes: list[dict[str, Any]], asof: Any
) -> dict[str, Any]:
    return classify_market_regime(
        zt_count=int(enriched.get("zt_count") or len(themes)),
        max_lbts=int(enriched.get("max_lbts") or 0),
        break_count=float(enriched.get("break_count") or 0),
        promote_rate=enriched.get("promote_rate"),
        active_theme_n=len([t for t in themes if (t.get("zt_count") or t.get("score"))]),
        asof=str(asof)[:10] if asof else None,
    )


def analyze_themes_p1(
    radar: dict[str, Any],
    *,
    store: ThemeMasterStore | None = None,
    persist_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    enriched = enrich_radar_payload(dict(radar), store=store)
    asof = enriched.get("asof") or enriched.get("trade_date") or enriched.get("date")
    themes = list(enriched.get("themes") or [])

    # 把持续度表挂到同名主题
    persist_by_name: dict[str, dict[str, Any]] = {}
    for row in persist_rows or []:
        lab = str(row.get("label") or row.get("theme_name") or "").strip()
        if lab:
            persist_by_name[lab] = row

    analyzed: list[dict[str, Any]] = []
    for th in themes:
        lab = str(th.get("label") or th.get("theme_name") or "")
        analyzed.append(
            _analyze_theme(th, persist_by_name.get(lab) or {}, enriched.get("quality") or {}, asof)
        )

    # 市场环境
    regime = _market_from_enriched(enriched, themes, asof)

    return {
        "asof": str(asof)[:10] if asof else None,
        "quality": enriched.get("quality"),
        "market": regime,
        "themes": analyzed,
        "n": len(analyzed),
        "rule_version": "p1-analyze-2026.12",
    }


def run_p1_and_record(
    radar: dict[str, Any],
    *,
    persist_rows: list[dict[str, Any]] | None = None,
    store: ThemeMasterStore | None = None,
) -> dict[str, Any]:
    """分析并写入 theme_run。"""
    payload = analyze_themes_p1(radar, store=store, persist_rows=persist_rows)
    asof = payload.get("asof") or "unknown"
    runs = ThemeRunStore()
    run = runs.start(
        asof,
        quality=payload.get("quality"),
        manifest={"pipeline": "p1_analyze"},
    )
    runs.finish(
        run["run_id"],
        status="SUCCESS",
        integrity_status=(payload.get("quality") or {}).get("status") or "OK",
        quality=payload.get("quality"),
        manifest={
            "pipeline": "p1_analyze",
            "market_state": (payload.get("market") or {}).get("market_state"),
            "theme_n": payload.get("n"),
        },
    )
    return v2_envelope(
        payload,
        asof=asof,
        run_id=run.get("run_id"),
        quality=payload.get("quality"),
        warnings=(payload.get("quality") or {}).get("warnings") or [],
    )
