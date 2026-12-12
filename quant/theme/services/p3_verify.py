"""P3：多周期验证编排 + 历史查询辅助。"""
from __future__ import annotations

from typing import Any

from quant.theme.adapters.legacy_adapter import v2_envelope
from quant.theme.runs.theme_run import ThemeRunStore
from quant.theme.verification.attribution import attribute_verification
from quant.theme.verification.multi_horizon import run_multi_horizon_verification
from quant.theme.verification.sample_report import (
    append_sample_ledger,
    build_report_from_ledger,
    compact_verification_sample,
)


def run_verification_bundle(
    *,
    asof: str,
    run_id: str | None = None,
    asof_theme: dict[str, Any],
    future_themes: list[dict[str, Any]] | None = None,
    candidates: list[dict[str, Any]] | None = None,
    future_stocks_by_horizon: dict[int, dict[str, dict[str, Any]]] | None = None,
    asof_risk: dict[str, Any] | None = None,
    future_markets: list[dict[str, Any]] | None = None,
    asof_quality: dict[str, Any] | None = None,
    market_asof: dict[str, Any] | None = None,
    record: bool = True,
) -> dict[str, Any]:
    verification = run_multi_horizon_verification(
        asof=asof,
        run_id=run_id,
        asof_theme=asof_theme,
        future_themes=future_themes,
        candidates=candidates,
        future_stocks_by_horizon=future_stocks_by_horizon,
        asof_risk=asof_risk,
        future_markets=future_markets,
    )
    future0 = (future_markets or [None])[0] if future_markets else None
    attribution = attribute_verification(
        verification,
        asof_quality=asof_quality,
        market_asof=market_asof,
        market_future=future0,
    )
    payload = {
        "verification": verification,
        "attribution": attribution,
    }
    out_run_id = run_id
    if record:
        try:
            runs = ThemeRunStore()
            run = runs.start(
                asof,
                quality=asof_quality,
                manifest={"pipeline": "p3_verify"},
            )
            out_run_id = run.get("run_id")
            runs.finish(
                out_run_id,
                status="SUCCESS",
                integrity_status=(asof_quality or {}).get("status") or "OK",
                quality=asof_quality,
                manifest={
                    "pipeline": "p3_verify",
                    "source_run_id": run_id,
                    "theme_id": asof_theme.get("theme_id"),
                    "pass_rate": verification.get("pass_rate"),
                    "attribution_n": attribution.get("n"),
                },
            )
            payload["verification"]["run_id"] = out_run_id
            payload["attribution"]["run_id"] = out_run_id
            try:
                sample = compact_verification_sample(
                    payload["verification"], payload["attribution"]
                )
                append_sample_ledger(sample)
                payload["sample_ledger"] = True
            except Exception:
                payload["sample_ledger"] = False
        except Exception:
            pass
    return v2_envelope(
        payload,
        asof=asof,
        run_id=out_run_id,
        quality=asof_quality
        or {"status": "PASS", "missing_fields": [], "stale_sources": []},
    )


def long_sample_reconciliation(*, limit: int = 200, min_samples: int = 5) -> dict[str, Any]:
    """读取验证样本账本，生成长样本对账报告。"""
    return build_report_from_ledger(limit=limit, min_samples=min_samples)


def list_verification_runs(*, limit: int = 30) -> dict[str, Any]:
    rows = ThemeRunStore().list_runs(limit=max(limit * 3, limit))
    # 过滤 p3_verify / 含 verification 清单
    out = []
    for r in rows:
        man = r.get("manifest") or {}
        if isinstance(man, str):
            continue
        if man.get("pipeline") in ("p3_verify", "p2_analyze", "p1_analyze"):
            out.append(r)
        if len(out) >= limit:
            break
    return {
        "runs": out,
        "n": len(out),
    }


def get_run_history(run_id: str) -> dict[str, Any] | None:
    return ThemeRunStore().get(run_id)
