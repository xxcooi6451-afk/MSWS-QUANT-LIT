"""回测误差指标（C16-2）：利润预测误差 + 分组统计 + 可复现报告。

仅对 STRICT 样本计正式误差；LOOSE/EXCLUDED 可附列但不计入主汇总。
实际利润≈0 或为负时不用 MAPE，改用绝对误差 / sMAPE / 方向。
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def _f(v: Any) -> float | None:
    try:
        if v is None or v == "":
            return None
        x = float(v)
        return None if x != x else x
    except (TypeError, ValueError):
        return None


def profit_errors(
    forecast: float | None,
    actual: float | None,
    *,
    epsilon: float = 1e6,
) -> dict[str, Any]:
    """单点利润预测误差。"""
    f = _f(forecast)
    a = _f(actual)
    if f is None or a is None:
        return {
            "ok": False,
            "reason": "缺 forecast 或 actual",
            "absolute_error": None,
            "relative_error": None,
            "smape": None,
            "mape": None,
            "direction_hit": None,
        }
    abs_err = abs(f - a)
    rel = abs_err / max(abs(a), epsilon)
    denom = abs(f) + abs(a)
    smape = (2.0 * abs_err / denom) if denom > 0 else None
    # MAPE：实际接近 0 或负值时标记不适用
    mape = None
    mape_applicable = a > epsilon
    if mape_applicable:
        mape = abs_err / abs(a)
    # 方向：预测与实际相对 0 的符号（或相对上一期由调用方预处理）
    direction_hit = (f >= 0) == (a >= 0)
    return {
        "ok": True,
        "forecast": f,
        "actual": a,
        "absolute_error": abs_err,
        "relative_error": rel,
        "smape": smape,
        "mape": mape,
        "mape_applicable": mape_applicable,
        "direction_hit": direction_hit,
        "signed_error": f - a,
    }


def valuation_band_metrics(
    *,
    actual_equity: float | None,
    bear: float | None,
    base: float | None,
    bull: float | None,
) -> dict[str, Any]:
    """估值区间覆盖与中枢偏差。"""
    a = _f(actual_equity)
    lo = _f(bear)
    mid = _f(base)
    hi = _f(bull)
    if a is None or lo is None or hi is None:
        return {
            "ok": False,
            "reason": "缺实际价值或区间端点",
            "coverage": None,
            "center_bias": None,
            "band_width": None,
        }
    if lo > hi:
        lo, hi = hi, lo
    coverage = lo <= a <= hi
    center_bias = None if mid is None else (mid - a) / max(abs(a), 1.0)
    width = (hi - lo) / max(abs(mid or a), 1.0)
    return {
        "ok": True,
        "coverage": coverage,
        "center_bias": center_bias,
        "band_width": width,
        "actual": a,
        "bear": lo,
        "base": mid,
        "bull": hi,
    }


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _median(xs: list[float]) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 else 0.5 * (s[mid - 1] + s[mid])


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """一组误差行的汇总。"""
    abs_errs = [r["absolute_error"] for r in rows if r.get("absolute_error") is not None]
    rels = [r["relative_error"] for r in rows if r.get("relative_error") is not None]
    smapes = [r["smape"] for r in rows if r.get("smape") is not None]
    mapes = [
        r["mape"]
        for r in rows
        if r.get("mape") is not None and r.get("mape_applicable")
    ]
    dirs = [r["direction_hit"] for r in rows if r.get("direction_hit") is not None]
    covs = [r["coverage"] for r in rows if r.get("coverage") is not None]
    return {
        "n": len(rows),
        "mae": _mean(abs_errs),
        "median_ae": _median(abs_errs),
        "mean_relative_error": _mean(rels),
        "mean_smape": _mean(smapes),
        "mean_mape": _mean(mapes),
        "mape_n": len(mapes),
        "direction_hit_rate": (sum(1 for d in dirs if d) / len(dirs)) if dirs else None,
        "band_coverage_rate": (sum(1 for c in covs if c) / len(covs)) if covs else None,
    }


def evaluate_observations(
    observations: list[dict[str, Any]],
    *,
    strict_only: bool = True,
) -> dict[str, Any]:
    """对观测列表计算点误差并按 bucket/tier 分组。

    每条 observation 建议字段：
      symbol, asof, bucket, tier,
      forecast_profit, actual_profit,
      equity_bear/base/bull, actual_equity (可选)
    """
    scored: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for raw in observations:
        tier = str(raw.get("tier") or "STRICT").upper()
        if strict_only and tier != "STRICT":
            skipped.append({"symbol": raw.get("symbol"), "tier": tier, "reason": "非 STRICT"})
            continue
        pe = profit_errors(raw.get("forecast_profit"), raw.get("actual_profit"))
        vb = valuation_band_metrics(
            actual_equity=raw.get("actual_equity"),
            bear=raw.get("equity_bear"),
            base=raw.get("equity_base"),
            bull=raw.get("equity_bull"),
        )
        if not pe.get("ok"):
            skipped.append(
                {
                    "symbol": raw.get("symbol"),
                    "tier": tier,
                    "reason": pe.get("reason"),
                }
            )
            continue
        row = {
            "symbol": raw.get("symbol"),
            "asof": raw.get("asof"),
            "bucket": raw.get("bucket") or "unknown",
            "tier": tier,
            **pe,
            "coverage": vb.get("coverage") if vb.get("ok") else None,
            "center_bias": vb.get("center_bias") if vb.get("ok") else None,
            "band_width": vb.get("band_width") if vb.get("ok") else None,
        }
        scored.append(row)

    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in scored:
        by_bucket[str(r.get("bucket") or "unknown")].append(r)

    return {
        "schema": "C16-2",
        "strict_only": strict_only,
        "n_scored": len(scored),
        "n_skipped": len(skipped),
        "overall": summarize_group(scored),
        "by_bucket": {k: summarize_group(v) for k, v in sorted(by_bucket.items())},
        "rows": scored,
        "skipped": skipped,
    }


def render_error_report(result: dict[str, Any]) -> str:
    """可复现 Markdown 报告。"""
    ov = result.get("overall") or {}
    lines = [
        "# 回测误差报告（C16-2）",
        "",
        f"- schema：`{result.get('schema')}`",
        f"- strict_only：`{result.get('strict_only')}`",
        f"- 计分样本：`{result.get('n_scored')}` · 跳过：`{result.get('n_skipped')}`",
        "",
        "## 总体",
        "",
        f"- MAE：`{_fmt(ov.get('mae'))}`",
        f"- Median AE：`{_fmt(ov.get('median_ae'))}`",
        f"- Mean RelErr：`{_fmt_pct(ov.get('mean_relative_error'))}`",
        f"- Mean sMAPE：`{_fmt_pct(ov.get('mean_smape'))}`",
        f"- Mean MAPE（仅 actual>ε）：`{_fmt_pct(ov.get('mean_mape'))}` n={ov.get('mape_n')}",
        f"- 方向命中率：`{_fmt_pct(ov.get('direction_hit_rate'))}`",
        f"- 估值区间覆盖率：`{_fmt_pct(ov.get('band_coverage_rate'))}`",
        "",
        "## 分组（bucket）",
        "",
        "| bucket | n | MAE | sMAPE | 方向命中 | 区间覆盖 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for bucket, g in (result.get("by_bucket") or {}).items():
        lines.append(
            f"| {bucket} | {g.get('n')} | {_fmt(g.get('mae'))} | "
            f"{_fmt_pct(g.get('mean_smape'))} | {_fmt_pct(g.get('direction_hit_rate'))} | "
            f"{_fmt_pct(g.get('band_coverage_rate'))} |"
        )
    lines.extend(["", "> MAPE 在实际利润≤ε 或为负时不适用；正式汇总以 STRICT 为准。", ""])
    return "\n".join(lines)


def write_error_report(
    result: dict[str, Any],
    path: Path | str,
) -> Path:
    fp = Path(path)
    fp.parent.mkdir(parents=True, exist_ok=True)
    md = render_error_report(result)
    fp.write_text(md, encoding="utf-8")
    js = fp.with_suffix(".json")
    # rows 可能很长，完整落盘便于复现
    js.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return fp


def _fmt(v: Any) -> str:
    x = _f(v)
    if x is None:
        return "—"
    if abs(x) >= 1e8:
        return f"{x / 1e8:.2f}亿"
    if abs(x) >= 1e4:
        return f"{x:,.0f}"
    return f"{x:.4g}"


def _fmt_pct(v: Any) -> str:
    x = _f(v)
    if x is None:
        return "—"
    return f"{x * 100:.1f}%"
