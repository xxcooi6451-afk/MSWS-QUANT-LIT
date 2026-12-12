"""Shared safety, formatting, and chart-data helpers for report renderers."""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

try:
    from quant.backtest.report_charts import (
        chart_cumulative_attribution,
        chart_return_timeline,
        chart_waterfall_attribution,
        chart_weight_comparison,
    )

    _CHARTS_AVAILABLE = True
except ImportError:
    _CHARTS_AVAILABLE = False
    chart_cumulative_attribution = None  # type: ignore[assignment]
    chart_return_timeline = None  # type: ignore[assignment]
    chart_waterfall_attribution = None  # type: ignore[assignment]
    chart_weight_comparison = None  # type: ignore[assignment]

__all__ = [
    "chart_cumulative_attribution",
    "chart_return_timeline",
    "chart_waterfall_attribution",
    "chart_weight_comparison",
]

_SAFE_RE = re.compile(r"[^\w\s\u4e00-\u9fff\u3000-\u303f.,;:()\-+%/\.~@:=]")
_MAX_INPUT_LEN = 200
_AMP = chr(38)
_SAFE_PATH_RE = re.compile(r"[^A-Za-z0-9._\-\\]")


def _safe_text(s: str, max_len: int = _MAX_INPUT_LEN) -> str:
    """Remove dangerous characters and truncate user-controlled text."""
    if s is None:
        return ""
    value = str(s)
    value = _SAFE_RE.sub("", value)
    return value[:max_len]


def _safe_html(s: str, max_len: int = _MAX_INPUT_LEN) -> str:
    """Escape user-controlled text for HTML output."""
    if s is None:
        return ""
    value = str(s)[:max_len]
    return (
        value.replace("&", _AMP + "amp;")
        .replace("<", _AMP + "lt;")
        .replace(">", _AMP + "gt;")
        .replace('"', _AMP + "quot;")
        .replace("'", _AMP + "#x27;")
    )


def _safe_path(path: str, *, allowed_ext: tuple[str, ...] = (".md", ".pdf"),
               base_dir: Path | None = None) -> Path:
    """Validate an output filename and reject path traversal."""
    if not path or not isinstance(path, str):
        raise ValueError("path 必须是非空字符串")

    target = Path(path)
    if target.suffix.lower() not in allowed_ext:
        raise ValueError(
            f"输出文件扩展名必须为 {allowed_ext}，得到 {target.suffix!r}"
        )

    name = str(target.name)
    if _SAFE_PATH_RE.search(name):
        raise ValueError(f"文件名包含非法字符：{name!r}")

    base = Path.cwd() if base_dir is None else base_dir
    resolved = (
        target.resolve()
        if target.is_absolute()
        else (base / target).resolve()
    )
    try:
        resolved.relative_to(base.resolve())
    except ValueError as exc:
        raise ValueError(
            f"路径穿越检测：{path!r} 解析后 {resolved} 不在 {base} 内"
        ) from exc

    return resolved


def _fmt_pct(v: float) -> str:
    sign = "+" if v >= 0 else ""
    return f"{sign}{v * 100:.2f}%"


def _fmt_num(v: float, d: int = 4) -> str:
    return f"{v:.{d}f}"


def _pct_cls(v: float) -> str:
    if v > 0:
        return "up"
    if v < 0:
        return "down"
    return ""


def _result_to_dict(result: dict[str, Any] | object) -> dict[str, Any]:
    """Normalize an attribution result object or mapping to a dict."""
    if hasattr(result, "to_dict"):
        return result.to_dict()  # type: ignore[no-any-return]
    if isinstance(result, dict):
        return result
    # Fallback for other iterable types
    try:
        return dict(result)  # type: ignore[no-any-return, call-overload]
    except (TypeError, ValueError):
        return {}


def _running_product(values: list[float | None]) -> list[float]:
    """Convert daily returns to a cumulative compounded-return series."""
    result: list[float] = []
    cumulative = 1.0
    for value in values:
        if value is None or not math.isfinite(value):
            value = 0.0
        cumulative *= 1.0 + value
        result.append(cumulative - 1.0)
    return result


def _extract_daily_chart_data(per_day: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract per-day attribution fields and cumulative return series."""
    dates = [d.get("date", "") for d in per_day]
    daily_alloc = [d.get("allocation", 0.0) for d in per_day]
    daily_sel = [d.get("selection", 0.0) for d in per_day]
    daily_int = [d.get("interaction", 0.0) for d in per_day]
    daily_active = [d.get("active_return", 0.0) for d in per_day]

    portfolio_returns = [d.get("portfolio_return", None) for d in per_day]
    portfolio_series = _running_product(daily_active)
    if any(value is not None for value in portfolio_returns):
        portfolio_series = _running_product(portfolio_returns)

    benchmark_series = _running_product(
        [d.get("benchmark_return", 0.0) for d in per_day]
    )
    return {
        "dates": dates,
        "daily_alloc": daily_alloc,
        "daily_sel": daily_sel,
        "daily_int": daily_int,
        "daily_active": daily_active,
        "portfolio_series": portfolio_series,
        "benchmark_series": benchmark_series,
    }


def _extract_sector_chart_data(sector_summary: dict[str, Any]) -> dict[str, Any]:
    """Extract the top sector attribution rows used by chart renderers."""
    sorted_sectors = sorted(
        sector_summary.items(),
        key=lambda kv: -abs(kv[1].get("total", 0)),
    )
    sec_names = [name for name, _ in sorted_sectors]
    sec_alloc = [v.get("allocation", 0.0) for _, v in sorted_sectors]
    sec_sel = [v.get("selection", 0.0) for _, v in sorted_sectors]
    sec_int = [v.get("interaction", 0.0) for _, v in sorted_sectors]
    sec_pw = [v.get("avg_weight", 0.0) for _, v in sorted_sectors]
    sec_bw = [v.get("benchmark_weight", 0.0) for _, v in sorted_sectors]
    return {
        "sectors": sec_names[:15],
        "sec_alloc": sec_alloc[:15],
        "sec_sel": sec_sel[:15],
        "sec_int": sec_int[:15],
        "sec_portfolio_weight": sec_pw[:15],
        "sec_benchmark_weight": sec_bw[:15],
    }


def _extract_chart_data(attr: dict[str, Any]) -> dict[str, Any]:
    """Extract chart-ready series from an attribution-result dict."""
    return {
        **_extract_daily_chart_data(attr.get("per_day", [])),
        **_extract_sector_chart_data(attr.get("sector_summary", {})),
    }
