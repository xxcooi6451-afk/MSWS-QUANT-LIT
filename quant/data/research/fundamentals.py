"""Fundamentals data provider for the research engine."""
from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

from .base import (
    ProviderResult,
    freshness_status,
    parse_observed_date,
    records_from_payload,
)

logger = logging.getLogger(__name__)

_CACHE: dict[str, tuple[float, FundamentalMetrics]] = {}
_CACHE_TTL_SEC = 3600


@dataclass(frozen=True)
class FundamentalMetrics:
    """Key financial metrics for one stock."""

    symbol: str
    pe_ratio: float
    pb_ratio: float
    roe: float
    revenue_growth: float
    debt_to_equity: float
    report_date: str


def _clear_cache() -> None:
    """Test helper."""
    _CACHE.clear()


def _safe_float(
    raw: dict[str, Any], key: str | tuple[str, ...], default: float = 0.0,
) -> float:
    """从兼容列名中提取有限数值，缺失和 NaN 不作为有效观测。"""
    keys = (key,) if isinstance(key, str) else key
    for name in keys:
        if name not in raw:
            continue
        try:
            value = float(raw[name])
        except (ValueError, TypeError):
            continue
        if math.isfinite(value):
            return value
    return default


def _optional_float(
    raw: dict[str, Any], key: str | tuple[str, ...],
) -> float | None:
    """缺失返回 None（不要把缺字段当成 0）。"""
    keys = (key,) if isinstance(key, str) else key
    for name in keys:
        if name not in raw:
            continue
        try:
            value = float(raw[name])
        except (ValueError, TypeError):
            continue
        if math.isfinite(value):
            return value
    return None


def _report_date(raw: dict[str, Any]) -> str:
    return str(raw.get("报告期", raw.get("日期", raw.get("report_date", ""))))


def _latest_close_tdx(symbol: str) -> float | None:
    """本地通达信最新收盘价，用于推算 PE/PB。"""
    try:
        from datetime import date, timedelta

        from quant.data.providers.tdx_local import read_day_bars

        end = date.today()
        start = end - timedelta(days=30)
        bars = read_day_bars(symbol, start.isoformat(), end.isoformat()) or []
        if not bars:
            return None
        close = float(bars[-1].get("close") or 0)
    except Exception:
        logger.debug(
            "[fundamentals] TDX close unavailable for %s", symbol, exc_info=True
        )
        return None
    return close if close > 0 else None


def _enrich_valuation(
    symbol: str, raw: dict[str, Any], *, pe: float | None, pb: float | None,
) -> tuple[float, float]:
    """财务表通常无市盈率/市净率：用收盘价÷每股收益/每股净资产补齐。

    - 盈利为负 → PE 记 0 且由上层按「不可用」处理（不写假 0 估值结论）
    - 返回值仍是 float，缺省用 0 表示不可用（与历史字段兼容）
    """
    if pe is not None and pe > 0 and pb is not None and pb > 0:
        return float(pe), float(pb)

    close = _latest_close_tdx(symbol)
    eps = _optional_float(
        raw,
        (
            "加权每股收益(元)",
            "摊薄每股收益(元)",
            "每股收益_调整后(元)",
            "基本每股收益",
        ),
    )
    bps = _optional_float(
        raw,
        (
            "每股净资产_调整后(元)",
            "每股净资产_调整前(元)",
            "调整后的每股净资产(元)",
            "每股净资产",
        ),
    )
    out_pe = float(pe) if pe is not None and pe > 0 else 0.0
    out_pb = float(pb) if pb is not None and pb > 0 else 0.0
    if close and eps is not None and eps > 0 and out_pe <= 0:
        out_pe = close / eps
    if close and bps is not None and bps > 0 and out_pb <= 0:
        out_pb = close / bps
    return out_pe, out_pb


def _normalize(symbol: str, raw: dict[str, Any]) -> FundamentalMetrics:
    """Convert akshare financial dict to FundamentalMetrics."""
    pe_raw = _optional_float(raw, ("市盈率(动态)", "市盈率", "PE"))
    pb_raw = _optional_float(raw, ("市净率", "PB"))
    pe, pb = _enrich_valuation(symbol, raw, pe=pe_raw, pb=pb_raw)
    return FundamentalMetrics(
        symbol=symbol,
        pe_ratio=pe,
        pb_ratio=pb,
        roe=_safe_float(raw, ("净资产收益率(%)", "加权净资产收益率(%)")),
        revenue_growth=_safe_float(
            raw, ("营收同比增长率(%)", "主营业务收入增长率(%)"),
        ),
        debt_to_equity=_safe_float(raw, ("资产负债率(%)", "产权比率(%)")),
        report_date=_report_date(raw),
    )


def fetch_fundamentals(
    symbol: str,
    *,
    fetcher: Callable[[str], Any] | None = None,
) -> FundamentalMetrics | None:
    """Fetch latest fundamental metrics for a symbol.

    Returns None if the fetch fails or data is unavailable.
    """
    return fetch_fundamentals_detailed(
        symbol, fetcher=fetcher,
    ).data


def fetch_fundamentals_detailed(
    symbol: str,
    *,
    fetcher: Callable[[str], Any] | None = None,
    as_of: date | None = None,
) -> ProviderResult[FundamentalMetrics]:
    """Fetch fundamentals with explicit source and freshness metadata."""
    reference_date = as_of or date.today()
    cache_key = f"fund:{symbol}"
    cached = _CACHE.get(cache_key)
    if cached and (time.time() - cached[0]) < _CACHE_TTL_SEC:
        return _fundamentals_result(cached[1], as_of=reference_date)

    if fetcher is None:
        try:
            import akshare as ak
            fetcher = ak.stock_financial_analysis_indicator
        except ImportError:
            logger.warning("[fundamentals] akshare not installed")
            return ProviderResult(
                status="source_unavailable", error="akshare_unavailable",
            )

    try:
        raw_list = records_from_payload(fetcher(symbol))
        if not raw_list:
            return ProviderResult(status="empty")
        _, latest = max(
            enumerate(raw_list),
            key=lambda item: (
                parse_observed_date(_report_date(item[1])) or date.min,
                item[0],
            ),
        )
        metrics = _normalize(symbol, latest)
        _CACHE[cache_key] = (time.time(), metrics)
        logger.info("[fundamentals] fetched %s: PE=%.1f, ROE=%.1f%%",
                    symbol, metrics.pe_ratio, metrics.roe)
        return _fundamentals_result(metrics, as_of=reference_date)
    except Exception as exc:
        logger.warning("[fundamentals] fetch failed for %s: %s", symbol, exc)
        return ProviderResult(
            status="source_unavailable", error="fundamentals_fetch_failed",
        )


def _fundamentals_result(
    metrics: FundamentalMetrics, *, as_of: date,
) -> ProviderResult[FundamentalMetrics]:
    # Annual reports plus a conservative publication lag remain valid for 550 days.
    status, error = freshness_status(
        metrics.report_date, as_of=as_of, max_age_days=550,
    )
    return ProviderResult(
        status=status,
        data=metrics,
        observed_at=metrics.report_date,
        error=error,
    )
