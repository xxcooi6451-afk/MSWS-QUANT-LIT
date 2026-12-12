"""Macro indicators provider for the research engine."""
from __future__ import annotations

import logging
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

_CACHE: dict[str, tuple[float, MacroIndicators]] = {}
_CACHE_TTL_SEC = 3600


@dataclass(frozen=True)
class MacroIndicators:
    """Key macro indicators for the A-share market context."""

    cpi_yoy: float | None
    pmi: float | None
    lpr_1y: float | None
    usd_cny: float | None
    date: str


def _clear_cache() -> None:
    """Test helper."""
    _CACHE.clear()


def _safe_float(value: Any, default: float | None = None) -> float | None:
    try:
        return float(value) if value not in (None, "--", "") else default
    except (ValueError, TypeError):
        return default


def _latest_value(
    rows: list[dict[str, Any]],
    value_col: str | tuple[str, ...],
    date_col: str | tuple[str, ...] = ("月份", "TRADE_DATE", "日期", "date"),
) -> tuple[float | None, str]:
    """按解析后的观测日期取最新值，兼容不同上游排序和列名。"""
    if not rows:
        return None, ""
    date_columns = (date_col,) if isinstance(date_col, str) else date_col
    value_columns = (value_col,) if isinstance(value_col, str) else value_col

    def row_metadata(
        item: tuple[int, dict[str, Any]],
    ) -> tuple[date, int]:
        index, row = item
        observed_at = next(
            (str(row[name]) for name in date_columns if name in row), "",
        )
        observed = parse_observed_date(observed_at)
        return observed or date.min, index

    _, row = max(enumerate(rows), key=row_metadata)
    raw_observed_at = next(
        (str(row[name]) for name in date_columns if name in row), "",
    )
    observed = parse_observed_date(raw_observed_at)
    raw_value = next(
        (row[name] for name in value_columns if name in row), None,
    )
    observed_at = observed.isoformat() if observed else raw_observed_at
    return _safe_float(raw_value), observed_at


def _try_fetch(
    fetcher: Callable[..., Any] | None,
    value_col: str | tuple[str, ...],
               label: str) -> tuple[float | None, str, str]:
    """Safely invoke a fetcher and extract the latest value."""
    if fetcher is None:
        return None, "", "source_unavailable"
    try:
        rows = records_from_payload(fetcher())
        if not rows:
            return None, "", "empty"
        value, observed_at = _latest_value(rows, value_col)
        if value is None:
            return None, observed_at, "empty"
    except Exception as exc:
        logger.warning("[macro] %s fetch failed: %s", label, exc)
        return None, "", "source_unavailable"
    else:
        return value, observed_at, ""


def fetch_macro_indicators(
    *,
    cpi_fetcher: Callable[..., Any] | None = None,
    pmi_fetcher: Callable[..., Any] | None = None,
    lpr_fetcher: Callable[..., Any] | None = None,
    fx_fetcher: Callable[..., Any] | None = None,
) -> MacroIndicators | None:
    """Fetch latest macro indicators (CPI, PMI, LPR, USD/CNY).

    All fetchers are injectable for testing. Returns None if all fail.
    """
    return fetch_macro_indicators_detailed(
        cpi_fetcher=cpi_fetcher,
        pmi_fetcher=pmi_fetcher,
        lpr_fetcher=lpr_fetcher,
        fx_fetcher=fx_fetcher,
    ).data


def fetch_macro_indicators_detailed(
    *,
    cpi_fetcher: Callable[..., Any] | None = None,
    pmi_fetcher: Callable[..., Any] | None = None,
    lpr_fetcher: Callable[..., Any] | None = None,
    fx_fetcher: Callable[..., Any] | None = None,
    as_of: date | None = None,
) -> ProviderResult[MacroIndicators]:
    """Fetch macro indicators without turning missing values into zero."""
    reference_date = as_of or date.today()
    use_cache = not any(
        fetcher is not None
        for fetcher in (cpi_fetcher, pmi_fetcher, lpr_fetcher, fx_fetcher)
    )
    cache_key = "macro:latest"
    cached = _CACHE.get(cache_key) if use_cache else None
    if cached and (time.time() - cached[0]) < _CACHE_TTL_SEC:
        return _macro_result(cached[1], as_of=reference_date)

    if cpi_fetcher is None or pmi_fetcher is None or lpr_fetcher is None:
        try:
            import akshare as ak
            if cpi_fetcher is None:
                cpi_fetcher = ak.macro_china_cpi
            if pmi_fetcher is None:
                pmi_fetcher = ak.macro_china_pmi
            if lpr_fetcher is None:
                # akshare>=1.20.48: macro_china_lpr → interest_rate_lpr_em
                lpr_fetcher = getattr(
                    ak, "interest_rate_lpr_em", None
                ) or getattr(ak, "macro_china_lpr", None)
        except ImportError:
            logger.warning("[macro] akshare not installed")
            return ProviderResult(
                status="source_unavailable", error="akshare_unavailable",
            )

    cpi, cpi_date, cpi_error = _try_fetch(
        cpi_fetcher, ("同比增长", "全国-同比增长"), "CPI",
    )
    pmi, pmi_date, pmi_error = _try_fetch(
        pmi_fetcher, ("制造业-Large", "制造业-指数"), "PMI",
    )
    lpr, lpr_date, lpr_error = _try_fetch(
        lpr_fetcher,
        ("1年期LPR", "1年(LPR)", "LPR1Y"),
        "LPR",
    )

    usd_cny = None
    try:
        if fx_fetcher:
            usd_cny = _safe_float(fx_fetcher())
    except Exception as exc:
        logger.warning("[macro] FX fetch failed: %s", exc)

    errors = [cpi_error, pmi_error, lpr_error]
    latest_date = max(
        [cpi_date, pmi_date, lpr_date],
        key=lambda value: parse_observed_date(value) or date.min,
        default="",
    )
    result = MacroIndicators(
        cpi_yoy=cpi,
        pmi=pmi,
        lpr_1y=lpr,
        usd_cny=usd_cny,
        date=latest_date,
    )

    if "source_unavailable" in errors:
        return ProviderResult(
            status="source_unavailable",
            data=result if any(v is not None for v in (cpi, pmi, lpr)) else None,
            observed_at=latest_date,
            error="macro_fetch_failed",
        )
    if "empty" in errors:
        return ProviderResult(
            status="empty",
            data=result if any(v is not None for v in (cpi, pmi, lpr)) else None,
            observed_at=latest_date,
            error="macro_indicator_empty",
        )

    if use_cache:
        _CACHE[cache_key] = (time.time(), result)
    return _macro_result(result, as_of=reference_date)


def _macro_result(
    result: MacroIndicators, *, as_of: date,
) -> ProviderResult[MacroIndicators]:
    # CPI, PMI, and LPR are monthly; allow a conservative publication lag.
    status, error = freshness_status(
        result.date, as_of=as_of, max_age_days=100,
    )
    return ProviderResult(
        status=status,
        data=result,
        observed_at=result.date,
        error=error,
    )
