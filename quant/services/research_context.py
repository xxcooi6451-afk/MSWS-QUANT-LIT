"""装配多角色研究上下文，并隔离不可用或过期证据。"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, is_dataclass
from datetime import date, timedelta
from typing import Any

from quant.agent.case import build_research_case
from quant.agent.roles.base import ResearchContext
from quant.data.research import (
    fetch_fundamentals_detailed,
    fetch_macro_indicators_detailed,
    fetch_recent_news_detailed,
)
from quant.data.research.base import (
    ProviderResult,
    ProviderStatus,
    freshness_status,
)

logger = logging.getLogger(__name__)

ProviderCall = Callable[..., Any]
_MAX_AGE_DAYS = {
    "bars": 10,
    "news": 30,
    "fundamentals": 550,
    "macro": 100,
    "factors": 10,
}


def _compute_factor_values(
    bars: list[dict[str, Any]], symbol: str,
) -> ProviderResult[dict[str, float]]:
    """复用因子库计算最新截面值，不使用随机因子 Provider。"""
    from quant.ump.factor_features import compute_factor_series

    series = compute_factor_series(
        bars, ("mom_20", "rsi_14", "vol_20"), symbol=symbol,
    )
    values: dict[str, float] = {}
    for name, items in series.items():
        if not items:
            continue
        value = float(items[-1])
        if math.isfinite(value):
            values[name] = value
    observed_at = str(bars[-1].get("date", "")) if bars else ""
    return ProviderResult(
        status="ok" if values else "empty",
        data=values,
        observed_at=observed_at,
    )


@dataclass(frozen=True)
class ResearchProviders:
    """研究依赖入口；生产默认调用真实 Provider，测试可显式注入。"""

    bars: ProviderCall
    news: ProviderCall = fetch_recent_news_detailed
    fundamentals: ProviderCall = fetch_fundamentals_detailed
    macro: ProviderCall = fetch_macro_indicators_detailed
    factors: ProviderCall = _compute_factor_values


def _invoke(
    name: str, provider: ProviderCall, *args: Any,
) -> ProviderResult[Any]:
    try:
        result = provider(*args)
    except Exception as exc:
        logger.warning("[research-context] %s provider failed: %s", name, exc)
        return ProviderResult(
            status="source_unavailable", error=f"{name}_fetch_failed",
        )
    if isinstance(result, ProviderResult):
        return result
    status: ProviderStatus = "ok" if result else "empty"
    return ProviderResult(status=status, data=result)


def _observed_at(name: str, data: Any) -> str:
    if data is None:
        return ""
    if is_dataclass(data) and not isinstance(data, type):
        data = asdict(data)
    if name == "bars" and data:
        return str(data[-1].get("date", data[-1].get("datetime", "")))
    if name == "news" and data:
        dates = [str(item.get("published_at", "")) for item in data]
        return max(dates, default="")
    if name == "fundamentals":
        return str(data.get("report_date", ""))
    if name == "macro":
        return str(data.get("date", ""))
    return ""


def _prepare(
    name: str, result: ProviderResult[Any], *, as_of: date,
) -> ProviderResult[Any]:
    if result.status in ("empty", "source_unavailable"):
        return result
    if not result.data:
        return ProviderResult(status="empty", data=result.data)

    observed_at = result.observed_at or _observed_at(name, result.data)
    if result.status == "stale":
        return ProviderResult(
            status="stale",
            observed_at=observed_at,
            error=result.error or "observation_expired",
        )
    status, error = freshness_status(
        observed_at, as_of=as_of, max_age_days=_MAX_AGE_DAYS[name],
    )
    return ProviderResult(
        status=status,
        data=result.data,
        observed_at=observed_at,
        error=error or result.error,
    )


def _payload(data: Any) -> Any:
    if is_dataclass(data) and not isinstance(data, type):
        return asdict(data)
    if isinstance(data, (list, tuple)):
        return [_payload(item) for item in data]
    if isinstance(data, dict):
        return dict(data)
    return data


def _usable_payload(result: ProviderResult[Any]) -> Any:
    return _payload(result.data) if result.status == "ok" else None


def build_research_context(
    symbol: str,
    *,
    providers: ResearchProviders,
    as_of: date | None = None,
    theme_ctx: dict[str, Any] | None = None,
) -> ResearchContext:
    """获取全部研究输入；非新鲜证据仅保留质量状态，不暴露载荷。"""
    reference_date = as_of or date.today()
    start = reference_date - timedelta(days=365)
    theme_ctx = dict(theme_ctx or {})

    bars = _prepare(
        "bars",
        _invoke(
            "bars", providers.bars,
            symbol, start.isoformat(), reference_date.isoformat(),
        ),
        as_of=reference_date,
    )
    news = _prepare(
        "news", _invoke("news", providers.news, symbol), as_of=reference_date,
    )
    fundamentals = _prepare(
        "fundamentals",
        _invoke("fundamentals", providers.fundamentals, symbol),
        as_of=reference_date,
    )
    macro = _prepare(
        "macro", _invoke("macro", providers.macro), as_of=reference_date,
    )

    bar_payload = _usable_payload(bars) or []
    news_payload = _usable_payload(news) or []
    fund_payload = _usable_payload(fundamentals) or {}
    if bars.status == "ok":
        factors = _prepare(
            "factors",
            _invoke("factors", providers.factors, bar_payload, symbol),
            as_of=reference_date,
        )
    else:
        factors = ProviderResult(
            status=bars.status,
            observed_at=bars.observed_at,
            error="factor_source_bars_unusable",
        )

    results = {
        "bars": bars,
        "news": news,
        "fundamentals": fundamentals,
        "macro": macro,
        "factors": factors,
    }
    case = build_research_case(
        symbol,
        theme_ctx=theme_ctx,
        bars=bar_payload,
        news=news_payload,
        fundamentals=fund_payload,
    )
    return ResearchContext(
        symbol=symbol,
        bars=bar_payload,
        news=news_payload,
        fundamentals=fund_payload,
        macro=_usable_payload(macro) or {},
        factor_values=_usable_payload(factors) or {},
        data_quality={
            name: result.metadata() for name, result in results.items()
        },
        theme_ctx=theme_ctx,
        case=case.to_dict(),
    )


__all__ = ["ResearchProviders", "build_research_context"]
