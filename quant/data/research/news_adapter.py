"""
News Provider Adapter
Integrates TradingAgents-CN news collectors (东方财富、财联社、实时聚合器)
into the existing quant/data/research provider architecture.
"""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import pandas as pd

# Ensure TradingAgents-CN is on path
TA_ROOT = str(Path(__file__).resolve().parents[3] / "TradingAgents-CN-main")
if TA_ROOT not in sys.path:
    sys.path.insert(0, TA_ROOT)

from quant.data.research.base import (  # noqa: E402
    ProviderResult,
    freshness_status,
    parse_observed_date,
    records_from_payload,
)
from quant.data.research.news import NewsItem, _normalize_news  # noqa: E402

logger = logging.getLogger(__name__)

_CACHE: dict[str, tuple[float, list]] = {}
_CACHE_TTL_SEC = 1800  # 30 min for real-time news


@dataclass(frozen=True)
class EnrichedNewsItem(NewsItem):
    """Extended NewsItem with urgency, relevance, and full content."""

    content: str = ""
    urgency: Literal["high", "medium", "low"] = "low"
    relevance_score: float = 0.0


def _cache_key(symbol: str, hours_back: int, source: str) -> str:
    return f"news:{source}:{symbol}:{hours_back}h"


def _is_cache_valid(key: str) -> bool:
    entry = _CACHE.get(key)
    if entry is None:
        return False
    ts, _ = entry
    return (time.time() - ts) < _CACHE_TTL_SEC


def _news_result(
    items: list[EnrichedNewsItem],
    *,
    hours_back: int,
    as_of: date,
    source: str,
) -> ProviderResult[list[EnrichedNewsItem]]:
    if not items:
        return ProviderResult(status="empty", data=[])

    dated = [
        (parsed, item)
        for item in items
        if (parsed := parse_observed_date(item.published_at)) is not None
    ]
    observed_at = ""
    if dated:
        observed_at = max(dated, key=lambda pair: pair[0])[0].isoformat()
    status, error = freshness_status(
        observed_at,
        as_of=as_of,
        max_age_days=max(1, hours_back // 24 + 1),
    )
    return ProviderResult(
        status=status,
        data=list(items),
        observed_at=observed_at,
        error=error,
        metadata={"source": source, "hours_back": str(hours_back)},
    )


def _assess_urgency(title: str, content: str) -> Literal["high", "medium", "low"]:
    """Assess news urgency based on keywords."""
    text = (title + " " + content).lower()
    high_keywords = [
        "紧急",
        "突发",
        "停牌",
        "重大",
        "收购",
        "并购",
        "重组",
        "破产",
        "退市",
        "涨停",
        "跌停",
    ]
    medium_keywords = [
        "财报",
        "业绩",
        "分红",
        "增发",
        "减持",
        "增持",
        "合同",
        "中标",
        "政策",
        "监管",
    ]
    if any(k in text for k in high_keywords):
        return "high"
    if any(k in text for k in medium_keywords):
        return "medium"
    return "low"


def _calc_relevance(title: str, content: str, symbol: str) -> float:
    """Calculate relevance score (0-1) for the given symbol."""
    text = (title + " " + content).lower()
    symbol_clean = symbol.replace(".SH", "").replace(".SZ", "").replace(".SS", "")
    score = 0.0
    if symbol_clean in text:
        score += 0.5
    if symbol_clean[:4] in text:  # partial match
        score += 0.2
    # Industry keywords boost
    industry_terms = ["行业", "板块", "概念", "龙头", "龙头股"]
    if any(t in text for t in industry_terms):
        score += 0.1
    return min(score, 1.0)


# ── Source 1: 东方财富 (via AKShare) ────────────────────────────────────────


def _fetch_eastmoney_sync(symbol: str, limit: int = 20) -> pd.DataFrame | None:
    """Synchronous fetch using AKShare's stock_news_em."""
    try:
        import akshare as ak

        symbol_6 = symbol.zfill(6)
        df = ak.stock_news_em(symbol=symbol_6)
        return df.head(limit) if df is not None and not df.empty else None
    except Exception as e:
        logger.warning("[news_adapter] EastMoney fetch failed: %s", e)
        return None


async def _fetch_eastmoney_async(symbol: str, limit: int = 20) -> pd.DataFrame | None:
    """Async wrapper for EastMoney."""
    import asyncio

    return await asyncio.to_thread(_fetch_eastmoney_sync, symbol, limit)


# ── Source 2: 财联社 (via direct API) ────────────────────────────────────────


async def _fetch_cls_async(
    symbol: str, hours_back: int = 6, limit: int = 20
) -> list[EnrichedNewsItem]:
    """Fetch from 财联社 RSS/API."""
    try:
        import aiohttp

        symbol_6 = symbol.zfill(6)
        url = "https://www.cls.cn/api/sw"
        params = {
            "app": "CailianpressWeb",
            "os": "web",
            "sv": "7.7.5",
            "keywords": symbol_6,
        }
        timeout = aiohttp.ClientTimeout(total=10)
        async with (
            aiohttp.ClientSession(timeout=timeout) as session,
            session.get(url, params=params) as resp,
        ):
            if resp.status != 200:
                return []
            data = await resp.json()

        items = []
        cutoff = datetime.now() - timedelta(hours=hours_back)
        for article in data.get("data", {}).get("telegram", {}).get("data", []):
            pub_time = datetime.fromtimestamp(article.get("time", 0))
            if pub_time < cutoff:
                continue
            title = article.get("title", "")
            content = article.get("descr", "")
            items.append(
                EnrichedNewsItem(
                    title=title,
                    content=content,
                    source="财联社",
                    published_at=pub_time.isoformat(),
                    url=article.get("url", ""),
                    urgency=_assess_urgency(title, content),
                    relevance_score=_calc_relevance(title, content, symbol),
                )
            )
        return items[:limit]
    except Exception as e:
        logger.warning("[news_adapter] CLS fetch failed: %s", e)
        return []


# ── Source 3: 实时聚合器 (FinnHub + Alpha Vantage + NewsAPI + 中文源) ─────────


async def _fetch_realtime_aggregator_async(
    symbol: str, hours_back: int = 6, limit: int = 20
) -> list[EnrichedNewsItem]:
    """Use TradingAgents-CN's RealtimeNewsAggregator."""
    try:
        from tradingagents.dataflows.news.realtime_news import RealtimeNewsAggregator

        aggregator = RealtimeNewsAggregator()
        # Run sync method in thread pool
        import asyncio

        news_items = await asyncio.to_thread(
            aggregator.get_realtime_stock_news, symbol, hours_back, limit
        )
        enriched = [
            EnrichedNewsItem(
                title=item.title,
                content=item.content,
                source=item.source,
                published_at=item.publish_time.isoformat(),
                url=item.url,
                urgency=item.urgency,
                relevance_score=item.relevance_score,
            )
            for item in news_items
        ]
        result = enriched
    except Exception as e:
        logger.warning("[news_adapter] Realtime aggregator failed: %s", e)
        return []
    return result


# ── Unified Public API ──────────────────────────────────────────────────────


def _merge_source_results(
    results: list[Any], sources: list[str], symbol: str
) -> list[EnrichedNewsItem]:
    all_items: list[EnrichedNewsItem] = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            logger.warning("[news_adapter] Source %s failed: %s", sources[i], result)
            continue
        if isinstance(result, pd.DataFrame):
            for raw in records_from_payload(result):
                base = _normalize_news(raw)
                all_items.append(
                    EnrichedNewsItem(
                        title=base.title,
                        content=raw.get("新闻内容", raw.get("content", "")),
                        source=base.source or "东方财富",
                        published_at=base.published_at,
                        url=base.url,
                        urgency=_assess_urgency(base.title, raw.get("新闻内容", "")),
                        relevance_score=_calc_relevance(
                            base.title, raw.get("新闻内容", ""), symbol
                        ),
                    )
                )
        elif isinstance(result, list):
            all_items.extend(result)
    return all_items


def _dedupe_news_items(
    items: list[EnrichedNewsItem], limit: int
) -> list[EnrichedNewsItem]:
    seen = set()
    unique_items = []
    for item in items:
        title_hash = hash(item.title.strip()[:50].lower())
        if title_hash not in seen:
            seen.add(title_hash)
            unique_items.append(item)
    unique_items.sort(
        key=lambda x: (x.relevance_score, x.published_at),
        reverse=True,
    )
    return unique_items[:limit]


async def fetch_news_multi_source(
    symbol: str,
    hours_back: int = 6,
    limit: int = 20,
    *,
    sources: list[Literal["eastmoney", "cls", "realtime"]] | None = None,
    as_of: date | None = None,
    fetcher: Callable[[str], Any] | None = None,  # for testing
) -> ProviderResult[list[EnrichedNewsItem]]:
    """
    Fetch news from multiple sources, merge, deduplicate, and return unified result.

    Args:
        symbol: Stock code (e.g., "600519" or "600519.SH").
        hours_back: Look-back window in hours.
        limit: Max items per source.
        sources: Which sources to use. Default: all three.
        as_of: Reference date for freshness check.
        fetcher: Test injection (overrides all sources).

    Returns:
        ProviderResult with merged, deduplicated, sorted EnrichedNewsItem list.
    """
    reference_date = as_of or date.today()
    sources = sources or ["eastmoney", "cls", "realtime"]

    # Test injection
    if fetcher is not None:
        raw_list = records_from_payload(fetcher(symbol))
        items = [_normalize_news(raw) for raw in raw_list]
        items.sort(key=lambda n: n.published_at, reverse=True)
        return _news_result(
            items, hours_back=hours_back, as_of=reference_date, source="test"
        )

    # Check cache
    cache_key = _cache_key(symbol, hours_back, "+".join(sources))
    if _is_cache_valid(cache_key):
        _, cached = _CACHE[cache_key]
        return _news_result(
            cached,
            hours_back=hours_back,
            as_of=reference_date,
            source="+".join(sources),
        )

    # Parallel fetch from all sources
    import asyncio

    tasks = []
    if "eastmoney" in sources:
        tasks.append(_fetch_eastmoney_async(symbol, limit))
    if "cls" in sources:
        tasks.append(_fetch_cls_async(symbol, hours_back, limit))
    if "realtime" in sources:
        tasks.append(_fetch_realtime_aggregator_async(symbol, hours_back, limit))

    results = await asyncio.gather(*tasks, return_exceptions=True)

    all_items = _merge_source_results(results, sources, symbol)
    unique_items = _dedupe_news_items(all_items, limit)

    # Cache
    _CACHE[cache_key] = (time.time(), unique_items)

    logger.info(
        "[news_adapter] Fetched %d unique items for %s from %s",
        len(unique_items),
        symbol,
        sources,
    )
    return _news_result(
        unique_items,
        hours_back=hours_back,
        as_of=reference_date,
        source="+".join(sources),
    )


# Sync wrapper for backward compatibility
def fetch_recent_news_enriched(
    symbol: str,
    hours_back: int = 6,
    limit: int = 20,
    *,
    sources: list[Literal["eastmoney", "cls", "realtime"]] | None = None,
) -> list[EnrichedNewsItem]:
    """Synchronous wrapper returning just the data list."""
    import asyncio

    result = asyncio.run(
        fetch_news_multi_source(
            symbol, hours_back=hours_back, limit=limit, sources=sources
        )
    )
    return list(result.data or [])


# For testing: clear cache
def _clear_cache() -> None:
    _CACHE.clear()
