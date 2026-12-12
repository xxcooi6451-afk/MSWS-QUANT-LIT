"""News data provider for the research engine.

Fetches recent stock news via East Money / akshare, caches results, and
produces structured ``NewsItem`` records with sentiment placeholders
(actual sentiment scoring is delegated to the NewsAnalyst role).
"""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.parse
import urllib.request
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

_CACHE: dict[str, tuple[float, list[NewsItem]]] = {}
_CACHE_TTL_SEC = 3600  # 1 hour


@dataclass(frozen=True)
class NewsItem:
    """One news headline relevant to a symbol."""

    title: str
    source: str
    published_at: str
    url: str = ""
    sentiment: float = 0.0  # populated by NewsAnalyst, not the provider


def _cache_key(symbol: str, days: int) -> str:
    return f"news:{symbol}:{days}"


def _is_cache_valid(key: str) -> bool:
    entry = _CACHE.get(key)
    if entry is None:
        return False
    ts, _ = entry
    return (time.time() - ts) < _CACHE_TTL_SEC


def _clear_cache() -> None:
    """Test helper: clear the module-level cache."""
    _CACHE.clear()


def _normalize_news(raw: dict[str, Any]) -> NewsItem:
    """Convert an akshare / East Money news dict to a frozen NewsItem."""
    title = str(raw.get("新闻标题", raw.get("title", "")))
    title = re.sub(r"</?em>", "", title).replace("\u3000", "").strip()
    code = str(raw.get("code", "") or "")
    url = str(raw.get("新闻链接", raw.get("url", "")) or "")
    if not url and code:
        url = f"http://finance.eastmoney.com/a/{code}.html"
    return NewsItem(
        title=title,
        source=str(raw.get("文章来源", raw.get("mediaName", raw.get("source", "")))),
        published_at=str(
            raw.get("发布时间", raw.get("date", raw.get("published_at", "")))
        ),
        url=url,
    )


def _stock_news_eastmoney(symbol: str, *, page_size: int = 10) -> list[dict[str, Any]]:
    """East Money JSONP 新闻（绕开 akshare 1.20+ 对 \\u3000 的 Arrow 正则崩溃）。"""
    url = "https://search-api-web.eastmoney.com/search/jsonp"
    cb = "jQuery3510_vibe"
    inner = {
        "uid": "",
        "keyword": symbol,
        "type": ["cmsArticleWebOld"],
        "client": "web",
        "clientType": "web",
        "clientVersion": "curr",
        "param": {
            "cmsArticleWebOld": {
                "searchScope": "default",
                "sort": "default",
                "pageIndex": 1,
                "pageSize": int(page_size),
                "preTag": "",
                "postTag": "",
            }
        },
    }
    qs = urllib.parse.urlencode(
        {
            "cb": cb,
            "param": json.dumps(inner, ensure_ascii=False),
            "_": "1",
        }
    )
    req = urllib.request.Request(
        f"{url}?{qs}",
        headers={
            "User-Agent": "Mozilla/5.0",
            "Referer": f"https://so.eastmoney.com/news/s?keyword={symbol}",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as resp:  # nosec B310
        text = resp.read().decode("utf-8", "ignore")
    # 去掉 JSONP 回调包装。
    payload_text = text.strip()
    if payload_text.startswith(cb):
        payload_text = payload_text[len(cb) + 1 :]
        if payload_text.endswith(");"):
            payload_text = payload_text[:-2]
        elif payload_text.endswith(")"):
            payload_text = payload_text[:-1]
    payload = json.loads(payload_text)
    articles = ((payload.get("result") or {}).get("cmsArticleWebOld")) or []
    out: list[dict[str, Any]] = []
    for item in articles:
        if not isinstance(item, dict):
            continue
        out.append(
            {
                "新闻标题": item.get("title", ""),
                "文章来源": item.get("mediaName", ""),
                "发布时间": item.get("date", ""),
                "新闻链接": (
                    f"http://finance.eastmoney.com/a/{item.get('code', '')}.html"
                    if item.get("code")
                    else ""
                ),
                "code": item.get("code", ""),
            }
        )
    return out


def _default_news_fetcher(symbol: str) -> list[dict[str, Any]]:
    """优先 akshare；遇 Arrow 正则崩溃时回退东财 JSONP。"""
    try:
        import akshare as ak

        return records_from_payload(ak.stock_news_em(symbol=symbol))
    except ImportError:
        logger.warning("[news] akshare not installed; using eastmoney JSONP")
        return _stock_news_eastmoney(symbol)
    except Exception as exc:
        logger.warning(
            "[news] akshare.stock_news_em failed (%s); fallback eastmoney", exc
        )
        return _stock_news_eastmoney(symbol)


def fetch_recent_news(
    symbol: str,
    days: int = 30,
    *,
    fetcher: Callable[[str], Any] | None = None,
) -> list[NewsItem]:
    """Fetch recent news headlines for a symbol.

    Args:
        symbol: Stock code (e.g., "600519").
        days: Number of days to look back (informational; provider may return fewer).
        fetcher: Optional injection point for testing; defaults to akshare.

    Returns:
        List of NewsItem records, newest first. Empty list on failure.
    """
    result = fetch_recent_news_detailed(
        symbol,
        days=days,
        fetcher=fetcher,
    )
    return list(result.data or [])


def fetch_recent_news_detailed(
    symbol: str,
    days: int = 30,
    *,
    fetcher: Callable[[str], Any] | None = None,
    as_of: date | None = None,
) -> ProviderResult[list[NewsItem]]:
    """Fetch news while preserving failure, empty, and stale states."""
    reference_date = as_of or date.today()
    key = _cache_key(symbol, days)
    if _is_cache_valid(key):
        _, cached = _CACHE[key]
        return _news_result(cached, days=days, as_of=reference_date)

    if fetcher is None:
        fetcher = _default_news_fetcher

    try:
        raw_list = records_from_payload(fetcher(symbol))
        items = [_normalize_news(raw) for raw in raw_list if raw]
        items = [item for item in items if item.title]
        items.sort(key=lambda n: n.published_at, reverse=True)
        _CACHE[key] = (time.time(), items)
        logger.info("[news] fetched %d items for %s", len(items), symbol)
        return _news_result(items, days=days, as_of=reference_date)
    except Exception as exc:
        logger.warning("[news] fetch failed for %s: %s", symbol, exc)
        return ProviderResult(
            status="source_unavailable",
            error="news_fetch_failed",
        )


def _news_result(
    items: list[NewsItem],
    *,
    days: int,
    as_of: date,
) -> ProviderResult[list[NewsItem]]:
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
        max_age_days=max(1, days),
    )
    return ProviderResult(
        status=status,
        data=list(items),
        observed_at=observed_at,
        error=error,
    )
