"""Research data providers: news, fundamentals, and macro indicators."""

from .base import ProviderResult
from .fundamentals import (
    FundamentalMetrics,
    fetch_fundamentals,
    fetch_fundamentals_detailed,
)
from .macro import (
    MacroIndicators,
    fetch_macro_indicators,
    fetch_macro_indicators_detailed,
)
from .news import NewsItem, fetch_recent_news, fetch_recent_news_detailed

__all__ = [
    "FundamentalMetrics",
    "MacroIndicators",
    "NewsItem",
    "ProviderResult",
    "fetch_fundamentals",
    "fetch_fundamentals_detailed",
    "fetch_macro_indicators",
    "fetch_macro_indicators_detailed",
    "fetch_recent_news",
    "fetch_recent_news_detailed",
]
