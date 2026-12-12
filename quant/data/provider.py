"""Compatibility facade for the split provider package.

The public import path ``quant.data.provider`` remains stable. Implementation
modules live in :mod:`quant.data.providers`.
"""
from __future__ import annotations

import sys as _sys
import time as time  # re-exported: providers/base throttle resolves this facade clock
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[2]
_sys.path.insert(0, str(_ROOT))


from ._envfile import load_env_file as _load_env_file
from .providers import (
    AKShareProvider as AkshareProvider,
)
from .providers import (
    LocalCacheProvider,
    NetEaseProvider,
    SinaProvider,
)
from .providers import _core as _core  # noqa: E402
from .providers.base import (
    DataProvider,
    ProviderRequest,
    ProviderResult,
)
from .providers.cached import CachedProvider, create_provider
from .providers.calendar import (
    ALL_HOLIDAYS,
    HARD_CODED_HOLIDAYS_2024,
    HARD_CODED_HOLIDAYS_2025,
    HARD_CODED_HOLIDAYS_2026,
    _detect_market,
    _strip_market_prefix,
    filter_trading_days,
    is_trading_day,
)
from .providers.csv import CsvProvider
from .providers.feed import (
    DataFeed,
    FeedConfig,
    FetchResult,
    fetch_klines,
    get_default_feed,
)
from .providers.rds import RdsProvider, build_rds_providers, default_rds_instances
from .providers.tencent import TencentProvider
from .providers.tushare import TuShareProvider as TushareProvider

_load_env_file()
DEFAULT_RDS_INSTANCES = default_rds_instances()

_INTRA_PERIOD = {"1m": "m1", "5m": "m5", "15m": "m15", "30m": "m30",
                 "60m": "m60"}


def _tencent_intraday_klines(code, start, end, period="1d"):
    """Fetch intraday K-lines from Tencent with the symbol URL-encoded.

    SEC-L-04: the symbol is embedded in a query parameter, so it must be
    ``quote``-encoded to prevent injection of extra query parameters.
    Exposed at module level for the security contract test.
    """
    import json as _json
    from urllib.parse import quote
    from urllib.request import Request

    freq = _INTRA_PERIOD.get(period)
    if freq is None:
        raise ValueError(f"unsupported intraday period: {period!r}")

    symbol = str(code)
    url = ("https://web.ifzq.gtimg.cn/appstock/app/kline/mkline"
           f"?param={quote(symbol, safe='')},{freq},,640")
    request = Request(url, headers={
        "User-Agent": "Mozilla/5.0",
        "Referer": "https://gu.qq.com/",
    })

    with _core.urlopen(request, timeout=25) as resp:
        raw = resp.read()
    payload = _json.loads(raw.decode("utf-8", errors="replace"))

    rows = (payload.get("data", {}).get(symbol, {}) or {}).get(freq) or []
    lo, hi = str(start)[:10], str(end)[:10]
    bars = []
    for row in rows:
        try:
            stamp = str(row[0])
            dt = (f"{stamp[0:4]}-{stamp[4:6]}-{stamp[6:8]} "
                  f"{stamp[8:10]}:{stamp[10:12]}")
            if not (lo <= dt[:10] <= hi):
                continue
            bars.append({
                "date": dt[:10], "datetime": dt,
                "open": float(row[1]), "close": float(row[2]),
                "high": float(row[3]), "low": float(row[4]),
                "volume": float(row[5]),
            })
        except (IndexError, ValueError, TypeError):
            continue
    bars.sort(key=lambda item: item["datetime"])
    return bars


__all__ = [
    "AkshareProvider",
    "LocalCacheProvider",
    "NetEaseProvider",
    "SinaProvider",
    "ALL_HOLIDAYS",
    "CachedProvider",
    "CsvProvider",
    "DataFeed",
    "DataProvider",
    "DEFAULT_RDS_INSTANCES",
    "FeedConfig",
    "FetchResult",
    "HARD_CODED_HOLIDAYS_2024",
    "HARD_CODED_HOLIDAYS_2025",
    "HARD_CODED_HOLIDAYS_2026",
    "ProviderRequest",
    "ProviderResult",
    "RdsProvider",
    "TencentProvider",
    "TushareProvider",
    "build_rds_providers",
    "create_provider",
    "fetch_klines",
    "filter_trading_days",
    "get_default_feed",
    "is_trading_day",
    "_detect_market",
    "_strip_market_prefix",
    "_tencent_intraday_klines",
    "_core",
]
