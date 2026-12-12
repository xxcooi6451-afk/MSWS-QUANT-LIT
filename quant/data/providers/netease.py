"""NetEase Finance Provider (网易财经).

Free, no API key required.
Supports: A-share, HK, US stocks, indices, funds
"""
from __future__ import annotations

from typing import Any

import pandas as pd
import requests

from . import (
    AdjustType,
    Bar,
    DataFrequency,
    DataProvider,
    FundamentalData,
    MarketData,
)


class NetEaseProvider(DataProvider):
    """NetEase Finance data provider."""

    name = "netease"
    supports_incremental = False
    rate_limit = 10.0

    BASE_URL = "http://api.money.126.net/data/feed"
    HISTORY_URL = "http://quotes.money.126.net/service/chddata.html"

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Referer": "http://quotes.money.126.net/",
        })
        self._connected = False

    def connect(self, config: dict[str, Any] | None = None) -> bool:
        del config
        self._connected = True
        return True

    def disconnect(self) -> None:
        self.session.close()
        self._connected = False

    def _format_symbol(self, symbol: str) -> str:
        """Format symbol for NetEase API (0=SH, 1=SZ, 2=HK, 3=US).

        需要覆盖三种输入形态：

        * ``.SH`` / ``.SZ`` / ``.HK`` / ``.US`` 后缀 → 数字前缀；
        * ``sh600519`` / ``sz000001`` 字母前缀 → 数字前缀；
        * 裸 6 位码 → 先交给 ``_core.norm_code`` 判市场，再映射。

        原实现只做了第一段。而 ``registry.fetch`` 会把代码标准化成
        ``sh600519`` 形式（见 ``quant.data.contract.normalize_symbol``），
        所以经由 registry 取数时网易这一路必然拿到非法 code。
        """
        raw = str(symbol or "").strip()
        upper = raw.upper()
        for suffix, prefix in ((".SH", "0"), (".SZ", "1"),
                               (".HK", "2"), (".US", "3")):
            if upper.endswith(suffix):
                return prefix + raw[: -len(suffix)]

        prefix_map = {"sh": "0", "sz": "1", "hk": "2", "us": "3"}
        head = raw[:2].lower()
        if len(raw) > 2 and head in prefix_map:
            return prefix_map[head] + raw[2:]

        from . import _core
        norm = getattr(_core, "norm_code", None)
        if callable(norm):
            try:
                normalized = str(norm(raw))
            except Exception:
                return raw
            head = normalized[:2].lower()
            if len(normalized) > 2 and head in prefix_map:
                return prefix_map[head] + normalized[2:]
        return raw

    def _fetch_and_parse(self, netease_symbol: str, start: str, end: str) -> pd.DataFrame | None:
        """Fetch and parse data for a single symbol."""
        params = {
            "code": netease_symbol,
            "start": start,
            "end": end,
            "fields": "TCLOSE;HIGH;LOW;TOPEN;LCLOSE;CHG;PCHG;TURNOVER;VOTURNOVER;VATURNOVER;TCAP;MCAP",
        }

        response = self.session.get(self.HISTORY_URL, params=params, timeout=10)
        if response.status_code != 200:
            return None

        content = response.content.decode("gbk")
        lines = content.strip().split("\n")
        if len(lines) < 2:
            return None

        import csv
        from io import StringIO
        reader = csv.reader(StringIO(response.content.decode("gbk")))
        rows = list(reader)
        if len(rows) < 2:
            return None

        headers = rows[0]
        data_rows = rows[1:]

        df = pd.DataFrame(data_rows, columns=headers)

        # Rename columns to standard
        col_map = {
            "日期": "date",
            "开盘价": "open",
            "最高价": "high",
            "最低价": "low",
            "收盘价": "close",
            "成交量": "volume",
            "成交金额": "amount",
        }
        df = df.rename(columns=col_map)

        # Keep required columns
        required = ["date", "open", "high", "low", "close", "volume"]
        if not all(c in df.columns for c in required):
            return None

        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        if "amount" in df.columns:
            df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
        else:
            df["amount"] = df["close"] * df["volume"]
        df = df.sort_index()
        return df[["open", "high", "low", "close", "volume", "amount"]]

    def get_bars(
        self,
        symbols: list[str],
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
        frequency: DataFrequency = DataFrequency.DAILY,
        adjust: AdjustType = AdjustType.FORWARD,
    ) -> dict[str, pd.DataFrame]:
        """Get historical bars from NetEase."""
        del frequency, adjust
        if not self._connected:
            self.connect()

        start = pd.Timestamp(start_date).strftime("%Y%m%d")
        end = pd.Timestamp(end_date).strftime("%Y%m%d")
        results = {}

        for symbol in symbols:
            try:
                netease_symbol = self._format_symbol(symbol)
                df = self._fetch_and_parse(netease_symbol, start, end)
                if df is not None:
                    results[symbol] = df
            except Exception as e:
                print(f"NetEase error for {symbol}: {e}")
                continue

        return results

    def get_latest_bar(self, symbols: list[str]) -> dict[str, Bar]:
        """Get latest bar (uses daily data)."""
        end = pd.Timestamp.now().strftime("%Y%m%d")
        start = (pd.Timestamp.now() - pd.Timedelta(days=5)).strftime("%Y%m%d")
        bars = self.get_bars(symbols, start, end)
        results = {}
        for symbol, df in bars.items():
            if not df.empty:
                last = df.iloc[-1]
                results[symbol] = Bar(
                    symbol=symbol,
                    datetime=df.index[-1],
                    open=float(last["open"]),
                    high=float(last["high"]),
                    low=float(last["low"]),
                    close=float(last["close"]),
                    volume=float(last["volume"]),
                    amount=float(last.get("amount", 0)),
                )
        return results

    def get_fundamentals(
        self,
        symbols: list[str],
        fields: list[str],
        report_date: str | pd.Timestamp,
    ) -> dict[str, FundamentalData]:
        del symbols, fields, report_date
        # NetEase fundamental API would go here
        return {}

    def get_market_data(self, symbols: list[str]) -> list[MarketData]:
        del symbols
        # Get real-time quotes
        return []

    def get_trading_calendar(
        self,
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
    ) -> list[pd.Timestamp]:
        # Get calendar from a known index
        df = self.get_bars(["000001.SH"], start_date, end_date)
        if "000001.SH" in df:
            return df["000001.SH"].index.tolist()
        return []
