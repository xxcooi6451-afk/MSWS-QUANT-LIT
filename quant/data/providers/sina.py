"""Sina Finance Provider (新浪财经).

Free, no API key required.
Real-time and historical data for A-share, HK, US.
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


class SinaProvider(DataProvider):
    """Sina Finance data provider."""

    name = "sina"
    supports_incremental = False
    rate_limit = 20.0

    REALTIME_URL = "http://hq.sinajs.cn/list="
    HISTORY_URL = "http://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/Market_Center.getHQNodeData"
    KLINE_URL = "http://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Referer": "http://finance.sina.com.cn/",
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
        """Format symbol for Sina API (``sh600519`` / ``sz000001`` / ``bj430047``).

        与 tencent / netease 同源的问题：原实现只处理 ``.SH`` / ``.SZ`` 后缀，
        裸 6 位码会原样返回，而新浪端点要求带交易所前缀。``.BJ`` 同步补上。
        """
        raw = str(symbol or "").strip()
        upper = raw.upper()
        for suffix, prefix in ((".SH", "sh"), (".SZ", "sz"), (".BJ", "bj")):
            if upper.endswith(suffix):
                return prefix + raw[: -len(suffix)]
        from . import _core
        norm = getattr(_core, "norm_code", None)
        if callable(norm):
            try:
                return str(norm(raw))
            except Exception:
                pass
        return raw

    def get_bars(
        self,
        symbols: list[str],
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
        frequency: DataFrequency = DataFrequency.DAILY,
        adjust: AdjustType = AdjustType.FORWARD,
    ) -> dict[str, pd.DataFrame]:
        """Get historical K-line data from Sina."""
        del adjust
        if not self._connected:
            self.connect()

        start = pd.Timestamp(start_date).strftime("%Y-%m-%d")
        end = pd.Timestamp(end_date).strftime("%Y-%m-%d")
        results = {}

        freq_map = {
            DataFrequency.DAILY: "240",  # Daily
            DataFrequency.MINUTE_60: "60",
            DataFrequency.MINUTE_30: "30",
            DataFrequency.MINUTE_15: "15",
            DataFrequency.MINUTE_5: "5",
        }
        scale = freq_map.get(frequency, "240")

        for symbol in symbols:
            try:
                sina_symbol = self._format_symbol(symbol)
                params = {
                    "symbol": sina_symbol,
                    "scale": scale,
                    "ma": "no",
                    "datalen": "1000",
                }

                # For historical with date range, use different endpoint
                if frequency == DataFrequency.DAILY:
                    params = {
                        "symbol": sina_symbol,
                        "begin_date": start.replace("-", ""),
                        "end_date": end.replace("-", ""),
                    }
                    url = "http://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
                else:
                    url = self.KLINE_URL

                response = self.session.get(url, params=params, timeout=10)
                if response.status_code != 200:
                    continue

                import json
                try:
                    data = response.json()
                except Exception:
                    # Try to clean and parse
                    content = response.text
                    if content.startswith("(") and content.endswith(")"):
                        content = content[1:-1]
                    data = json.loads(content)

                if not data:
                    continue

                df = pd.DataFrame(data)

                col_map = {
                    "day": "date",
                    "open": "open",
                    "high": "high",
                    "low": "low",
                    "close": "close",
                    "volume": "volume",
                    "amount": "amount",
                }
                df = df.rename(columns=col_map)

                if "date" in df.columns:
                    df["date"] = pd.to_datetime(df["date"])
                    df = df.set_index("date")

                required = ["open", "high", "low", "close", "volume"]
                if all(c in df.columns for c in required):
                    for col in ["open", "high", "low", "close", "volume"]:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                    if "amount" not in df.columns:
                        df["amount"] = df["close"] * df["volume"]
                    else:
                        df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
                    df = df.sort_index()
                    results[symbol] = df[["open", "high", "low", "close", "volume", "amount"]]

            except Exception as e:
                print(f"Sina error for {symbol}: {e}")
                continue

        return results

    def get_latest_bar(self, symbols: list[str]) -> dict[str, Bar]:
        """Get real-time latest bar from Sina."""
        if not self._connected:
            self.connect()

        results = {}
        # Batch request for real-time
        sina_symbols = [self._format_symbol(s) for s in symbols]
        url = self.REALTIME_URL + ",".join(sina_symbols)

        try:
            response = self.session.get(url, timeout=5)
            if response.status_code != 200:
                return results

            lines = response.text.strip().split("\n")
            for i, line in enumerate(lines):
                if i >= len(symbols):
                    break
                symbols[i]
                if "=" not in line:
                    continue
                data_str = line.split("=")[1].strip('";')
                fields = data_str.split(",")
                if len(fields) < 10:
                    continue

                # Sina real-time format: name, open, pre_close, current, high, low, ...
                fields[0]
                open_price = float(fields[1])
                float(fields[2])
                current = float(fields[3])
                high = float(fields[4])
                low = float(fields[5])
                volume = float(fields[8]) if len(fields) > 8 else 0
                amount = float(fields[9]) if len(fields) > 9 else volume * current
                date_str = fields[30] if len(fields) > 30 else pd.Timestamp.now().strftime("%Y-%m-%d")
                time_str = fields[31] if len(fields) > 31 else "15:00:00"

                dt = pd.Timestamp(f"{date_str} {time_str}")

                results[symbols[i]] = Bar(
                    symbol=symbols[i],
                    datetime=dt,
                    open=open_price,
                    high=high,
                    low=low,
                    close=current,
                    volume=volume,
                    amount=amount,
                )
        except Exception as e:
            print(f"Sina realtime error: {e}")

        return results

    def get_fundamentals(
        self,
        symbols: list[str],
        fields: list[str],
        report_date: str | pd.Timestamp,
    ) -> dict[str, FundamentalData]:
        del symbols, fields, report_date
        return {}

    def get_market_data(self, symbols: list[str]) -> list[MarketData]:
        del symbols
        return []

    def get_trading_calendar(
        self,
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
    ) -> list[pd.Timestamp]:
        df = self.get_bars(["sh000001"], start_date, end_date)
        if "sh000001" in df:
            return df["sh000001"].index.tolist()
        return []
