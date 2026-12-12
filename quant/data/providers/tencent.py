"""Tencent Finance Provider (腾讯财经).

Free, no API key required.
Good for real-time and historical data.
"""
from __future__ import annotations

import json
import logging
from typing import Any
from urllib.parse import quote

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
from .base import ProviderRequest, ProviderResult

LOGGER = logging.getLogger(__name__)

_INTRA_PERIOD = {
    "1m": "m1",
    "5m": "m5",
    "15m": "m15",
    "30m": "m30",
    "60m": "m60",
}


class TencentProvider(DataProvider):
    """Tencent Finance data provider."""

    name = "tencent"
    supports_incremental = False
    rate_limit = 20.0

    REALTIME_URL = "http://qt.gtimg.cn/q="
    KLINE_URL = "http://web.ifzq.gtimg.cn/appstock/app/kline/kline"

    def __init__(self, min_interval_sec: float = 0.0,
                 request_timeout_sec: float | None = None):
        super().__init__(min_interval_sec)
        self.request_timeout_sec = (
            None if request_timeout_sec is None else float(request_timeout_sec)
        )
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Referer": "http://gu.qq.com/",
        })
        self._connected = False

    def connect(self, config: dict[str, Any] | None = None) -> bool:
        del config
        self._connected = True
        return True

    def disconnect(self) -> None:
        self.session.close()
        self._connected = False

    @property
    def provider_id(self) -> str:
        return "tencent"

    def fetch(
        self,
        code: str,
        start: str,
        end: str,
        *,
        period: str = "1d",
    ) -> ProviderResult:
        """按 Provider 契约取日线数据（返回 bars 记录 + 请求元信息）。

        优先使用注入的 ``daily_bars_fn``（兼容旧 core.tencent_klines 桩），
        否则回退到腾讯 K 线接口。
        """
        from ...db import now_shanghai

        self._throttle()
        request_time = now_shanghai()
        if period == "1d":
            bars = self._load_daily_bars(code, start, end)
        else:
            freq = _INTRA_PERIOD.get(period)
            if freq is None:
                raise ValueError(
                    f"TencentProvider 不支持 period={period!r}"
                    "（仅支持 '1d'/'1m'/'5m'/'15m'/'30m'/'60m'）")
            bars = self._load_intraday_bars(code, start, end, freq)
        request = ProviderRequest(
            provider_id=self.provider_id,
            provider_version="1.0.0",
            request_time=request_time,
            response_time=now_shanghai(),
            coverage=f"{code} {start}~{end}",
            source="tencent",
            records=len(bars),
        )
        return ProviderResult(bars=bars, request=request)

    def _load_daily_bars(self, code: str, start: str, end: str) -> list[dict]:
        injected = getattr(self, "daily_bars_fn", None)
        if callable(injected):
            return [dict(bar) for bar in (injected(code, start, end) or [])]
        # Default daily path delegates to the canonical Tencent fetcher,
        # keeping a single HTTP code path across the serving layer.
        from . import _core
        core_fn = getattr(_core, "tencent_klines", None)
        if callable(core_fn):
            return [dict(bar) for bar in (core_fn(code, start, end) or [])]
        df = self.get_bars([code], start, end)
        frame = df.get(code)
        if frame is None or frame.empty:
            return []
        return frame.reset_index().to_dict("records")

    def _load_intraday_bars(self, code: str, start: str, end: str,
                            freq: str) -> list[dict]:
        """Fetch minute bars via the Tencent mkline endpoint (SEC-L-04 seam).

        Routed through ``_core.urlopen`` so the HTTP client is patchable and
        the request is timeout-bounded.
        """
        from . import _core

        symbol = self._format_symbol(code)
        url = ("https://web.ifzq.gtimg.cn/appstock/app/kline/mkline"
               f"?param={quote(symbol, safe='')},{freq},,640")
        timeout = float(self.request_timeout_sec or 25.0)
        try:
            with _core.urlopen(url, timeout=timeout) as resp:
                raw = resp.read()
            payload = json.loads(raw.decode("utf-8", errors="replace"))
        except Exception:
            LOGGER.exception("tencent intraday fetch failed for %s", code)
            return []

        rows = (payload.get("data", {}).get(symbol, {}) or {}).get(freq) or []
        bars: list[dict] = []
        for row in rows:
            try:
                stamp = str(row[0])
                dt = (f"{stamp[0:4]}-{stamp[4:6]}-{stamp[6:8]} "
                      f"{stamp[8:10]}:{stamp[10:12]}")
                bars.append({
                    "date": dt[:10],
                    "datetime": dt,
                    "open": float(row[1]),
                    "close": float(row[2]),
                    "high": float(row[3]),
                    "low": float(row[4]),
                    "volume": float(row[5]),
                })
            except (IndexError, ValueError, TypeError):
                continue
        bars.sort(key=lambda item: item["datetime"])
        start_date, end_date = str(start)[:10], str(end)[:10]
        return [b for b in bars if start_date <= b["date"] <= end_date]


    def _format_symbol(self, symbol: str) -> str:
        """Format symbol for Tencent API (``sh600519`` / ``sz000001`` / ``bj430047``).

        需要两段处理，缺一不可：

        * ``.SH`` / ``.SZ`` / ``.BJ`` 后缀要转成前缀；
        * 纯 6 位码和已带前缀的代码交给 ``_core.norm_code``。

        原实现只做了第一段，``get_bars(["600519"], ...)`` 会把裸码直接拼进
        ``param=``，而腾讯端点要求带交易所前缀，请求必然拿不到数据。
        ``norm_code`` 单独用也不行——它认前缀与纯数字，但会把 ``600519.SH``
        原样留着。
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
        """Get historical K-line from Tencent."""
        if not self._connected:
            self.connect()

        start = pd.Timestamp(start_date).strftime("%Y-%m-%d")
        end = pd.Timestamp(end_date).strftime("%Y-%m-%d")
        results = {}

        freq_map = {
            DataFrequency.DAILY: "day",
            DataFrequency.MINUTE_60: "60",
            DataFrequency.MINUTE_30: "30",
            DataFrequency.MINUTE_15: "15",
            DataFrequency.MINUTE_5: "5",
        }
        freq = freq_map.get(frequency, "day")

        for symbol in symbols:
            try:
                tencent_symbol = self._format_symbol(symbol)

                params = {
                    "param": f"{tencent_symbol},{freq},,{start},{end},640,qfq",
                }

                response = self.session.get(self.KLINE_URL, params=params, timeout=10)
                if response.status_code != 200:
                    continue

                data = response.json()

                if tencent_symbol not in data.get("data", {}):
                    continue

                kline_data = data["data"][tencent_symbol].get(freq, [])
                if not kline_data:
                    continue

                df = pd.DataFrame(kline_data, columns=["date", "open", "close", "high", "low", "volume", "amount"])
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")

                for col in ["open", "high", "low", "close", "volume", "amount"]:
                    df[col] = pd.to_numeric(df[col], errors="coerce")

                if adjust == AdjustType.FORWARD:
                    # Tencent returns qfq (前复权) by default
                    pass
                elif adjust == AdjustType.BACKWARD:
                    # Need to adjust - would need hfq data
                    pass

                df = df.sort_index()
                results[symbol] = df[["open", "high", "low", "close", "volume", "amount"]]

            except Exception as e:
                print(f"Tencent error for {symbol}: {e}")
                continue

        return results

    def get_latest_bar(self, symbols: list[str]) -> dict[str, Bar]:
        """Get real-time quotes from Tencent."""
        if not self._connected:
            self.connect()

        results = {}
        tencent_symbols = [self._format_symbol(s) for s in symbols]

        try:
            url = self.REALTIME_URL + ",".join(tencent_symbols)
            response = self.session.get(url, timeout=5)
            if response.status_code != 200:
                return results

            lines = response.text.strip().split(";")
            for i, line in enumerate(lines):
                if i >= len(symbols):
                    break
                if "=" not in line:
                    continue
                data_str = line.split("=")[1].strip('"')
                fields = data_str.split("~")
                if len(fields) < 10:
                    continue

                # Tencent format: name, code, current, open, high, low, pre_close, ...
                fields[1]
                current = float(fields[3])
                open_price = float(fields[4])
                high = float(fields[5])
                low = float(fields[6])
                float(fields[4])  # Actually fields[4] is open, need to check
                volume = float(fields[6]) if len(fields) > 6 else 0
                amount = float(fields[7]) if len(fields) > 7 else volume * current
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
            print(f"Tencent realtime error: {e}")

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


def default_daily_klines(code: str, start: str, end: str) -> list[dict[str, Any]]:
    """Backward compatible function for getting daily klines."""
    provider = TencentProvider()
    provider.connect()
    try:
        df = provider.get_bars([code], start, end)
        if code in df and not df[code].empty:
            df = df[code].reset_index()
            df = df.rename(columns={'date': 'date', 'open': 'open', 'high': 'high', 'low': 'low', 'close': 'close', 'volume': 'volume', 'amount': 'amount'})
            return df.to_dict('records')
        return []
    finally:
        provider.disconnect()
