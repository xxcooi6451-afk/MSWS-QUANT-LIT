"""AKShare Provider.

Free, open-source, no API key required.
Comprehensive Chinese financial data.
https://github.com/akfamily/akshare
"""
from __future__ import annotations

import sys
from typing import Any

import pandas as pd

from . import (
    AdjustType,
    Bar,
    DataFrequency,
    DataProvider,
    FundamentalData,
    MarketData,
)
from .base import ProviderRequest, ProviderResult, _run_with_timeout

# Try to import akshare
try:
    import akshare as ak
    AKSHARE_AVAILABLE = True
except ImportError:
    AKSHARE_AVAILABLE = False
    ak = None


_AKSHARE_UNAVAILABLE = False


def _akshare_module() -> Any:
    """Resolve the akshare module on demand, without caching a fake.

    Tests and plugins inject a fake ``akshare`` into ``sys.modules``; resolving
    on every call keeps that seam working and avoids leaking a patched module
    into module globals between tests.
    """
    global _AKSHARE_UNAVAILABLE
    module = sys.modules.get("akshare")
    if module is not None:
        return module
    if _AKSHARE_UNAVAILABLE:
        return None
    try:
        import akshare as akshare_module  # noqa: PLC0415
    except ImportError:
        _AKSHARE_UNAVAILABLE = True
        return None
    return akshare_module


_PERIOD_TO_FREQ = {
    "1d": DataFrequency.DAILY,
    "1w": DataFrequency.WEEKLY,
    "1M": DataFrequency.MONTHLY,
    "1m": DataFrequency.MINUTE_1,
    "5m": DataFrequency.MINUTE_5,
    "15m": DataFrequency.MINUTE_15,
    "30m": DataFrequency.MINUTE_30,
    "60m": DataFrequency.MINUTE_60,
}


# DataProvider lives in quant.data.providers.__init__ (outside the strict mypy
# file list), so under ``follow_imports = skip`` it resolves to Any.
class AKShareProvider(DataProvider):  # type: ignore[misc]
    """AKShare data provider."""

    name = "akshare"
    supports_incremental = False
    rate_limit = 10.0

    def __init__(self, min_interval_sec: float = 0.0,
                 request_timeout_sec: float | None = None):
        super().__init__()
        self.min_interval_sec = float(min_interval_sec)
        # SEC-L-01: bound upstream HTTP latency. ``None`` keeps the legacy
        # unbounded behaviour so existing callers are unaffected.
        self.request_timeout_sec = (
            None if request_timeout_sec is None else float(request_timeout_sec)
        )
        self._connected = False

    def connect(self, config: dict[str, Any] | None = None) -> bool:
        if _akshare_module() is None:
            print("AKShare not installed. Install with: pip install akshare")
            return False
        self._connected = True
        return True

    def disconnect(self) -> None:
        self._connected = False

    @property
    def provider_id(self) -> str:
        return "akshare"

    def fetch(self, code: str, start: str, end: str, *,
              period: str = "1d") -> ProviderResult:
        """Provider contract entrypoint: period-aware, timeout-bounded.

        SEC-L-01: ``_run_with_timeout`` guarantees the caller is not blocked
        even when the upstream ignores the ``timeout`` kwarg. Failure is
        fail-soft: an unavailable/slow source yields an empty bar list.
        """
        from ...db import now_shanghai

        self._throttle()
        frequency = _PERIOD_TO_FREQ.get(period, DataFrequency.DAILY)
        request_time = now_shanghai()
        bars: list[dict[str, Any]] = []
        try:
            args = ([code], start, end, frequency, AdjustType.FORWARD)
            if self.request_timeout_sec is not None:
                frames = _run_with_timeout(
                    self.get_bars, self.request_timeout_sec, "akshare", *args)
            else:
                frames = self.get_bars(*args)
            frame = frames.get(code) if frames else None
            if frame is not None and len(frame) > 0:
                records = frame.reset_index().to_dict("records")
                for row in records:
                    raw_ts = row.get("datetime") or row.get("date")
                    if raw_ts is None:
                        continue
                    stamp = pd.Timestamp(raw_ts)
                    bar: dict[str, Any] = {
                        "date": stamp.strftime("%Y-%m-%d"),
                        "open": float(row.get("open", 0.0)),
                        "high": float(row.get("high", 0.0)),
                        "low": float(row.get("low", 0.0)),
                        "close": float(row.get("close", 0.0)),
                        "volume": float(row.get("volume", 0.0)),
                    }
                    if frequency is not DataFrequency.DAILY:
                        bar["datetime"] = stamp.strftime("%Y-%m-%d %H:%M")
                    bars.append(bar)
        except Exception as exc:
            print(f"AKShare fetch error for {code}: {exc}")
            bars = []
        request = ProviderRequest(
            provider_id=self.provider_id,
            provider_version="1.0.0",
            request_time=request_time,
            response_time=now_shanghai(),
            coverage=f"{code} {start}~{end}",
            source="akshare",
            records=len(bars),
        )
        return ProviderResult(bars=bars, request=request)

    def _format_symbol(self, symbol: str) -> str:
        """Format symbol for AKShare."""
        # AKShare expects the bare 6-digit code (e.g. 600519).
        raw = str(symbol).strip()
        upper = raw.upper()
        for suffix in (".SH", ".SZ", ".BJ"):
            if upper.endswith(suffix):
                return raw[: -len(suffix)]
        lower = raw.lower()
        for prefix in ("sh", "sz", "bj"):
            if lower.startswith(prefix) and len(raw) > len(prefix):
                return raw[len(prefix):]
        return raw

    def get_bars(
        self,
        symbols: list[str],
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
        frequency: DataFrequency = DataFrequency.DAILY,
        adjust: AdjustType = AdjustType.FORWARD,
    ) -> dict[str, pd.DataFrame]:
        """Get historical bars from AKShare."""
        if not self._connected:
            self.connect()

        ak_mod = _akshare_module()
        if ak_mod is None:
            return {}

        start = pd.Timestamp(start_date).strftime("%Y%m%d")
        end = pd.Timestamp(end_date).strftime("%Y%m%d")
        results = {}

        freq_map = {
            DataFrequency.DAILY: "daily",
            DataFrequency.WEEKLY: "weekly",
            DataFrequency.MONTHLY: "monthly",
            DataFrequency.MINUTE_60: "60",
            DataFrequency.MINUTE_30: "30",
            DataFrequency.MINUTE_15: "15",
            DataFrequency.MINUTE_5: "5",
            DataFrequency.MINUTE_1: "1",
        }
        freq = freq_map.get(frequency, "daily")

        adj_map = {
            AdjustType.NONE: "",
            AdjustType.FORWARD: "qfq",
            AdjustType.BACKWARD: "hfq",
        }
        adj = adj_map.get(adjust, "qfq")

        timeout_kw: dict[str, float] = {}
        if self.request_timeout_sec is not None:
            timeout_kw["timeout"] = self.request_timeout_sec

        for symbol in symbols:
            try:
                ak_symbol = self._format_symbol(symbol)

                if frequency == DataFrequency.DAILY:
                    df = ak_mod.stock_zh_a_hist(
                        symbol=ak_symbol,
                        period=freq,
                        start_date=start,
                        end_date=end,
                        adjust=adj,
                        **timeout_kw,
                    )
                else:
                    # For minute data
                    df = ak_mod.stock_zh_a_hist_min_em(
                        symbol=ak_symbol,
                        period=freq,
                        start_date=start + " 09:30:00",
                        end_date=end + " 15:00:00",
                        adjust=adj,
                        **timeout_kw,
                    )

                if df is None or len(df) == 0:
                    continue

                # Standardize columns. Parsing goes through records +
                # DataFrame so minimal DataFrame-like fakes stay supported.
                col_map = {
                    "日期": "date",
                    "时间": "datetime",
                    "开盘": "open",
                    "收盘": "close",
                    "最高": "high",
                    "最低": "low",
                    "成交量": "volume",
                    "成交额": "amount",
                    "振幅": "amplitude",
                    "涨跌幅": "pct_chg",
                    "涨跌额": "change",
                    "换手率": "turnover",
                }
                frame = pd.DataFrame(df.to_dict("records")).rename(columns=col_map)

                if "date" in frame.columns:
                    frame["date"] = pd.to_datetime(frame["date"])
                    frame = frame.set_index("date")
                elif "datetime" in frame.columns:
                    frame["datetime"] = pd.to_datetime(frame["datetime"])
                    frame = frame.set_index("datetime")

                required = ["open", "high", "low", "close", "volume"]
                if all(c in frame.columns for c in required):
                    for col in ["open", "high", "low", "close", "volume", "amount"]:
                        if col in frame.columns:
                            frame[col] = pd.to_numeric(frame[col], errors="coerce")
                    if "amount" not in frame.columns:
                        frame["amount"] = frame["close"] * frame["volume"]
                    frame = frame.sort_index()
                    results[symbol] = frame[
                        ["open", "high", "low", "close", "volume", "amount"]]

            except Exception as e:
                print(f"AKShare error for {symbol}: {e}")
                continue

        return results

    def get_latest_bar(self, symbols: list[str]) -> dict[str, Bar]:
        """Get latest bar."""
        if not self._connected:
            self.connect()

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
        if not AKSHARE_AVAILABLE:
            return {}

        results = {}
        period = pd.Timestamp(report_date).strftime("%Y%m%d")

        for symbol in symbols:
            try:
                ak_symbol = self._format_symbol(symbol)
                # Get financial indicators
                df = ak.stock_financial_analysis_indicator(symbol=ak_symbol)
                if not df.empty and "指标" in df.columns:
                    df = df.set_index("指标")
                    available = [f for f in fields if f in df.index]
                    if available:
                        data = df.loc[available, period].to_dict() if period in df.columns else {}
                        results[symbol] = FundamentalData(
                            symbol=symbol,
                            report_date=pd.Timestamp(report_date),
                            data=data,
                        )
            except Exception as e:
                print(f"AKShare fundamental error for {symbol}: {e}")
                continue

        return results

    def get_market_data(self, symbols: list[str]) -> list[MarketData]:
        return []

    def get_trading_calendar(
        self,
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
    ) -> list[pd.Timestamp]:
        # Get from index
        bars_map: dict[str, pd.DataFrame] = self.get_bars(
            ["000001"], start_date, end_date
        )
        if "000001" in bars_map:
            return [pd.Timestamp(ts) for ts in bars_map["000001"].index]
        return []

    def search_symbols(self, query: str) -> list[dict[str, str]]:
        """Search symbols using AKShare stock info."""
        if not AKSHARE_AVAILABLE:
            return []

        try:
            df = ak.stock_info_a_code_name()
            if df.empty:
                return []
            mask = df["name"].str.contains(query, case=False) | df["code"].str.contains(query)
            results = df[mask].head(20)
            return [
                {"symbol": row["code"], "name": row["name"]}
                for _, row in results.iterrows()
            ]
        except Exception:
            return []

    def get_index_daily(
        self,
        index_code: str,
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
    ) -> pd.DataFrame:
        """Get index daily data."""
        if not AKSHARE_AVAILABLE:
            return pd.DataFrame()

        try:
            start = pd.Timestamp(start_date).strftime("%Y%m%d")
            end = pd.Timestamp(end_date).strftime("%Y%m%d")
            df = ak.stock_zh_index_daily_em(symbol=index_code, start_date=start, end_date=end)
            if not df.empty:
                df["date"] = pd.to_datetime(df["date"])
                return df.set_index("date").sort_index()
        except Exception as e:
            print(f"AKShare index error: {e}")
        return pd.DataFrame()

    def get_fund_nav(
        self,
        fund_code: str,
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
    ) -> pd.DataFrame:
        """Get fund NAV history."""
        if not AKSHARE_AVAILABLE:
            return pd.DataFrame()

        try:
            pd.Timestamp(start_date).strftime("%Y%m%d")
            pd.Timestamp(end_date).strftime("%Y%m%d")
            df = ak.fund_open_fund_info_em(fund=fund_code, indicator="单位净值走势")
            if not df.empty:
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date").sort_index()
                mask = (df.index >= pd.Timestamp(start_date)) & (df.index <= pd.Timestamp(end_date))
                return df.loc[mask]
        except Exception as e:
            print(f"AKShare fund error: {e}")
        return pd.DataFrame()

    def get_futures_data(
        self,
        symbol: str,
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
    ) -> pd.DataFrame:
        """Get futures data."""
        if not AKSHARE_AVAILABLE:
            return pd.DataFrame()

        try:
            start = pd.Timestamp(start_date).strftime("%Y%m%d")
            end = pd.Timestamp(end_date).strftime("%Y%m%d")
            df = ak.futures_zh_daily(symbol=symbol, start_date=start, end_date=end)
            if not df.empty:
                df["date"] = pd.to_datetime(df["date"])
                return df.set_index("date").sort_index()
        except Exception as e:
            print(f"AKShare futures error: {e}")
        return pd.DataFrame()

    def get_bond_data(
        self,
        bond_code: str,
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
    ) -> pd.DataFrame:
        """Get bond data."""
        if not AKSHARE_AVAILABLE:
            return pd.DataFrame()

        try:
            start = pd.Timestamp(start_date).strftime("%Y%m%d")
            end = pd.Timestamp(end_date).strftime("%Y%m%d")
            df = ak.bond_zh_hs_cov_daily(symbol=bond_code, start_date=start, end_date=end)
            if not df.empty:
                df["date"] = pd.to_datetime(df["date"])
                return df.set_index("date").sort_index()
        except Exception as e:
            print(f"AKShare bond error: {e}")
        return pd.DataFrame()
