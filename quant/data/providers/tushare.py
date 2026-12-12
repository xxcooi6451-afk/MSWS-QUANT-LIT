"""TuShare Pro Provider.

Requires TuShare Pro token (register at https://tushare.pro).
Comprehensive fundamental and market data.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from quant.common.settings import get_secret

from . import (
    AdjustType,
    Bar,
    DataFrequency,
    DataProvider,
    FundamentalData,
    MarketData,
)
from .base import ProviderResult

# Try to import tushare
try:
    import tushare as ts
    TUSHARE_AVAILABLE = True
except ImportError:
    TUSHARE_AVAILABLE = False
    ts = None


class TuShareProvider(DataProvider):
    """TuShare Pro data provider."""

    name = "tushare"
    supports_incremental = True
    rate_limit = 50.0  # Pro users get higher limits

    def _connection_or_raise(self):
        if not self.is_available():
            raise RuntimeError("tushare provider unavailable")
        pro = self._get_pro()
        if pro is None:
            raise RuntimeError("tushare not connected")
        return pro

    def __init__(self, min_interval_sec: float = 0.0,
                 token: str | None = None,
                 request_timeout_sec: float | None = None):
        super().__init__(min_interval_sec)
        self.pro = None
        self.token = token
        # SEC-L-01: bound upstream HTTP latency; ``None`` keeps legacy behaviour.
        self.request_timeout_sec = (
            None if request_timeout_sec is None else float(request_timeout_sec)
        )
        self._connected = False

    def connect(self, config: dict[str, Any] | None = None) -> bool:
        if not TUSHARE_AVAILABLE:
            print("TuShare not installed. Install with: pip install tushare")
            return False

        if config and "token" in config:
            self.token = config["token"]
        elif self.token is None:
            print("TuShare token required. Get from https://tushare.pro")
            return False

        ts.set_token(self.token)
        self.pro = ts.pro_api()
        self._connected = True
        return True

    def disconnect(self) -> None:
        self.pro = None
        self._connected = False

    @property
    def provider_id(self) -> str:
        return "tushare"

    def is_available(self) -> bool:
        """TuShare is usable only when a Pro token is configured.

        Without a token every call would fail, and ``DataFeed`` relies on this
        flag to skip unusable providers in the default fallback chain.
        """
        if self.token:
            return True
        return bool(get_secret("TUSHARE_TOKEN").strip())

    def _get_pro(self):
        """Return the connected TuShare Pro client (patchable test seam)."""
        return self.pro

    @staticmethod
    def _format_ts_code(code: str) -> str:
        raw = str(code).strip()
        lower = raw.lower()
        for prefix, market in (("sh", "SH"), ("sz", "SZ"), ("bj", "BJ")):
            if lower.startswith(prefix):
                return f"{raw[len(prefix):]}.{market}"
        return raw

    def fetch(self, code: str, start: str, end: str, *,
              period: str = "1d") -> ProviderResult:
        """Provider contract entrypoint: timeout-bounded, fail-soft.

        SEC-L-01: a hanging upstream must not block the caller, so the
        ``pro.daily`` call is executed through ``_run_with_timeout``.
        """
        from ...db import now_shanghai
        from .base import ProviderRequest, _run_with_timeout

        if period != "1d":
            raise ValueError(
                f"TuShareProvider 不支持分钟线（period={period!r}），仅支持 '1d'")

        self._throttle()
        request_time = now_shanghai()
        bars: list[dict] = []
        try:
            pro = self._connection_or_raise()
            start_date = pd.Timestamp(start).strftime("%Y%m%d")
            end_date = pd.Timestamp(end).strftime("%Y%m%d")
            ts_code = self._format_ts_code(code)

            def _call():
                return pro.daily(ts_code=ts_code, start_date=start_date,
                                 end_date=end_date)

            if self.request_timeout_sec is not None:
                frame = _run_with_timeout(
                    _call, self.request_timeout_sec, "tushare")
            else:
                frame = _call()
            if frame is not None and not frame.empty:
                frame = frame.rename(columns={"trade_date": "date", "vol": "volume"})
                records = frame.reset_index(drop=True).to_dict("records")
                for row in records:
                    raw_date = row.get("date")
                    if raw_date is None:
                        continue
                    stamp = pd.Timestamp(str(raw_date))
                    bars.append({
                        "date": stamp.strftime("%Y-%m-%d"),
                        "open": float(row.get("open", 0.0)),
                        "high": float(row.get("high", 0.0)),
                        "low": float(row.get("low", 0.0)),
                        "close": float(row.get("close", 0.0)),
                        "volume": float(row.get("volume", 0.0)),
                    })
        except Exception as exc:
            print(f"TuShare fetch error for {code}: {exc}")
            bars = []
        request = ProviderRequest(
            provider_id=self.provider_id,
            provider_version="1.0.0",
            request_time=request_time,
            response_time=now_shanghai(),
            coverage=f"{code} {start}~{end}",
            source="tushare",
            records=len(bars),
        )
        return ProviderResult(bars=bars, request=request)

    def get_bars(
        self,
        symbols: list[str],
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
        frequency: DataFrequency = DataFrequency.DAILY,
        adjust: AdjustType = AdjustType.FORWARD,
    ) -> dict[str, pd.DataFrame]:
        """Get historical bars from TuShare."""
        if not self._connected:
            raise RuntimeError("TuShare not connected. Call connect() with token first.")

        start = pd.Timestamp(start_date).strftime("%Y%m%d")
        end = pd.Timestamp(end_date).strftime("%Y%m%d")
        results = {}

        # Map frequency to TuShare
        freq_map = {
            DataFrequency.DAILY: "D",
            DataFrequency.WEEKLY: "W",
            DataFrequency.MONTHLY: "M",
            DataFrequency.MINUTE_60: "60min",
            DataFrequency.MINUTE_30: "30min",
            DataFrequency.MINUTE_15: "15min",
            DataFrequency.MINUTE_5: "5min",
            DataFrequency.MINUTE_1: "1min",
        }
        freq = freq_map.get(frequency, "D")

        # Adjust type mapping
        adj_map = {
            AdjustType.NONE: "none",
            AdjustType.FORWARD: "qfq",
            AdjustType.BACKWARD: "hfq",
        }
        adj = adj_map.get(adjust, "qfq")

        for symbol in symbols:
            try:
                # Convert symbol format (e.g., 000001.SH -> 000001.SH)
                ts_code = symbol

                if frequency in [DataFrequency.DAILY, DataFrequency.WEEKLY, DataFrequency.MONTHLY]:
                    df = self.pro.daily(
                        ts_code=ts_code,
                        start_date=start,
                        end_date=end,
                    )
                else:
                    df = self.pro.stk_mkt(
                        ts_code=ts_code,
                        start_date=start,
                        end_date=end,
                        freq=freq,
                        adj=adj,
                    )

                if df.empty:
                    continue

                # Standardize columns
                col_map = {
                    "trade_date": "date",
                    "open": "open",
                    "high": "high",
                    "low": "low",
                    "close": "close",
                    "vol": "volume",
                    "amount": "amount",
                    "pre_close": "pre_close",
                    "change": "change",
                    "pct_chg": "pct_chg",
                }
                df = df.rename(columns=col_map)

                if "date" in df.columns:
                    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
                    df = df.set_index("date")

                required = ["open", "high", "low", "close", "volume"]
                if all(c in df.columns for c in required):
                    for col in ["open", "high", "low", "close", "volume", "amount"]:
                        if col in df.columns:
                            df[col] = pd.to_numeric(df[col], errors="coerce")
                    if "amount" not in df.columns:
                        df["amount"] = df["close"] * df["volume"]
                    df = df.sort_index()
                    results[symbol] = df[["open", "high", "low", "close", "volume", "amount"]]

            except Exception as e:
                print(f"TuShare error for {symbol}: {e}")
                continue

        return results

    def get_latest_bar(self, symbols: list[str]) -> dict[str, Bar]:
        """Get latest daily bar."""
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
        """Get fundamental data from TuShare."""
        if not self._connected:
            return {}

        results = {}
        period = pd.Timestamp(report_date).strftime("%Y%m%d")

        for symbol in symbols:
            try:
                # Financial indicators
                df = self.pro.fina_indicator(
                    ts_code=symbol,
                    period=period,
                )

                if not df.empty:
                    # Select requested fields
                    available_fields = [f for f in fields if f in df.columns]
                    if available_fields:
                        data = df[available_fields].iloc[0].to_dict()
                        results[symbol] = FundamentalData(
                            symbol=symbol,
                            report_date=pd.Timestamp(report_date),
                            data=data,
                        )
            except Exception as e:
                print(f"TuShare fundamental error for {symbol}: {e}")
                continue

        return results

    def get_market_data(self, symbols: list[str]) -> list[MarketData]:
        """Get market overview."""
        del symbols  # 该兼容入口当前没有市场概览数据源。
        return []

    def get_trading_calendar(
        self,
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
    ) -> list[pd.Timestamp]:
        """Get trading calendar from TuShare."""
        if not self._connected:
            return []

        try:
            df = self.pro.trade_cal(
                exchange="SSE",
                start_date=pd.Timestamp(start_date).strftime("%Y%m%d"),
                end_date=pd.Timestamp(end_date).strftime("%Y%m%d"),
                is_open="1",
            )
            if not df.empty:
                return pd.to_datetime(df["cal_date"]).tolist()
        except Exception:
            pass
        return []

    def search_symbols(self, query: str) -> list[dict[str, str]]:
        """Search for symbols."""
        if not self._connected:
            return []

        try:
            df = self.pro.stock_basic(
                exchange="",
                list_status="L",
                fields="ts_code,symbol,name,area,industry,list_date",
            )
            if df.empty:
                return []

            mask = df["name"].str.contains(query, case=False) | df["symbol"].str.contains(query)
            results = df[mask].head(20)
            return [
                {"symbol": row["ts_code"], "name": row["name"], "exchange": row["ts_code"].split(".")[-1]}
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
        if not self._connected:
            return pd.DataFrame()

        try:
            df = self.pro.index_daily(
                ts_code=index_code,
                start_date=pd.Timestamp(start_date).strftime("%Y%m%d"),
                end_date=pd.Timestamp(end_date).strftime("%Y%m%d"),
            )
            if not df.empty:
                df["trade_date"] = pd.to_datetime(df["trade_date"], format="%Y%m%d")
                return df.set_index("trade_date").sort_index()
        except Exception as e:
            print(f"TuShare index error: {e}")
        return pd.DataFrame()

    def get_factor_data(
        self,
        symbols: list[str],
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
    ) -> pd.DataFrame:
        """Get factor data (risk model factors)."""
        if not self._connected:
            return pd.DataFrame()

        try:
            return self.pro.stk_factor(
                ts_code=",".join(symbols),
                start_date=pd.Timestamp(start_date).strftime("%Y%m%d"),
                end_date=pd.Timestamp(end_date).strftime("%Y%m%d"),
            )
        except Exception as e:
            print(f"TuShare factor error: {e}")
            return pd.DataFrame()
