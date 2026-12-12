"""Local Cache Provider (Primary Data Source).

Zero-network, high-performance local data access.
Serves as primary data source with other providers as fallbacks.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from . import (
    AdjustType,
    Bar,
    DataFrequency,
    DataProvider,
    FundamentalData,
)


@dataclass
class CacheConfig:
    """Configuration for local cache."""
    root_path: Path
    parquet: bool = True              # Use Parquet for storage
    compression: str = "snappy"       # Compression algorithm
    partition_by: str = "symbol"      # Partition strategy
    max_cache_age_days: int = 3650    # Max age before stale
    # None -> follow the ``data.enforce_contract`` feature flag.
    enforce_contract: bool | None = None


class LocalCacheProvider(DataProvider):
    """Local file-based data provider (zero-network)."""

    name = "local_cache"
    supports_incremental = True
    rate_limit = 1000.0  # Effectively unlimited

    def __init__(self, config: CacheConfig | None = None):
        self.config = config or CacheConfig(root_path=Path("data/cache"))
        self._connected = False
        self._symbol_map: dict[str, str] = {}  # symbol -> file path
        self._metadata: dict[str, dict] = {}
        self._contract_violations: dict[str, list[str]] = {}

    @property
    def contract_violations(self) -> dict[str, list[str]]:
        """Violations from the most recent :meth:`write_bars` call."""
        return dict(self._contract_violations)

    def _should_enforce_contract(self) -> bool:
        """Opt-in contract gate: explicit config wins over the feature flag."""
        if self.config.enforce_contract is not None:
            return bool(self.config.enforce_contract)
        try:
            from quant.config.feature_flags import flag

            return flag("data.enforce_contract")
        except Exception:  # config layer is optional
            return False

    @staticmethod
    def _check_contract(df: pd.DataFrame) -> list[str]:
        """Validate against the registered OHLCV contract (empty = ok)."""
        try:
            from quant.data.contract_version import get_contract, validate_frame

            return validate_frame(df, get_contract("bars.ohlcv"))
        except Exception:  # contract layer must never break writes
            return []

    def connect(self, config: dict[str, Any] | None = None) -> bool:
        """Initialize cache connection."""
        if config:
            self.config = CacheConfig(**config)

        self.config.root_path.mkdir(parents=True, exist_ok=True)
        self._build_symbol_index()
        self._connected = True
        return True

    def disconnect(self) -> None:
        self._connected = False

    def _build_symbol_index(self) -> None:
        """Build index of available symbols."""
        self._symbol_map.clear()
        self._metadata.clear()

        if not self.config.root_path.exists():
            return

        # Scan for parquet files
        for ext in ["*.parquet", "*.pq", "*.csv"]:
            for file in self.config.root_path.rglob(ext):
                try:
                    # Extract symbol from path or filename
                    symbol = file.stem
                    if symbol not in self._symbol_map:
                        self._symbol_map[symbol] = str(file)
                        # Read metadata
                        if file.suffix in [".parquet", ".pq"]:
                            df = pd.read_parquet(file)
                        else:
                            df = pd.read_csv(file, nrows=1)
                        self._metadata[symbol] = {
                            "file": str(file),
                            "rows": len(df) if file.suffix in [".parquet", ".pq"] else "unknown",
                            "columns": list(df.columns),
                            "date_range": (df.index.min(), df.index.max()) if hasattr(df, 'index') and len(df) > 0 else None,
                        }
                except Exception:
                    continue

    def get_bars(
        self,
        symbols: list[str],
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
        frequency: DataFrequency = DataFrequency.DAILY,
        adjust: AdjustType = AdjustType.FORWARD,
    ) -> dict[str, pd.DataFrame]:
        """Get bars from local cache."""
        del frequency, adjust
        if not self._connected:
            self.connect()

        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
        results = {}

        for symbol in symbols:
            if symbol not in self._symbol_map:
                continue

            try:
                file_path = self._symbol_map[symbol]
                df = self._read_cache_file(file_path)

                # Filter by date range。用局部变量而不是改写 start / end：
                # 后者会把第一个 tz-aware 标的的时区带出循环，之后与 naive
                # 索引比较会抛 TypeError，并被下面的 except 静默跳过。
                query_start, query_end = start, end
                if getattr(df.index, "tz", None) is not None:
                    if query_start.tz is None:
                        query_start = query_start.tz_localize(df.index.tz)
                    if query_end.tz is None:
                        query_end = query_end.tz_localize(df.index.tz)

                mask = (df.index >= query_start) & (df.index <= query_end)
                df = df.loc[mask]

                if not df.empty:
                    # Ensure standard columns
                    required = ["open", "high", "low", "close", "volume"]
                    if all(c in df.columns for c in required):
                        results[symbol] = df[required + (["amount"] if "amount" in df.columns else [])]

            except Exception as e:
                print(f"Error reading {symbol}: {e}")
                continue

        return results

    def get_latest_bar(self, symbols: list[str]) -> dict[str, Bar]:
        """Get latest bar from cache."""
        results = {}
        for symbol in symbols:
            if symbol not in self._symbol_map:
                continue
            try:
                file_path = self._symbol_map[symbol]
                df = self._read_cache_file(file_path)

                if not df.empty:
                    last = df.iloc[-1]
                    results[symbol] = Bar(
                        symbol=symbol,
                        datetime=last.name if hasattr(last, 'name') else df.index[-1],
                        open=float(last["open"]),
                        high=float(last["high"]),
                        low=float(last["low"]),
                        close=float(last["close"]),
                        volume=float(last["volume"]),
                        amount=float(last.get("amount", 0)),
                    )
            except Exception:
                continue

        return results

    def write_bars(
        self,
        data: dict[str, pd.DataFrame],
        frequency: DataFrequency = DataFrequency.DAILY,
        adjust: AdjustType = AdjustType.FORWARD,
    ) -> dict[str, bool]:
        """Write bars to cache (incremental update)."""
        del frequency, adjust
        if not self._connected:
            self.connect()

        results = {}
        self._contract_violations = {}
        use_parquet = self.config.parquet and self._can_use_parquet()
        for symbol, df in data.items():
            try:
                # Ensure datetime index
                if not isinstance(df.index, pd.DatetimeIndex):
                    if "datetime" in df.columns:
                        df = df.set_index("datetime")
                    elif "date" in df.columns:
                        df = df.set_index("date")

                # Sort and deduplicate
                df = df.sort_index()
                df = df[~df.index.duplicated(keep='last')]

                # Data-contract gate (plan 5.3): opt-in via config/feature flag.
                if self._should_enforce_contract():
                    violations = self._check_contract(df)
                    if violations:
                        self._contract_violations[symbol] = violations
                        try:
                            from quant.common.monitoring import record_data_quality

                            record_data_quality(
                                "bars.ohlcv", "contract_violation", len(violations)
                            )
                        except Exception:
                            pass
                        print(
                            f"Contract violation for {symbol}: "
                            + "; ".join(violations)
                        )
                        results[symbol] = False
                        continue

                # Partition path
                safe_symbol = symbol.replace(".", "_").replace("/", "_")
                suffix = ".parquet" if use_parquet else ".csv"
                file_path = self.config.root_path / f"{safe_symbol}{suffix}"

                # Read existing and merge
                if file_path.exists():
                    existing = self._read_cache_file(str(file_path))
                    if not isinstance(existing.index, pd.DatetimeIndex):
                        if "datetime" in existing.columns:
                            existing = existing.set_index("datetime")
                        elif "date" in existing.columns:
                            existing = existing.set_index("date")
                    df = pd.concat([existing, df]).sort_index()
                    df = df[~df.index.duplicated(keep='last')]

                # Write
                if use_parquet:
                    df.to_parquet(file_path, compression=self.config.compression)
                else:
                    out = df.copy()
                    out.index.name = "date"
                    out.to_csv(file_path)
                self._symbol_map[symbol] = str(file_path)
                results[symbol] = True
            except Exception as e:
                print(f"Error writing {symbol}: {e}")
                results[symbol] = False

        return results

    @staticmethod
    def _can_use_parquet() -> bool:
        """True when a parquet engine is importable."""
        try:
            import pyarrow  # noqa: F401
        except Exception:
            pass
        else:
            return True
        try:
            import fastparquet  # noqa: F401
        except Exception:
            return False
        else:
            return True

    @staticmethod
    def _read_cache_file(file_path: str) -> pd.DataFrame:
        """Read a cached parquet/CSV file into a DataFrame with a date index."""
        if file_path.endswith((".parquet", ".pq")):
            df = pd.read_parquet(file_path)
        else:
            df = pd.read_csv(file_path)
            for col in ("datetime", "date"):
                if col in df.columns:
                    df[col] = pd.to_datetime(df[col])
        if not isinstance(df.index, pd.DatetimeIndex):
            if "datetime" in df.columns:
                df = df.set_index("datetime")
            elif "date" in df.columns:
                df = df.set_index("date")
        return df

    def incremental_update(
        self,
        symbols: list[str],
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
    ) -> dict[str, int]:
        """Incremental update: only fetch and write new data."""
        del start_date, end_date
        # This would integrate with other providers to fetch new data
        # and write incrementally to cache
        return dict.fromkeys(symbols, 0)

    def get_fundamentals(
        self,
        symbols: list[str],
        fields: list[str],
        report_date: str | pd.Timestamp,
    ) -> dict[str, FundamentalData]:
        """Get fundamentals from cache."""
        del symbols, fields, report_date
        # Similar to bars but for fundamental data
        return {}

    def get_trading_calendar(
        self,
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
    ) -> list[pd.Timestamp]:
        """Get trading calendar from cache."""
        # Try to read from cache
        cal_file = self.config.root_path / "trading_calendar.parquet"
        if cal_file.exists():
            df = pd.read_parquet(cal_file)
            dates = pd.to_datetime(df["date"]).tolist()
            start = pd.Timestamp(start_date)
            end = pd.Timestamp(end_date)
            return [d for d in dates if start <= d <= end]
        return []

    def get_cache_stats(self) -> dict[str, Any]:
        """Get cache statistics."""
        total_files = len(list(self.config.root_path.rglob("*.parquet")))
        total_size = sum(f.stat().st_size for f in self.config.root_path.rglob("*.parquet"))
        return {
            "total_symbols": len(self._symbol_map),
            "total_files": total_files,
            "total_size_mb": total_size / (1024 * 1024),
            "root_path": str(self.config.root_path),
        }

    def cleanup_old_data(self, max_age_days: int | None = None) -> int:
        """Remove old data beyond max age."""
        max_age = max_age_days or self.config.max_cache_age_days
        cutoff = pd.Timestamp.now() - pd.Timedelta(days=max_age)
        removed = 0

        for symbol, file_path in list(self._symbol_map.items()):
            path = Path(file_path)
            if path.stat().st_mtime < cutoff.timestamp():
                path.unlink()
                del self._symbol_map[symbol]
                if symbol in self._metadata:
                    del self._metadata[symbol]
                removed += 1

        return removed
