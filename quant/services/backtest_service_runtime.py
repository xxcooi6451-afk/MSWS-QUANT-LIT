"""Quant-owned compatibility adapter for the backtest service runtime."""

from __future__ import annotations

import re
from typing import Any

from quant.backtest.strategies.legacy import signals_ma_cross
from quant.data.providers.tencent import default_daily_klines

_MARKET_PREFIX = re.compile(r"^(?:sh|sz|hk|bj)")
_SIX_DIGITS = re.compile(r"^\d{6}$")


def _norm_code(code: str) -> str:
    """Normalize a market symbol while preserving the deploy/core.py contract."""
    value = code.strip().lower()
    if _MARKET_PREFIX.match(value):
        return value
    if value.isdigit():
        if _SIX_DIGITS.fullmatch(value):
            if value[0] in "48" or value.startswith("92"):
                return "bj" + value
            if value[:3] in {"000", "001", "002", "399"} or value.startswith(
                ("300", "301", "302")
            ):
                return "sz" + value
            if value[0] in "569" or value[:3] in {"688", "689"}:
                return "sh" + value
            return "sz" + value
        return "hk" + value.zfill(5)
    return value


class _RuntimeCoreAdapter:
    """Expose only the legacy runtime methods required by BacktestService."""

    @staticmethod
    def norm_code(code: str) -> str:
        return _norm_code(code)

    @staticmethod
    def signals_ma(closes: list[float], short: int, long: int) -> list[int]:
        bars: list[dict[str, float]] = [{"close": close} for close in closes]
        return signals_ma_cross(bars, {"short": short, "long": long})  # type: ignore[no-any-return]

    @staticmethod
    def tencent_klines(code: str, start: str, end: str) -> list[dict[str, Any]]:
        return default_daily_klines(code, start, end)  # type: ignore[no-any-return]


_core = _RuntimeCoreAdapter()
