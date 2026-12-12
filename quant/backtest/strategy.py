"""Pluggable strategy signal engine.

The engine delegates strategy discovery and metadata to the unified registry in
``quant/backtest/strategies/registry.py``. The private ``_signals_*`` helpers
remain as compatibility adapters for callers that depended on the legacy
indicator API.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, Union

from quant.exceptions import ConfigurationError

from .strategies import legacy as _legacy
from .strategies.registry import STRATEGIES, strategy_metadata
from .strategies._base import StrategyMetadata, _DecoratedStrategy

# Protocol for signal functions that have both callable and METADATA attribute
class SignalFn(Protocol):
    def __call__(self, bars: list[dict[str, float]], params: dict[str, Any] | None) -> list[int]: ...
    METADATA: StrategyMetadata | None

# Union type for all signal functions (legacy + decorated)
StrategyCallable = Union[SignalFn, _DecoratedStrategy, Callable[[list[dict[str, float]], dict[str, Any] | None], list[int]]]

"""Signal function signature: ``(bars, params) -> signals``."""


def _bars_from_closes(closes: list[float]) -> list[dict[str, Any]]:
    return [{"close": close} for close in closes]


class _LegacyCoreAdapter:
    """Expose the original indicator signatures over pure implementations."""

    @staticmethod
    def signals_ma(closes: list[float], short: int, long: int) -> list[int]:
        return _legacy.signals_ma_cross(
            _bars_from_closes(closes), {"short": short, "long": long}
        )

    @staticmethod
    def signals_macd(
        closes: list[float], fast: int, slow: int, signal_period: int
    ) -> list[int]:
        return _legacy.signals_macd(
            _bars_from_closes(closes),
            {"fast": fast, "slow": slow, "sig": signal_period},
        )

    @staticmethod
    def signals_rsi(
        closes: list[float], period: int, low: float, high: float
    ) -> list[int]:
        return _legacy.signals_rsi(
            _bars_from_closes(closes),
            {"n": period, "low": low, "high": high},
        )

    @staticmethod
    def signals_kdj(
        bars: list[dict[str, Any]], period: int, k_period: int, d_period: int
    ) -> list[int]:
        return _legacy.signals_kdj(
            bars, {"n": period, "m1": k_period, "m2": d_period}
        )

    @staticmethod
    def signals_boll(
        closes: list[float], period: int, multiplier: float
    ) -> list[int]:
        return _legacy.signals_boll(
            _bars_from_closes(closes), {"n": period, "k": multiplier}
        )


_core = _LegacyCoreAdapter()


def _signals_ma_cross(bars: list[dict[str, float]], params: dict[str, Any] | None) -> list[int]:
    p = params or {}
    return _core.signals_ma(
        [bar["close"] for bar in bars],
        int(p.get("short", 20)),
        int(p.get("long", 60)),
    )


def _signals_macd(bars: list[dict[str, float]], params: dict[str, Any] | None) -> list[int]:
    p = params or {}
    return _core.signals_macd(
        [bar["close"] for bar in bars],
        int(p.get("fast", 12)),
        int(p.get("slow", 26)),
        int(p.get("sig", p.get("signal", 9))),
    )


def _signals_rsi(bars: list[dict[str, float]], params: dict[str, Any] | None) -> list[int]:
    p = params or {}
    return _core.signals_rsi(
        [bar["close"] for bar in bars],
        int(p.get("n", 14)),
        float(p.get("low", 30)),
        float(p.get("high", 70)),
    )


def _signals_kdj(bars: list[dict[str, float]], params: dict[str, Any] | None) -> list[int]:
    p = params or {}
    return _core.signals_kdj(
        bars,
        int(p.get("n", 9)),
        int(p.get("m1", 3)),
        int(p.get("m2", 3)),
    )


def _signals_boll(bars: list[dict[str, float]], params: dict[str, Any] | None) -> list[int]:
    p = params or {}
    return _core.signals_boll(
        [bar["close"] for bar in bars],
        int(p.get("n", 20)),
        float(p.get("k", 2)),
    )


# Keep the legacy adapters as the registry entries so callers that patch the
# compatibility core retain the historical signal-injection semantics.
STRATEGIES.update({
    "ma_cross": _signals_ma_cross,
    "macd": _signals_macd,
    "rsi": _signals_rsi,
    "kdj": _signals_kdj,
    "boll": _signals_boll,
})

# These legacy signal functions are wrapped, so we copy their METADATA
_signals_ma_cross.METADATA = _legacy.signals_ma_cross.METADATA  # type: ignore[attr-defined]
_signals_macd.METADATA = _legacy.signals_macd.METADATA  # type: ignore[attr-defined]
_signals_rsi.METADATA = _legacy.signals_rsi.METADATA  # type: ignore[attr-defined]
_signals_kdj.METADATA = _legacy.signals_kdj.METADATA  # type: ignore[attr-defined]
_signals_boll.METADATA = _legacy.signals_boll.METADATA  # type: ignore[attr-defined]
_STRATEGIES: dict[str, StrategyCallable] = {**STRATEGIES}


class StrategyEngine:
    """M1 pluggable signal engine backed by the unified strategy registry."""

    def __init__(self, custom_strategies: dict[str, SignalFn] | None = None):
        self._strategies = {**_STRATEGIES}
        if custom_strategies:
            self._strategies.update(custom_strategies)

    def generate(
        self, bars: list[dict[str, float]], strategy_type: str, params: dict[str, Any] | None
    ) -> list[int]:
        fn = self._strategies.get(strategy_type)
        if fn is None:
            raise ConfigurationError(
                f"不支持的 strategy_type: {strategy_type!r}"
                f"（可用: {list(self._strategies.keys())}）"
            )
        return fn(bars, params)

    def list_strategies(self) -> list[str]:
        return list(self._strategies.keys())


_default_engine: StrategyEngine | None = None


def get_strategy_engine() -> StrategyEngine:
    global _default_engine
    if _default_engine is None:
        _default_engine = StrategyEngine()
    return _default_engine


def generate_signals(
    bars: list[dict[str, float]], strategy_type: str, params: dict[str, Any] | None
) -> list[int]:
    """Backward-compatible helper for BacktestService."""
    return get_strategy_engine().generate(bars, strategy_type, params)


def get_strategy_metadata() -> dict[str, dict[str, Any]]:
    """Return metadata for every strategy in the unified registry."""
    return strategy_metadata()
