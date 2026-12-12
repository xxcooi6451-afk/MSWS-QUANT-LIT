"""Pure implementations of the original legacy strategy indicators."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import Any, Protocol

from ._base import StrategyMetadata

type Bar = dict[str, float]
type Params = dict[str, Any] | None

# Protocol for signal functions that have both callable and METADATA attribute
class SignalFn(Protocol):
    def __call__(self, bars: list[Bar], params: dict[str, Any] | None) -> list[int]: ...
    METADATA: StrategyMetadata | None


# Legacy signal function type (same signature as new decorated strategies, with METADATA)
class LegacySignalFn(Protocol):
    def __call__(self, bars: list[Bar], params: dict[str, Any] | None) -> list[int]: ...
    METADATA: StrategyMetadata | None


def _sma(values: list[float], window: int) -> list[float]:
    result: list[float] = []
    window_sum = 0.0
    queue: deque[float] = deque()

    for value in values:
        queue.append(value)
        window_sum += value
        if len(queue) > window:
            window_sum -= queue.popleft()
        result.append(window_sum / len(queue) if len(queue) == window else 0.0)

    return result


def _ema(values: list[float], period: int) -> list[float]:
    alpha = 2.0 / (period + 1)
    result: list[float] = []
    previous: float | None = None

    for value in values:
        previous = value if previous is None else previous + (value - previous) * alpha
        result.append(previous)

    return result


def _closes(bars: list[Bar]) -> list[float]:
    return [float(bar["close"]) for bar in bars]


def signals_ma_cross(bars: list[Bar], params: Params) -> list[int]:
    p = params or {}
    closes = _closes(bars)
    short = _sma(closes, int(p.get("short", 20)))
    long = _sma(closes, int(p.get("long", 60)))
    signals: list[int] = []

    for index in range(len(closes)):
        if index == 0:
            signals.append(0)
            continue

        previous_short = short[index - 1]
        previous_long = long[index - 1]
        current_short = short[index]
        current_long = long[index]
        if None in (previous_short, previous_long, current_short, current_long):
            signals.append(0)
        elif previous_short <= previous_long and current_short > current_long:
            signals.append(1)
        elif previous_short >= previous_long and current_short < current_long:
            signals.append(-1)
        else:
            signals.append(0)

    return signals


def signals_macd(bars: list[Bar], params: Params) -> list[int]:
    p = params or {}
    closes = _closes(bars)
    fast = int(p.get("fast", 12))
    slow = int(p.get("slow", 26))
    signal_period = int(p.get("sig", p.get("signal", 9)) or 9)

    fast_ema = _ema(closes, fast)
    slow_ema = _ema(closes, slow)
    dif = [
        current - baseline
        for current, baseline in zip(fast_ema, slow_ema, strict=False)
    ]
    dea = _ema(dif, signal_period)
    signals: list[int] = []

    for index in range(len(closes)):
        if index == 0:
            signals.append(0)
        elif dif[index - 1] <= dea[index - 1] and dif[index] > dea[index]:
            signals.append(1)
        elif dif[index - 1] >= dea[index - 1] and dif[index] < dea[index]:
            signals.append(-1)
        else:
            signals.append(0)

    return signals


def signals_rsi(bars: list[Bar], params: Params) -> list[int]:
    p = params or {}
    closes = _closes(bars)
    period = int(p.get("n", 14))
    low = float(p.get("low", 30))
    high = float(p.get("high", 70))

    if len(closes) < period + 1:
        return [0] * len(closes)

    gains: list[float] = []
    losses: list[float] = []
    for index in range(1, len(closes)):
        change = closes[index] - closes[index - 1]
        gains.append(max(change, 0.0))
        losses.append(max(-change, 0.0))

    signals = [0]
    signals.extend(0 for _ in range(period))
    for index in range(period, len(closes)):
        average_gain = sum(gains[index - period : index]) / period
        average_loss = sum(losses[index - period : index]) / period
        rsi = (
            100.0
            if average_loss == 0
            else 100 - 100 / (1 + average_gain / average_loss)
        )
        if rsi <= low:
            signals.append(1)
        elif rsi >= high:
            signals.append(-1)
        else:
            signals.append(0)

    return signals[: len(closes)]


def signals_kdj(bars: list[Bar], params: Params) -> list[int]:
    p = params or {}
    period = int(p.get("n", 9))
    k_period = int(p.get("m1", 3))
    d_period = int(p.get("m2", 3))

    k_value = 50.0
    d_value = 50.0
    k_values: list[float] = []
    d_values: list[float] = []

    for index, bar in enumerate(bars):
        start = max(0, index - period + 1)
        window = bars[start : index + 1]
        low = min(float(item["low"]) for item in window)
        high = max(float(item["high"]) for item in window)
        close = float(bar["close"])
        rsv = 0.0 if high == low else (close - low) / (high - low) * 100
        k_value = k_value * (k_period - 1) / k_period + rsv / k_period
        d_value = d_value * (d_period - 1) / d_period + k_value / d_period
        k_values.append(k_value)
        d_values.append(d_value)

    signals = [0] * min(len(bars), period + 1)
    for index in range(period + 1, len(bars)):
        if (
            k_values[index - 1] <= d_values[index - 1]
            and k_values[index] > d_values[index]
        ):
            signals.append(1)
        elif (
            k_values[index - 1] >= d_values[index - 1]
            and k_values[index] < d_values[index]
        ):
            signals.append(-1)
        else:
            signals.append(0)

    return signals


def signals_boll(bars: list[Bar], params: Params) -> list[int]:
    p = params or {}
    closes = _closes(bars)
    period = int(p.get("n", 20))
    multiplier = float(p.get("k", 2))
    signals: list[int] = []

    for index, close in enumerate(closes):
        if index + 1 < period:
            signals.append(0)
            continue

        window = closes[index - period + 1 : index + 1]
        middle = sum(window) / period
        variance = sum((value - middle) ** 2 for value in window) / period
        standard_deviation = variance**0.5
        if close < middle - multiplier * standard_deviation:
            signals.append(1)
        elif close > middle + multiplier * standard_deviation:
            signals.append(-1)
        else:
            signals.append(0)

    return signals


def _metadata(
    name: str,
    name_en: str,
    category: str,
    description: str,
    default_params: Params,
    param_ranges: Params,
) -> dict[str, Any]:
    return {
        "name": name,
        "name_en": name_en,
        "category": category,
        "description": description,
        "suitable": [],
        "avoid": [],
        "risk_level": "medium",
        "default_params": default_params,
        "param_ranges": param_ranges,
    }


signals_ma_cross.METADATA = _metadata(  # type: ignore[attr-defined]
    "双均线（legacy）",
    "Moving Average Cross",
    "trend",
    "短期均线上穿或下穿长期均线",
    {"short": 20, "long": 60},
    {},
)
signals_macd.METADATA = _metadata(  # type: ignore[attr-defined]
    "MACD（legacy）",
    "MACD",
    "trend",
    "MACD 快线上穿或下穿信号线",
    {"fast": 12, "slow": 26, "sig": 9},
    {},
)
signals_rsi.METADATA = _metadata(  # type: ignore[attr-defined]
    "RSI",
    "Relative Strength Index",
    "mean_reversion",
    "RSI 跌破低位买入，突破高位卖出",
    {"n": 14, "low": 30, "high": 70},
    {},
)
signals_kdj.METADATA = _metadata(  # type: ignore[attr-defined]
    "KDJ",
    "KDJ",
    "mean_reversion",
    "KDJ 金叉买入，死叉卖出",
    {"n": 9, "m1": 3, "m2": 3},
    {},
)
signals_boll.METADATA = _metadata(  # type: ignore[attr-defined]
    "布林带",
    "Bollinger Bands",
    "mean_reversion",
    "收盘价跌破下轨买入，突破上轨卖出",
    {"n": 20, "k": 2},
    {},
)
