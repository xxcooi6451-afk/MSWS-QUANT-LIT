"""East-Money-aligned CYQ chip distribution engine.

Faithful to the public CYQCalculator logic used by East Money / stock-sdk:
fixed 150 price bins over the lookback window min/max; daily decay by
``(1 - turnover)``; new chips laid as a triangle on ``[low, high]`` peaked at
``(O+H+L+C)/4``; limit locks (high==low) dump into a single bin.

This is a *probability model* of tradable cost distribution — not true
institutional holdings.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

BINS: int = 150
DEFAULT_LOOKBACK: int = 120


@dataclass(frozen=True)
class CyqConfig:
    bins: int = BINS
    lookback: int = DEFAULT_LOOKBACK
    min_accuracy: float = 0.01


@dataclass(frozen=True)
class CyqSnapshot:
    date: str
    prices: np.ndarray          # shape (bins,)
    chips: np.ndarray           # shape (bins,), non-negative mass
    close: float
    turnover: float
    open: float
    high: float
    low: float
    volume: float

    def normalized(self) -> np.ndarray:
        total = float(self.chips.sum())
        if total <= 0:
            return np.zeros_like(self.chips)
        return self.chips / total


def _as_bar(row: Mapping[str, Any]) -> dict[str, float | str]:
    required = ("date", "open", "high", "low", "close")
    missing = [k for k in required if k not in row]
    if missing:
        raise ValueError(f"bar missing fields: {missing}")
    turnover = row.get("turnover")
    if turnover is None:
        turnover = row.get("turnover_rate")
    if turnover is None:
        raise ValueError(
            "bar missing turnover/turnover_rate "
            "(provide fraction in (0,1] or percent; see ensure_turnover)"
        )
    t = float(turnover)
    # Accept percent (e.g. 3.2) or fraction (0.032)
    if t > 1.0:
        t = t / 100.0
    t = min(1.0, max(0.0, t))
    return {
        "date": str(row["date"])[:10],
        "open": float(row["open"]),
        "high": float(row["high"]),
        "low": float(row["low"]),
        "close": float(row["close"]),
        "volume": float(row.get("volume") or 0.0),
        "turnover": t,
    }


def ensure_turnover(
    bars: Sequence[Mapping[str, Any]],
    *,
    float_shares: float | None = None,
) -> list[dict[str, Any]]:
    """Copy bars and fill turnover from volume/float_shares when absent."""
    out: list[dict[str, Any]] = []
    for row in bars:
        item = dict(row)
        if item.get("turnover") is None and item.get("turnover_rate") is None:
            if float_shares is None or float_shares <= 0:
                raise ValueError(
                    "turnover missing and float_shares not provided"
                )
            vol = float(item.get("volume") or 0.0)
            item["turnover"] = min(1.0, vol / float_shares)
        out.append(item)
    return out


def _window_grid(
    window: Sequence[dict[str, float | str]],
    bins: int,
    min_accuracy: float,
) -> tuple[float, float, np.ndarray]:
    hi = max(float(b["high"]) for b in window)
    lo = min(float(b["low"]) for b in window)
    if hi < lo:
        hi, lo = lo, hi
    if abs(hi - lo) < 1e-12:
        hi = lo + min_accuracy
    accuracy = max(min_accuracy, (hi - lo) / (bins - 1))
    prices = lo + accuracy * np.arange(bins, dtype=float)
    return lo, accuracy, prices


def _accumulate_day(
    chips: np.ndarray,
    *,
    lo: float,
    accuracy: float,
    open_: float,
    high: float,
    low: float,
    close: float,
    turnover: float,
) -> np.ndarray:
    """In-place style: return new chip vector after decay + triangle add."""
    out = chips * (1.0 - turnover)
    if turnover <= 0:
        return out

    avg = (open_ + high + low + close) / 4.0
    if high == low or abs(high - low) < 1e-12:
        # Limit lock: dump into the avg bin (East Money uses height factor-1)
        idx = int(np.clip(np.floor((avg - lo) / accuracy), 0, len(out) - 1))
        out[idx] += turnover
        return out

    h_idx = int(np.floor((high - lo) / accuracy))
    l_idx = int(np.ceil((low - lo) / accuracy))
    h_idx = int(np.clip(h_idx, 0, len(out) - 1))
    l_idx = int(np.clip(l_idx, 0, len(out) - 1))
    if l_idx > h_idx:
        l_idx, h_idx = h_idx, l_idx

    height = 2.0 / (high - low)
    for j in range(l_idx, h_idx + 1):
        price = lo + accuracy * j
        if price <= avg:
            denom = avg - low
            dens = height if abs(denom) < 1e-12 else (price - low) / denom * height
        else:
            denom = high - avg
            dens = height if abs(denom) < 1e-12 else (high - price) / denom * height
        dens = max(0.0, float(dens))
        out[j] += dens * turnover
    return out


def compute_cyq_at(
    bars: Sequence[Mapping[str, Any]],
    *,
    config: CyqConfig | None = None,
) -> CyqSnapshot:
    """Compute chip distribution for the *last* bar using the trailing window."""
    cfg = config or CyqConfig()
    if not bars:
        raise ValueError("bars is empty")
    parsed = [_as_bar(b) for b in bars]
    window = parsed[-cfg.lookback:] if cfg.lookback > 0 else parsed
    lo, accuracy, prices = _window_grid(window, cfg.bins, cfg.min_accuracy)
    chips = np.zeros(cfg.bins, dtype=float)
    for bar in window:
        chips = _accumulate_day(
            chips,
            lo=lo,
            accuracy=accuracy,
            open_=float(bar["open"]),
            high=float(bar["high"]),
            low=float(bar["low"]),
            close=float(bar["close"]),
            turnover=float(bar["turnover"]),
        )
    last = window[-1]
    return CyqSnapshot(
        date=str(last["date"]),
        prices=prices,
        chips=chips,
        close=float(last["close"]),
        turnover=float(last["turnover"]),
        open=float(last["open"]),
        high=float(last["high"]),
        low=float(last["low"]),
        volume=float(last["volume"]),
    )


def compute_cyq_series(
    bars: Sequence[Mapping[str, Any]],
    *,
    config: CyqConfig | None = None,
    min_bars: int = 20,
) -> list[CyqSnapshot]:
    """Rolling CYQ snapshots; each day uses its own lookback window grid."""
    cfg = config or CyqConfig()
    parsed = [_as_bar(b) for b in bars]
    out: list[CyqSnapshot] = []
    for i in range(len(parsed)):
        start = 0 if cfg.lookback <= 0 else max(0, i - cfg.lookback + 1)
        window = parsed[start: i + 1]
        if len(window) < min_bars:
            continue
        lo, accuracy, prices = _window_grid(window, cfg.bins, cfg.min_accuracy)
        chips = np.zeros(cfg.bins, dtype=float)
        for bar in window:
            chips = _accumulate_day(
                chips,
                lo=lo,
                accuracy=accuracy,
                open_=float(bar["open"]),
                high=float(bar["high"]),
                low=float(bar["low"]),
                close=float(bar["close"]),
                turnover=float(bar["turnover"]),
            )
        last = window[-1]
        out.append(
            CyqSnapshot(
                date=str(last["date"]),
                prices=prices,
                chips=chips,
                close=float(last["close"]),
                turnover=float(last["turnover"]),
                open=float(last["open"]),
                high=float(last["high"]),
                low=float(last["low"]),
                volume=float(last["volume"]),
            )
        )
    return out


__all__ = [
    "BINS",
    "CyqConfig",
    "CyqSnapshot",
    "DEFAULT_LOOKBACK",
    "compute_cyq_at",
    "compute_cyq_series",
    "ensure_turnover",
]
