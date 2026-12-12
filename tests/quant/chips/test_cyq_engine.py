"""Unit tests for CYQ chip engine / peaks / phase."""
from __future__ import annotations

import numpy as np

from quant.chips.engine import (
    CyqConfig,
    compute_cyq_at,
    compute_cyq_series,
    ensure_turnover,
)
from quant.chips.metrics import derive_metrics
from quant.chips.peaks import detect_peaks, morphology
from quant.chips.phase import classify_phase
from quant.chips.report import build_chip_report


def _bar(date, o, h, low, c, vol, turnover):
    return {
        "date": date,
        "open": o,
        "high": h,
        "low": low,
        "close": c,
        "volume": vol,
        "turnover": turnover,
    }


def test_ensure_turnover_from_float_shares():
    bars = [{"date": "2024-01-02", "open": 10, "high": 11, "low": 9,
             "close": 10.5, "volume": 1_000_000}]
    out = ensure_turnover(bars, float_shares=10_000_000)
    assert abs(out[0]["turnover"] - 0.1) < 1e-9


def _dated_bars(n: int, factory):
    from datetime import date, timedelta
    d0 = date(2024, 1, 2)
    out = []
    i = 0
    while len(out) < n:
        d = d0 + timedelta(days=i)
        i += 1
        if d.weekday() >= 5:
            continue
        out.append(factory(d.isoformat(), len(out)))
    return out


def test_limit_lock_dumps_single_bin():
    # Flat price series (一字板 style days)
    bars = _dated_bars(
        26, lambda d, _: _bar(d, 10, 10, 10, 10, 1e6, 0.05)
    )
    snap = compute_cyq_at(bars, config=CyqConfig(lookback=120, bins=150))
    # Almost all mass near 10
    peak_i = int(np.argmax(snap.chips))
    assert abs(snap.prices[peak_i] - 10.0) < 0.15
    assert float(snap.normalized()[peak_i]) > 0.5


def test_full_turnover_clears_history():
    early = _dated_bars(
        20, lambda d, _: _bar(d, 8, 8.5, 7.5, 8, 1e6, 0.02)
    )
    late = early + [_bar("2024-06-01", 20, 21, 19, 20, 1e6, 1.0)]
    snap = compute_cyq_at(late, config=CyqConfig(lookback=120))
    below_15 = float(snap.normalized()[snap.prices < 15].sum())
    assert below_15 < 0.15


def test_profit_ratio_bounds():
    bars = _dated_bars(
        27, lambda d, i: _bar(d, 10, 10.5, 9.5, 10 + i * 0.01, 1e6, 0.03)
    )
    snap = compute_cyq_at(bars)
    m = derive_metrics(snap)
    assert m["profit_ratio"] is not None
    assert 0.0 <= m["profit_ratio"] <= 1.0
    assert m["avg_cost"] is not None
    assert m["concentration90"] is not None


def test_histogram_sums_to_one():
    bars = _dated_bars(
        28, lambda d, _: _bar(d, 10, 11, 9, 10.2, 1e6, 0.04)
    )
    snap = compute_cyq_at(bars)
    assert abs(float(snap.normalized().sum()) - 1.0) < 1e-6


def test_double_peak_morphology_synthetic():
    low = _dated_bars(
        15, lambda d, _: _bar(d, 10, 10.2, 9.8, 10, 1e6, 0.08)
    )
    high = _dated_bars(
        15, lambda d, _: _bar(d, 20, 20.2, 19.8, 20, 1e6, 0.08)
    )
    # shift high dates forward
    from datetime import date, timedelta
    shifted = []
    d0 = date(2024, 6, 3)
    j = 0
    for b in high:
        while True:
            d = d0 + timedelta(days=j)
            j += 1
            if d.weekday() < 5:
                shifted.append({**b, "date": d.isoformat()})
                break
    snap = compute_cyq_at(low + shifted, config=CyqConfig(lookback=120))
    peaks = detect_peaks(snap, min_prominence=0.01)
    morph = morphology(peaks, snap)
    assert morph["n_peaks"] >= 1
    assert morph["primary"] is not None


def test_phase_deterministic_on_flat_series():
    bars = _dated_bars(
        40, lambda d, _: _bar(d, 10, 10.3, 9.7, 10.0, 1e6, 0.02)
    )
    series = compute_cyq_series(bars, config=CyqConfig(lookback=60), min_bars=15)
    result = classify_phase(series)
    assert result.phase in {
        "accumulate", "wash", "markup", "distribute", "unknown",
    }
    assert 0.0 <= result.confidence <= 1.0
    assert set(result.scores) >= {"accumulate", "wash", "markup", "distribute"}


def test_build_chip_report_ok():
    bars = _dated_bars(
        40, lambda d, _: _bar(d, 12, 12.5, 11.5, 12.1, 2e6, 0.03)
    )
    report = build_chip_report(bars, code="sz000001")
    assert report["ok"] is True
    assert report["phase"]["phase"] in {
        "accumulate", "wash", "markup", "distribute", "unknown",
    }
    assert report["metrics"]["avg_cost"] is not None
