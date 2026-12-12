"""Tests for factor-friendly CYQ row exports."""
from __future__ import annotations

import numpy as np
import pytest

from quant.chips.engine import CyqConfig, CyqSnapshot, compute_cyq_series
from quant.chips.factors import bars_to_factor_rows, series_factor_rows
from quant.chips.metrics import derive_metrics
from quant.chips.peaks import detect_peaks, peak_migration
from quant.chips.phase import classify_phase


def _snapshot(
    day: int,
    *,
    close: float = 10.0,
    chips: list[float] | None = None,
) -> CyqSnapshot:
    return CyqSnapshot(
        date=f"2024-01-{day:02d}",
        prices=np.array([9.0, 10.0, 11.0]),
        chips=np.array(chips if chips is not None else [0.2, 0.5, 0.3]),
        close=close,
        turnover=0.02,
        open=close,
        high=close + 0.5,
        low=close - 0.5,
        volume=1_000_000.0,
    )


def _bars(count: int = 4) -> list[dict[str, float | str]]:
    return [
        {
            "date": f"2024-01-{day:02d}",
            "open": 10.0,
            "high": 10.5,
            "low": 9.5,
            "close": 10.0 + day * 0.01,
            "volume": 1_000_000.0,
            "turnover": 0.02,
        }
        for day in range(1, count + 1)
    ]


def test_series_factor_rows_map_metrics_and_peaks() -> None:
    snap = _snapshot(1)

    rows = series_factor_rows([snap])

    assert len(rows) == 1
    row = rows[0]
    metrics = derive_metrics(snap)
    peaks = detect_peaks(snap)
    assert row["date"] == snap.date
    assert row["close"] == snap.close
    assert row["winner"] == metrics["profit_ratio"]
    assert row["avg_cost"] == metrics["avg_cost"]
    assert row["conc70"] == metrics["concentration70"]
    assert row["conc90"] == metrics["concentration90"]
    assert row["asr"] == metrics["asr"]
    assert row["ckdp"] == metrics["ckdp"]
    assert row["ckdw"] == metrics["ckdw"]
    assert row["cbw"] == metrics["cbw"]
    assert row["peak_price"] == peaks[0].price
    assert row["peak_mass"] == peaks[0].mass_ratio
    assert row["n_peaks"] == len(peaks)
    assert row["peak_slope_pct"] is None
    assert row["phase"] is None
    assert row["phase_confidence"] is None
    assert row["phase_score"] is None


def test_series_factor_rows_use_bounded_phase_history() -> None:
    snapshots = [_snapshot(day, close=10.0 + day * 0.1) for day in range(1, 5)]

    rows = series_factor_rows(snapshots, phase_window=3)

    assert all(row["phase"] is None for row in rows[:2])
    for index in (2, 3):
        history = snapshots[index - 2:index + 1]
        expected_phase = classify_phase(history)
        expected_migration = peak_migration(history, lookback=len(history))
        assert rows[index]["phase"] == expected_phase.phase
        assert rows[index]["phase_confidence"] == expected_phase.confidence
        assert rows[index]["phase_score"] == expected_phase.scores.get(
            expected_phase.phase
        )
        assert rows[index]["peak_slope_pct"] == expected_migration["slope_pct"]


def test_series_factor_rows_preserve_empty_chip_unknowns() -> None:
    row = series_factor_rows([_snapshot(1, chips=[0.0, 0.0, 0.0])])[0]

    assert row["winner"] is None
    assert row["avg_cost"] is None
    assert row["conc70"] is None
    assert row["conc90"] is None
    assert row["peak_price"] is None
    assert row["peak_mass"] is None
    assert row["n_peaks"] == 0
    assert row["phase"] is None


@pytest.mark.parametrize("phase_window", [1, 3])
def test_bars_to_factor_rows_forward_windows(phase_window: int) -> None:
    bars = _bars()
    config = CyqConfig(bins=16, lookback=20)

    rows = bars_to_factor_rows(
        bars,
        config=config,
        min_bars=1,
        phase_window=phase_window,
    )
    snapshots = compute_cyq_series(bars, config=config, min_bars=1)

    assert rows == series_factor_rows(snapshots, phase_window=phase_window)
    assert len(rows) == len(bars)


def test_bars_to_factor_rows_accept_empty_input() -> None:
    assert bars_to_factor_rows([]) == []
