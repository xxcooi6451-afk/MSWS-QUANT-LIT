"""Contracts for cross-sectional factor diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant.factors.mining.diagnostics import evaluate_factor_diagnostics


def _predictive_panel(n_days: int = 240, n_symbols: int = 12):
    rng = np.random.default_rng(2026)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="B")
    symbols = [f"stock_{i}" for i in range(n_symbols)]
    base_signal = np.linspace(-1.0, 1.0, n_symbols)
    factor = pd.DataFrame(
        np.tile(base_signal, (n_days, 1)), index=dates, columns=symbols
    )
    noise_scale = 0.35
    forward_returns = factor + rng.normal(
        0.0, noise_scale, factor.shape
    )
    return factor, pd.DataFrame(forward_returns, index=dates, columns=symbols)


def test_diagnostics_reports_qlib_and_alphalens_style_metrics():
    factor, forward_returns = _predictive_panel()

    diagnostics = evaluate_factor_diagnostics(factor, forward_returns)

    assert diagnostics.n_periods > 0
    assert diagnostics.validation_n_periods > 0
    assert diagnostics.validation_status == "ok"
    assert 0.0 <= diagnostics.coverage <= 1.0
    assert diagnostics.icir > 0.5
    assert diagnostics.validation_icir > 0.5
    assert diagnostics.quantile_spread > 0.0
    assert diagnostics.monotonicity > 0.5
    assert 0.0 <= diagnostics.turnover <= 1.0
    assert 0.0 <= diagnostics.composite_score <= 100.0

    payload = diagnostics.to_dict()
    expected = {
        "ic_mean",
        "ic_std",
        "icir",
        "t_stat",
        "coverage",
        "quantile_spread",
        "monotonicity",
        "turnover",
        "validation_ic_mean",
        "validation_icir",
        "validation_n_periods",
        "validation_status",
        "composite_score",
    }
    assert expected.issubset(payload)


def test_diagnostics_penalizes_unstable_factors():
    factor, forward_returns = _predictive_panel(n_days=180)
    rng = np.random.default_rng(7)
    noisy_factor = pd.DataFrame(
        rng.normal(size=factor.shape), index=factor.index, columns=factor.columns
    )

    stable = evaluate_factor_diagnostics(factor, forward_returns)
    unstable = evaluate_factor_diagnostics(noisy_factor, forward_returns)

    assert stable.turnover < unstable.turnover
    assert stable.composite_score > unstable.composite_score


def test_diagnostics_rejects_invalid_validation_ratio():
    factor, forward_returns = _predictive_panel(n_days=40, n_symbols=6)

    try:
        evaluate_factor_diagnostics(
            factor, forward_returns, validation_ratio=0.9
        )
    except ValueError as exc:
        assert "validation_ratio" in str(exc)
    else:
        raise AssertionError("expected invalid validation_ratio to raise")
