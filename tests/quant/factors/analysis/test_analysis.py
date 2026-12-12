"""Tests for the factor analysis toolkit."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.exceptions import ConfigurationError
from quant.factors.analysis import (
    AlphaDecayAnalyzer,
    CrowdingAnalyzer,
    ICAnalyzer,
    OrthogonalityChecker,
    TurnoverAnalyzer,
)


def _synthetic(n_days: int = 250, n_symbols: int = 40, seed: int = 7):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n_days, freq="B")
    symbols = [f"S{i:03d}" for i in range(n_symbols)]

    # A factor that partially predicts forward returns + noise factors.
    factor = pd.DataFrame(rng.normal(size=(n_days, n_symbols)), index=dates, columns=symbols)
    noise = pd.DataFrame(rng.normal(size=(n_days, n_symbols)), index=dates, columns=symbols)
    fwd = 0.01 * factor + pd.DataFrame(
        rng.normal(scale=1.0, size=(n_days, n_symbols)), index=dates, columns=symbols
    )
    return dates, symbols, factor, noise, fwd


# -- IC ----------------------------------------------------------------------

def test_ic_analyzer_core_stats() -> None:
    _, _, factor, _, fwd = _synthetic()
    analyzer = ICAnalyzer(fwd, factor)
    res = analyzer.analyze("factor")
    assert res.factor_name == "factor"
    assert -1 <= res.ic_mean <= 1
    assert res.ic_std >= 0
    assert 0 <= res.ic_positive_pct <= 1
    # A genuinely predictive factor should show a positive IC on average.
    assert res.ic_mean > 0


def test_ic_analyzer_compare_factors() -> None:
    _, _, factor, noise, fwd = _synthetic()
    analyzer = ICAnalyzer(fwd, factor)
    a = analyzer.analyze("good")
    b = ICAnalyzer(fwd, noise).analyze("noise")
    table = analyzer.compare_factors({"good": a, "noise": b})
    assert set(table.index) == {"good", "noise"}
    assert "ic_ir" in table.columns


# -- Crowding ----------------------------------------------------------------

def test_crowding_analyzer_scores() -> None:
    rng = np.random.default_rng(3)
    dates = pd.date_range("2023-01-02", periods=300, freq="B")
    factor_returns = pd.DataFrame(
        rng.normal(0, 0.01, (300, 4)), index=dates, columns=["a", "b", "c", "d"]
    )
    risk = pd.DataFrame(rng.normal(0, 0.01, (300, 3)), index=dates, columns=["mkt", "size", "value"])
    analyzer = CrowdingAnalyzer(factor_returns, risk)
    res = analyzer.analyze("a")
    assert 0 <= res.crowding_score <= 1.5
    assert res.warning_level() in {"NONE", "LOW", "MEDIUM", "HIGH"}


def test_crowding_requires_known_factor() -> None:
    rng = np.random.default_rng(4)
    dates = pd.date_range("2023-01-02", periods=100, freq="B")
    fr = pd.DataFrame(rng.normal(size=(100, 3)), index=dates, columns=["x", "y", "z"])
    analyzer = CrowdingAnalyzer(fr)
    with pytest.raises(ValueError):
        analyzer.analyze("missing")


def test_crowding_decrowding_portfolio() -> None:
    rng = np.random.default_rng(5)
    dates = pd.date_range("2023-01-02", periods=200, freq="B")
    fr = pd.DataFrame(rng.normal(0, 0.01, (200, 3)), index=dates, columns=["a", "b", "c"])
    analyzer = CrowdingAnalyzer(fr)
    weights = analyzer.decrowding_portfolio(["a", "b", "c"])
    assert set(weights) <= {"a", "b", "c"}
    assert abs(sum(weights.values()) - 1.0) < 1e-9


# -- Alpha decay -------------------------------------------------------------

def test_alpha_decay_by_horizon() -> None:
    _, _, factor, _, fwd = _synthetic()
    factor_map = {1: factor, 5: factor, 20: factor}
    fwd_map = {1: fwd, 5: fwd, 20: fwd}
    analyzer = AlphaDecayAnalyzer(factor_map, fwd_map, horizons=[1, 5, 20])
    res = analyzer.analyze("factor")
    assert set(res.ic_by_horizon) == {1, 5, 20}
    assert res.optimal_horizon in (1, 5, 20)
    assert res.decay_model in {"exponential", "power_law", "linear",
                               "insufficient_data", "failed"}


# -- Turnover ----------------------------------------------------------------

def test_turnover_analyzer() -> None:
    _, _, factor, _, fwd = _synthetic(n_days=200, n_symbols=30)
    analyzer = TurnoverAnalyzer(factor, fwd, cost_bps=10.0, slippage_bps=5.0)
    res = analyzer.analyze("factor", top_n=10)
    assert res.factor_name == "factor"
    assert res.factor_turnover >= 0
    assert res.optimal_frequency in {1, 5, 10, 20, 60}


# -- Orthogonality -----------------------------------------------------------

def test_orthogonality_detects_redundancy() -> None:
    rng = np.random.default_rng(6)
    dates = pd.date_range("2023-01-02", periods=250, freq="B")
    base = rng.normal(size=250)
    dup = base + rng.normal(scale=0.01, size=250)   # ~identical to base
    indep = rng.normal(size=250)
    fr = pd.DataFrame({"base": base, "dup": dup, "indep": indep}, index=dates)
    checker = OrthogonalityChecker(fr, corr_threshold=0.7)
    report = checker.check()
    assert report.n_factors == 3
    # base and dup must be flagged as redundant.
    flagged = {frozenset((a, b)) for a, b, _ in report.redundant_pairs}
    assert frozenset(("base", "dup")) in flagged
    # Recommended subset should keep at most 2 (drop one of the twins).
    assert len(report.recommended) <= 2
    assert report.avg_abs_corr > 0


def test_orthogonality_vif_and_pca() -> None:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2023-01-02", periods=300, freq="B")
    fr = pd.DataFrame(rng.normal(size=(300, 4)), index=dates, columns=list("abcd"))
    report = OrthogonalityChecker(fr).check()
    assert len(report.vif) == 4
    assert all(v >= 1.0 - 1e-9 for v in report.vif.values())
    assert abs(sum(report.pca_explained) - 1.0) < 1e-6


def test_orthogonality_requires_two_factors() -> None:
    dates = pd.date_range("2023-01-02", periods=50, freq="B")
    fr = pd.DataFrame({"only": np.arange(50.0)}, index=dates)
    with pytest.raises(ConfigurationError):
        OrthogonalityChecker(fr)


def test_orthogonality_report_summary() -> None:
    rng = np.random.default_rng(8)
    dates = pd.date_range("2023-01-02", periods=100, freq="B")
    fr = pd.DataFrame(rng.normal(size=(100, 3)), index=dates, columns=list("xyz"))
    summary = OrthogonalityChecker(fr).check().summary()
    assert summary["n_factors"] == 3
    assert 0 <= summary["pca_pc1_explained"] <= 1
