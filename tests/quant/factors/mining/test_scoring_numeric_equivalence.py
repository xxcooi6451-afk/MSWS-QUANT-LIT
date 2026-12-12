"""Guard the vectorised IC / diversity paths against the naive reference.

``scoring_fn_ic`` and ``DiversityMetrics.semantic_diversity`` were rewritten
for speed (they were ~56% of a GP v2 mining run).  These tests pin the outputs
to the original per-element implementations so the optimisation cannot drift.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.factors.mining.gp_v2.objectives.base import (
    ICIRObjective,
    StabilityObjective,
    TurnoverObjective,
    _rank_average,
)
from quant.factors.mining.gp_v2.operators.adaptive_controller import (
    DiversityMetrics,
)
from quant.factors.mining.purged_cv import scoring_fn_ic


def _reference_scoring_fn_ic(factor: pd.DataFrame,
                             returns: pd.DataFrame) -> dict[str, float]:
    """The original implementation, kept verbatim as the reference."""
    ics = []
    for date in factor.index:
        f = factor.loc[date].dropna()
        r = returns.loc[date].reindex(f.index).dropna()
        common = f.index.intersection(r.index)
        if len(common) > 10:
            ic = f.loc[common].corr(r.loc[common], method="spearman")
            if not np.isnan(ic):
                ics.append(ic)

    if not ics:
        return {"ic_mean": 0.0, "ic_std": 0.0, "icir": 0.0}

    ics = np.array(ics)
    ic_mean = float(np.mean(ics))
    ic_std = float(np.std(ics, ddof=1))
    icir = ic_mean / ic_std if ic_std > 0 else 0.0
    return {"ic_mean": ic_mean, "ic_std": ic_std, "icir": icir}


def _panel(n_days=40, n_assets=30, nan_ratio=0.1, seed=11):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n_days, freq="B")
    assets = [f"A{i:03d}" for i in range(n_assets)]
    factor = pd.DataFrame(rng.standard_normal((n_days, n_assets)),
                          index=dates, columns=assets)
    returns = pd.DataFrame(rng.standard_normal((n_days, n_assets)) * 0.01,
                           index=dates, columns=assets)
    mask_f = rng.random((n_days, n_assets)) < nan_ratio
    mask_r = rng.random((n_days, n_assets)) < nan_ratio
    factor = factor.mask(mask_f)
    returns = returns.mask(mask_r)
    return factor, returns


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_scoring_fn_ic_matches_reference(seed):
    factor, returns = _panel(seed=seed)
    got = scoring_fn_ic(factor, returns)
    want = _reference_scoring_fn_ic(factor, returns)
    assert got.keys() == want.keys()
    for key in want:
        assert got[key] == pytest.approx(want[key], rel=1e-9, abs=1e-12)


def test_scoring_fn_ic_handles_disjoint_and_thin_dates():
    """No overlapping assets, or too few, must yield the zero result."""
    dates = pd.date_range("2023-01-02", periods=3, freq="B")
    factor = pd.DataFrame(np.ones((3, 12)), index=dates,
                          columns=[f"A{i}" for i in range(12)])
    returns = pd.DataFrame(np.ones((3, 12)), index=dates,
                           columns=[f"B{i}" for i in range(12)])
    assert scoring_fn_ic(factor, returns) == {
        "ic_mean": 0.0, "ic_std": 0.0, "icir": 0.0}


def test_scoring_fn_ic_ignores_constant_rows():
    """A flat factor row has no rank variance -> skipped, as before."""
    dates = pd.date_range("2023-01-02", periods=2, freq="B")
    columns = [f"A{i}" for i in range(15)]
    factor = pd.DataFrame([np.ones(15), np.arange(15, dtype=float)],
                          index=dates, columns=columns)
    returns = pd.DataFrame(
        [np.arange(15, dtype=float), np.arange(15, dtype=float)],
        index=dates, columns=columns)
    got = scoring_fn_ic(factor, returns)
    want = _reference_scoring_fn_ic(factor, returns)
    assert got["ic_mean"] == pytest.approx(want["ic_mean"], rel=1e-9, abs=1e-12)


def test_scoring_fn_ic_details_are_opt_in():
    factor, returns = _panel(seed=19)

    standard = scoring_fn_ic(factor, returns)
    detailed = scoring_fn_ic(factor, returns, include_details=True)

    assert set(standard) == {"ic_mean", "ic_std", "icir"}
    assert detailed["n_periods"] > 1
    assert detailed["t_stat"] == pytest.approx(
        detailed["icir"] * np.sqrt(detailed["n_periods"])
    )
    for key in standard:
        assert detailed[key] == pytest.approx(standard[key])


def _reference_semantic_diversity(values):
    """Pairwise np.corrcoef over every factor pair, as originally written."""
    if len(values) < 2:
        return 1.0
    n = len(values)
    corrs = []
    for i in range(n):
        for j in range(i + 1, n):
            try:
                if len(values[i]) > 1 and len(values[j]) > 1:
                    corr = np.corrcoef(values[i], values[j])[0, 1]
                    if not np.isnan(corr):
                        corrs.append(abs(corr))
            except Exception:
                # Ragged lengths make np.corrcoef raise; the original skips
                # the pair rather than aligning it.
                continue
    if not corrs:
        return 1.0
    return float(1.0 - np.mean(corrs))


@pytest.mark.parametrize("seed", [1, 2])
def test_semantic_diversity_matches_pairwise_reference(seed):
    rng = np.random.default_rng(seed)
    values = [rng.standard_normal(150) for _ in range(9)]
    got = DiversityMetrics.semantic_diversity(values)
    want = _reference_semantic_diversity(values)
    assert got == pytest.approx(want, rel=1e-9, abs=1e-12)


def test_semantic_diversity_with_perfectly_correlated_and_constant_rows():
    base = np.linspace(-2.0, 2.0, 120)
    values = [base, base * 3.0, np.full(120, 0.5), base[::-1].copy()]
    got = DiversityMetrics.semantic_diversity(values)
    want = _reference_semantic_diversity(values)
    assert got == pytest.approx(want, rel=1e-9, abs=1e-12)


def test_semantic_diversity_ragged_lengths_fall_back_correctly():
    rng = np.random.default_rng(5)
    values = [rng.standard_normal(80), rng.standard_normal(95),
              rng.standard_normal(80)]
    got = DiversityMetrics.semantic_diversity(values)
    want = _reference_semantic_diversity(values)
    assert got == pytest.approx(want, rel=1e-9, abs=1e-12)


def test_semantic_diversity_edge_cases():
    assert DiversityMetrics.semantic_diversity([]) == 1.0
    assert DiversityMetrics.semantic_diversity([np.ones(5)]) == 1.0
    # Single-element vectors never contribute a correlation.
    assert DiversityMetrics.semantic_diversity([np.ones(1), np.ones(1)]) == 1.0


# --- GP objective functions ---------------------------------------------

def _reference_icir(factor_values, returns, min_periods=20):
    """Verbatim copy of the original ICIRObjective.compute body."""
    if len(factor_values) < min_periods:
        return 0.0
    try:
        factor_series = pd.Series(factor_values)
        returns_series = pd.Series(returns)
        ic = factor_series.rank().corr(returns_series.rank(), method="spearman")
        return float(ic) if not np.isnan(ic) else 0.0
    except Exception:
        return 0.0


def _reference_turnover(factor_values):
    """Verbatim copy of the original TurnoverObjective.compute body."""
    if len(factor_values) < 2:
        return 1.0
    try:
        factor_series = pd.Series(factor_values)
        rank_corr = factor_series.rank().autocorr(lag=1)
        if np.isnan(rank_corr):
            return 1.0
        return float(max(1.0 - rank_corr, 0.0))
    except Exception:
        return 1.0


@pytest.mark.parametrize("seed", [21, 22, 23])
def test_icir_objective_matches_reference(seed):
    rng = np.random.default_rng(seed)
    factor_values = rng.standard_normal(200)
    returns = rng.standard_normal(200) * 0.01
    got = ICIRObjective().compute(factor_values, returns)
    want = _reference_icir(factor_values, returns)
    assert got == pytest.approx(want, rel=1e-9, abs=1e-12)


def test_icir_objective_with_nans_matches_reference():
    rng = np.random.default_rng(31)
    factor_values = rng.standard_normal(180)
    returns = rng.standard_normal(180) * 0.01
    factor_values[rng.random(180) < 0.15] = np.nan
    returns[rng.random(180) < 0.15] = np.nan
    got = ICIRObjective().compute(factor_values, returns)
    want = _reference_icir(factor_values, returns)
    assert got == pytest.approx(want, rel=1e-9, abs=1e-12)


def test_icir_objective_short_and_degenerate_inputs():
    obj = ICIRObjective()
    assert obj.compute(np.arange(3, dtype=float), np.arange(3, dtype=float)) == 0.0
    flat = np.ones(60)
    assert obj.compute(flat, np.arange(60, dtype=float)) == 0.0
    assert obj.compute(
        np.arange(60, dtype=float), np.arange(60, dtype=float)
    ) == pytest.approx(_reference_icir(np.arange(60, dtype=float),
                                       np.arange(60, dtype=float)), rel=1e-9)


@pytest.mark.parametrize("seed", [41, 42])
def test_turnover_objective_matches_reference(seed):
    rng = np.random.default_rng(seed)
    factor_values = rng.standard_normal(150)
    got = TurnoverObjective().compute(factor_values, rng.standard_normal(150))
    want = _reference_turnover(factor_values)
    assert got == pytest.approx(want, rel=1e-9, abs=1e-12)


def test_turnover_objective_with_nans_matches_reference():
    rng = np.random.default_rng(43)
    factor_values = rng.standard_normal(150)
    factor_values[rng.random(150) < 0.2] = np.nan
    got = TurnoverObjective().compute(factor_values, rng.standard_normal(150))
    want = _reference_turnover(factor_values)
    assert got == pytest.approx(want, rel=1e-9, abs=1e-12)


def test_turnover_objective_edge_cases():
    obj = TurnoverObjective()
    assert obj.compute(np.array([1.0]), np.array([1.0])) == 1.0
    assert obj.compute(np.ones(30), np.ones(30)) == 1.0


@pytest.mark.parametrize("n", [1, 2, 7, 64, 333])
def test_rank_average_matches_scipy_rankdata(n):
    from scipy import stats

    rng = np.random.default_rng(n)
    for values in (rng.standard_normal(n),
                   np.round(rng.standard_normal(n), 1),   # many ties
                   np.ones(n),                            # one tie group
                   np.arange(n, dtype=float)):
        assert np.array_equal(_rank_average(np.ascontiguousarray(values)),
                              stats.rankdata(values))


# --- StabilityObjective rolling correlation -----------------------------

def _reference_stability(factor_values, returns, window=60, min_periods=20):
    """Verbatim copy of the original StabilityObjective.compute body."""
    if len(factor_values) < min_periods:
        return 0.0
    try:
        factor_series = pd.Series(factor_values)
        returns_series = pd.Series(returns)
        rolling_ic = factor_series.rolling(
            window, min_periods=min_periods).corr(returns_series)
        ic_values = rolling_ic.dropna().values
        if len(ic_values) == 0:
            return 0.0
        ic_mean = np.mean(ic_values)
        ic_std = np.std(ic_values)
        if abs(ic_mean) < 1e-8:
            return 0.0
        return float(1.0 - min(ic_std / abs(ic_mean), 1.0))
    except Exception:
        return 0.0


@pytest.mark.parametrize("seed", [51, 52, 53])
def test_stability_objective_matches_reference(seed):
    rng = np.random.default_rng(seed)
    factor_values = rng.standard_normal(320)
    returns = rng.standard_normal(320) * 0.01
    obj = StabilityObjective()
    got = obj.compute(factor_values, returns)
    want = _reference_stability(factor_values, returns)
    assert got == pytest.approx(want, rel=1e-9, abs=1e-12)


def test_stability_objective_with_nans_matches_reference():
    rng = np.random.default_rng(54)
    factor_values = rng.standard_normal(300)
    returns = rng.standard_normal(300) * 0.01
    factor_values[rng.random(300) < 0.12] = np.nan
    returns[rng.random(300) < 0.12] = np.nan
    obj = StabilityObjective()
    got = obj.compute(factor_values, returns)
    want = _reference_stability(factor_values, returns)
    assert got == pytest.approx(want, rel=1e-9, abs=1e-12)


def test_stability_objective_short_input_and_custom_window():
    obj = StabilityObjective({"window": 10, "min_periods": 5})
    rng = np.random.default_rng(55)
    factor_values = rng.standard_normal(40)
    returns = rng.standard_normal(40) * 0.01
    got = obj.compute(factor_values, returns)
    want = _reference_stability(factor_values, returns, window=10, min_periods=5)
    assert got == pytest.approx(want, rel=1e-9, abs=1e-12)
    assert StabilityObjective().compute(np.arange(4, dtype=float),
                                        np.arange(4, dtype=float)) == 0.0
