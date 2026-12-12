"""Randomised equivalence checks for the vectorised mining hot path.

These are the guards that hand-written example tests did not provide: the
inputs carry NaNs, ties and shape/alignment surprises, which is exactly where
the vectorised rewrites of IC, decay and diversity can silently drift from the
naive formulation they replaced.
"""
from __future__ import annotations

import numpy as np
import pytest

hypothesis = pytest.importorskip("hypothesis", reason="pip install hypothesis")

from typing import TYPE_CHECKING  # noqa: E402

from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from quant.factors.mining.gp_v2.operators.adaptive_controller import (  # noqa: E402
    DiversityMetrics,
)
from quant.factors.mining.ic_evaluator import _compute_decay  # noqa: E402
from quant.factors.mining.purged_cv import scoring_fn_ic  # noqa: E402
from tests.property._equivalence import (  # noqa: E402
    assert_matches_reference,
    frame_case,
    series_case,
    vector_list_case,
)

if TYPE_CHECKING:
    import pandas as pd

_SETTINGS = settings(
    max_examples=50,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)


# ── naive references ──────────────────────────────────────────────────────

def _reference_scoring_fn_ic(factor: pd.DataFrame,
                             returns: pd.DataFrame) -> dict[str, float]:
    """Per-date pandas chain, as originally written."""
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
    return {"ic_mean": ic_mean, "ic_std": ic_std,
            "icir": ic_mean / ic_std if ic_std > 0 else 0.0}


def _reference_decay_frame(factor, forward_returns, lags, approx):
    """Original per-lag pandas formulation for the wide-panel branch."""
    out = {}
    for lag in lags:
        if lag == 0:
            continue
        common = factor.index.intersection(forward_returns.index)
        f = factor.loc[common]
        fw = forward_returns.loc[common].shift(-lag)
        valid = (~(f.isna() | fw.isna())).sum(axis=1)
        ic = f.rank(axis=1).corrwith(fw.rank(axis=1), axis=1)
        ic = ic.where(valid >= 3)
        mean = float(ic.mean()) if not ic.empty else approx
        out[lag] = mean if np.isfinite(mean) else approx
    return out


def _reference_decay_series(factor, forward_returns, lags, approx):
    """Pairwise-complete IC decay, i.e. what the Series branch should do."""
    index = factor.index.intersection(forward_returns.index)
    x = factor.loc[index].to_numpy(dtype=float)
    base = ~np.isnan(x) & ~np.isnan(
        forward_returns.loc[index].to_numpy(dtype=float))
    out = {}
    for lag in lags:
        if lag == 0:
            continue
        shifted = forward_returns.shift(-lag).reindex(index).to_numpy(float)
        valid = base & ~np.isnan(shifted)
        xv, yv = x[valid], shifted[valid]
        if xv.size >= 3:
            xs = xv.std(ddof=1)
            ys = yv.std(ddof=1)
            xs = xs if xs > 1e-12 else 1.0
            ys = ys if ys > 1e-12 else 1.0
            out[lag] = float(np.nanmean(((xv - xv.mean()) / xs) *
                                        ((yv - yv.mean()) / ys)))
        else:
            out[lag] = approx
    return out


def _reference_semantic_diversity(values):
    """Pairwise np.corrcoef over every factor pair, as originally written."""
    if len(values) < 2:
        return 1.0
    corrs = []
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            try:
                if len(values[i]) > 1 and len(values[j]) > 1:
                    corr = np.corrcoef(values[i], values[j])[0, 1]
                    if not np.isnan(corr):
                        corrs.append(abs(corr))
            except Exception:
                # Ragged lengths make corrcoef raise; the original skips.
                continue
    if not corrs:
        return 1.0
    return float(1.0 - np.mean(corrs))


# ── properties ────────────────────────────────────────────────────────────

@given(shape=st.tuples(st.integers(6, 20), st.integers(8, 14)), data=st.data())
@_SETTINGS
def test_scoring_fn_ic_matches_reference(shape, data):
    rows, cols = shape
    factor = data.draw(frame_case(rows=rows, cols=cols))
    returns = data.draw(frame_case(rows=rows, cols=cols))
    assert_matches_reference(scoring_fn_ic, _reference_scoring_fn_ic,
                             factor, returns)


@given(shape=st.tuples(st.integers(4, 15), st.integers(4, 8)), data=st.data())
@_SETTINGS
def test_decay_frame_matches_reference(shape, data):
    rows, cols = shape
    factor = data.draw(frame_case(rows=rows, cols=cols))
    returns = data.draw(frame_case(rows=rows, cols=cols))
    lags = (1, 5)
    assert_matches_reference(_compute_decay, _reference_decay_frame,
                             factor, returns, lags, 0.01)


@given(factor=series_case(), returns=series_case())
@_SETTINGS
def test_decay_series_matches_reference(factor, returns):
    lags = (1, 3)
    assert_matches_reference(_compute_decay, _reference_decay_series,
                             factor, returns, lags, 0.02)


@given(values=vector_list_case())
@_SETTINGS
def test_semantic_diversity_matches_reference(values):
    assert_matches_reference(DiversityMetrics.semantic_diversity,
                             _reference_semantic_diversity, values)


@given(shape=st.tuples(st.integers(6, 15), st.integers(6, 10)), data=st.data())
@_SETTINGS
def test_tie_heavy_panels_still_agree(shape, data):
    """Heavy ties are where rank-based rewrites are most likely to drift."""
    rows, cols = shape
    factor = data.draw(frame_case(rows=rows, cols=cols, ties=True))
    returns = data.draw(frame_case(rows=rows, cols=cols, ties=True))
    assert_matches_reference(scoring_fn_ic, _reference_scoring_fn_ic,
                             factor, returns)
