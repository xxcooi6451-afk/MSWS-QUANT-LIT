"""Tests for gp_v2 extended evaluation metrics.

These cover three latent bugs fixed while wiring extended metrics into the
auto-mining pipeline:
  - beta_neutral: undefined ``market_ret`` in the rolling neutralisation
  - turnover_capacity: per-row Series assigned through a boolean mask
  - CapacityEstimate: a field declaration lost to a merged line
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from quant.factors.mining.gp_v2.extended_eval import (
    analyze_crowding_overlap,
    analyze_tail_performance,
    analyze_tiered_returns,
    analyze_turnover_capacity,
    compute_beta_neutral_ic,
)
from quant.factors.mining.gp_v2.extended_eval.tail_metrics import _evt_var
from quant.factors.mining.gp_v2.extended_eval.turnover_capacity import (
    CapacityEstimate,
)


def _panels(n=260, m=40, seed=7, signal=True):
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2021-01-01", periods=n, freq="D")
    assets = [f"A{i:03d}" for i in range(m)]
    prices = np.cumprod(1 + rng.randn(n, m) * 0.02, axis=0) * 100
    close = pd.DataFrame(prices, index=dates, columns=assets)
    volume = pd.DataFrame(rng.randint(1e5, 1e6, (n, m)), index=dates, columns=assets)
    factor = -close.rolling(10).mean()
    if signal:
        fwd = (-0.6 * factor.pct_change()) + rng.randn(n, m) * 0.008
    else:
        fwd = pd.DataFrame(rng.randn(n, m) * 0.01, index=dates, columns=assets)
    return close, volume, factor, pd.DataFrame(fwd, index=dates, columns=assets)


# --- CapacityEstimate dataclass shape ---


def test_capacity_estimate_has_cost_field():
    fields = list(CapacityEstimate.__dataclass_fields__)
    for name in (
        "max_aum",
        "daily_capacity",
        "turnover_at_capacity",
        "cost_at_capacity_bps",
        "utilization",
    ):
        assert name in fields


# --- turnover capacity ---


def test_turnover_capacity_runs_without_axis_error():
    close, volume, factor, _ = _panels()
    result = analyze_turnover_capacity(factor, close, volume)
    assert result is not None
    assert np.isfinite(result.avg_turnover)
    assert result.turnover_series is None or len(result.turnover_series) > 0
    assert np.isfinite(result.capacity.max_aum)
    assert np.isfinite(result.capacity.cost_at_capacity_bps)


def test_turnover_capacity_weights_are_neutral_per_row():
    """Long/short weights should sum to zero on each date."""
    from quant.factors.mining.gp_v2.extended_eval.turnover_capacity import (
        _compute_factor_weights,
    )

    close, _, factor, _ = _panels(n=60, m=20)
    w = _compute_factor_weights(factor)
    # Skip the rolling warm-up window where the factor is all-NaN
    valid = factor.notna().sum(axis=1) >= 4
    w = w.loc[valid]
    row_sums = w.sum(axis=1).abs()
    assert (row_sums < 1e-9).all()
    # On usable dates gross exposure is normalised to 1
    gross = w.abs().sum(axis=1)
    assert np.allclose(gross, 1.0, atol=1e-9)


# --- beta neutral ---


def test_beta_neutral_ic_runs_without_name_error():
    close, _, factor, fwd = _panels()
    result = compute_beta_neutral_ic(factor, fwd)
    assert result is not None
    assert np.isfinite(result.neutral_icir)
    assert np.isfinite(result.avg_beta)


def test_beta_neutral_accepts_explicit_market_returns():
    from quant.factors.mining.gp_v2.extended_eval import BetaNeutralConfig

    close, _, factor, fwd = _panels()
    market = fwd.mean(axis=1)
    result = compute_beta_neutral_ic(
        factor, fwd, config=BetaNeutralConfig(market_returns=market)
    )
    assert result is not None
    assert np.isfinite(result.neutral_icir)


def test_beta_neutral_vectorised_path_matches_reference():
    """The rolling cov/var fast path must equal the per-asset OLS loop."""
    from quant.factors.mining.gp_v2.extended_eval import BetaNeutralConfig
    from quant.factors.mining.gp_v2.extended_eval import beta_neutral as bn

    close, _, factor, fwd = _panels(n=200, m=30, seed=13)
    cfg = BetaNeutralConfig()
    fast = compute_beta_neutral_ic(factor, fwd, cfg)

    w = cfg.regression_window
    market = fwd.mean(axis=1)
    ics = []
    for i in range(w, len(factor)):
        ic, _ = bn._rolling_regression_neutral(
            factor.iloc[i - w : i],
            fwd.iloc[i - w : i],
            market.iloc[i - w : i],
            factor.iloc[i].dropna(),
            fwd.iloc[i].dropna(),
            cfg,
            precomputed_betas=None,
        )
        if ic is not None and not np.isnan(ic):
            ics.append(ic)
    ref_mean = float(np.mean(ics))
    ref_std = float(np.std(ics, ddof=1))
    ref_icir = ref_mean / ref_std if ref_std > 0 else 0.0

    assert abs(fast.neutral_ic_mean - ref_mean) < 1e-9
    assert abs(fast.neutral_ic_std - ref_std) < 1e-9
    assert abs(fast.neutral_icir - ref_icir) < 1e-9


def test_beta_neutral_precomputed_betas_equivalent_per_asset():
    """Vectorised betas equal OLS slopes asset-by-asset (incl. clipping)."""
    from quant.factors.mining.gp_v2.extended_eval import BetaNeutralConfig

    close, _, factor, fwd = _panels(n=180, m=25, seed=17)
    cfg = BetaNeutralConfig()
    w = cfg.regression_window
    i = 140
    fw = fwd.iloc[i - w : i]
    market = fwd.mean(axis=1)
    mw = market.iloc[i - w : i]

    ols = {}
    for a in fw.columns:
        X = np.column_stack([np.ones(len(mw)), mw.values])
        slope = np.linalg.lstsq(X, fw[a].values, rcond=None)[0][1]
        ols[a] = float(np.clip(slope, *cfg.beta_clip_range))

    rb = (
        fwd.rolling(w)
        .cov(market)
        .div(market.rolling(w).var(), axis=0)
        .iloc[i - 1]
        .clip(*cfg.beta_clip_range)
    )
    for a in fw.columns:
        assert abs(ols[a] - float(rb[a])) < 1e-9, a


# --- tiered returns ---


def test_tiered_returns_produces_quantiles():
    close, _, factor, fwd = _panels()
    tiered = analyze_tiered_returns(factor, fwd)
    assert isinstance(tiered, dict) and tiered
    first = tiered[min(tiered.keys())]
    assert len(first.quantile_stats) >= 2
    assert np.isfinite(first.ls_return)


def _reference_tiered(factor, fwd, cfg):
    """Replicate the original per-quantile mask loop for cross-checking."""
    nq = cfg.n_quantiles
    out = {}
    for period in cfg.forward_periods:
        pr = fwd.shift(-period).iloc[:-period]
        fp = factor.iloc[:-period]
        qr = {q: [] for q in range(1, nq + 1)}
        for d in fp.index:
            fv = fp.loc[d].dropna()
            rv = pr.loc[d].dropna()
            common = fv.index.intersection(rv.index)
            if len(common) < cfg.min_periods:
                continue
            fv = fv[common]
            rv = rv[common]
            try:
                lab = pd.qcut(fv, nq, labels=False, duplicates="drop") + 1
            except ValueError:
                lab = pd.cut(fv.rank(method="first"), nq, labels=False) + 1
            for q in range(1, nq + 1):
                m = lab == q
                if m.sum() > 0:
                    qr[q].append(rv[m].mean())
        out[period] = qr
    return out


def test_tiered_returns_groupby_matches_mask_loop():
    """The vectorised groupby must reproduce the mask-loop results."""
    from quant.factors.mining.gp_v2.extended_eval import TieredReturnsConfig

    close, _, factor, fwd = _panels(n=220, m=40, seed=23)
    cfg = TieredReturnsConfig()
    fast = analyze_tiered_returns(factor, fwd, cfg)
    ref = _reference_tiered(factor, fwd, cfg)

    for period in cfg.forward_periods:
        for st in fast[period].quantile_stats:
            rv = np.array(ref[period][st.quantile])
            if len(rv) >= cfg.min_periods:
                assert st.count == len(rv), (period, st.quantile)
                assert abs(np.mean(rv) - st.mean_return) < 1e-12
            else:
                # The function emits a zero placeholder below min_periods
                assert st.count == 0


def test_tiered_returns_groupby_handles_ties():
    """Quantile assignment with heavy ties must match the mask loop."""
    from quant.factors.mining.gp_v2.extended_eval import TieredReturnsConfig

    rng = np.random.RandomState(29)
    dates = pd.date_range("2021-01-01", periods=120, freq="D")
    assets = [f"A{i:03d}" for i in range(30)]
    # Heavily discretised factor -> many ties, qcut drops duplicate edges
    factor = pd.DataFrame(
        rng.randint(0, 4, (120, 30)).astype(float), index=dates, columns=assets
    )
    fwd = pd.DataFrame(rng.randn(120, 30) * 0.01, index=dates, columns=assets)

    cfg = TieredReturnsConfig()
    fast = analyze_tiered_returns(factor, fwd, cfg)
    ref = _reference_tiered(factor, fwd, cfg)

    for period in cfg.forward_periods:
        for st in fast[period].quantile_stats:
            rv = np.array(ref[period][st.quantile])
            if len(rv) >= cfg.min_periods:
                assert st.count == len(rv), (period, st.quantile)
                assert abs(np.mean(rv) - st.mean_return) < 1e-12
            else:
                assert st.count == 0


def test_tiered_returns_constant_factor_matches_mask_loop():
    """Degenerate rows match the legacy empty-group behavior."""
    from quant.factors.mining.gp_v2.extended_eval import TieredReturnsConfig

    rng = np.random.RandomState(31)
    dates = pd.date_range("2021-01-01", periods=30, freq="D")
    assets = [f"A{i:03d}" for i in range(20)]
    factor = pd.DataFrame(1.0, index=dates, columns=assets)
    fwd = pd.DataFrame(
        rng.randn(30, 20) * 0.01,
        index=dates,
        columns=assets,
    )
    cfg = TieredReturnsConfig(
        n_quantiles=4,
        forward_periods=[1],
        min_periods=20,
    )

    fast = analyze_tiered_returns(factor, fwd, cfg)[1]
    ref = _reference_tiered(factor, fwd, cfg)[1]

    for st in fast.quantile_stats:
        expected = np.array(ref[st.quantile])
        if len(expected) >= cfg.min_periods:
            assert st.count == len(expected)
            assert st.mean_return == pytest.approx(np.mean(expected))
        else:
            assert st.count == 0


# --- tail metrics ---


def test_tail_metrics_on_cross_sectional_spread():
    close, _, factor, fwd = _panels()
    # Build a long-short spread series (non-degenerate) and analyse it
    fr = factor.rank(axis=1, pct=True)
    long_r = fwd.where(fr >= 0.8).mean(axis=1)
    short_r = fwd.where(fr <= 0.2).mean(axis=1)
    spread = (long_r - short_r).dropna()
    tail = analyze_tail_performance(spread)
    assert tail is not None
    assert len(tail.var_results) >= 1
    assert np.isfinite(tail.max_drawdown)


# --- crowding ---


def test_crowding_requires_peers():
    _, _, factor, _ = _panels()
    single = pd.DataFrame({"f1": factor.mean(axis=1)})
    with pytest.raises(ValueError):
        analyze_crowding_overlap(single, "f1")


def test_crowding_with_peer_factors():
    _, _, factor, _ = _panels()
    panel = pd.DataFrame(
        {
            "f1": factor.mean(axis=1),
            "f2": -factor.mean(axis=1),
            "f3": factor.mean(axis=1).rolling(5).mean(),
        }
    )
    crowd = analyze_crowding_overlap(panel, "f1")
    assert crowd is not None
    assert np.isfinite(crowd.overall_crowding_score)


def test_evt_var_uses_tail_probability_with_positive_shape():
    returns = pd.Series([0.0] * 90 + [0.01] * 9 + [0.5])

    var, xi = _evt_var(returns, tail_prob=0.05)

    assert xi > 0
    assert np.isfinite(var)
    assert var >= 0
