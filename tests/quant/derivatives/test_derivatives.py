"""Tests for the derivatives pricing and strategy toolkit."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.backtest.strategies.registry import STRATEGIES
from quant.derivatives import (
    bs_greeks,
    bs_price,
    implied_vol,
    put_call_parity_gap,
    realized_vol,
    vol_risk_premium,
)
from quant.exceptions import ConfigurationError

# -- pricing -----------------------------------------------------------------

def test_bs_call_put_parity() -> None:
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
    call = bs_price(S, K, T, r, sigma, "call")
    put = bs_price(S, K, T, r, sigma, "put")
    # C - P = S - K e^{-rT}
    assert np.isclose(call - put, S - K * np.exp(-r * T), atol=1e-8)
    assert np.isclose(put_call_parity_gap(call, put, S, K, T, r), 0.0, atol=1e-8)


def test_bs_price_known_value() -> None:
    # Classic reference value for S=K=100, r=5%, vol=20%, T=1: call ~ 10.4506
    assert np.isclose(bs_price(100, 100, 1.0, 0.05, 0.2, "call"), 10.4506, atol=1e-3)


def test_bs_price_intrinsic_at_expiry() -> None:
    assert bs_price(110, 100, 0.0, 0.05, 0.2, "call") == 10.0
    assert bs_price(90, 100, 0.0, 0.05, 0.2, "put") == 10.0
    assert bs_price(90, 100, 0.0, 0.05, 0.2, "call") == 0.0


def test_bs_greeks_signs() -> None:
    g = bs_greeks(100, 100, 1.0, 0.05, 0.2, "call")
    assert 0 < g.delta < 1
    assert g.gamma > 0
    assert g.vega > 0
    assert g.rho > 0
    gp = bs_greeks(100, 100, 1.0, 0.05, 0.2, "put")
    assert -1 < gp.delta < 0
    assert gp.gamma > 0


def test_implied_vol_round_trip() -> None:
    S, K, T, r, true_sigma = 100.0, 105.0, 0.5, 0.03, 0.25
    price = bs_price(S, K, T, r, true_sigma, "call")
    iv = implied_vol(price, S, K, T, r, "call")
    assert np.isclose(iv, true_sigma, atol=1e-4)


def test_implied_vol_below_intrinsic_raises() -> None:
    with pytest.raises(ConfigurationError):
        implied_vol(0.01, 100, 50, 1.0, 0.05, "call")


def test_bs_rejects_bad_inputs() -> None:
    with pytest.raises(ConfigurationError):
        bs_price(-1, 100, 1.0, 0.05, 0.2, "call")
    with pytest.raises(ConfigurationError):
        bs_price(100, 100, 1.0, 0.05, 0.2, "swaption")


# -- volatility --------------------------------------------------------------

def test_realized_vol_positive() -> None:
    rng = np.random.default_rng(0)
    close = pd.Series(100 + rng.normal(0, 1, 100).cumsum())
    rv = realized_vol(close, window=20)
    assert rv.iloc[:19].isna().all()
    assert (rv.iloc[20:] > 0).all()


def test_vol_risk_premium_sign() -> None:
    idx = pd.date_range("2023-01-02", periods=50, freq="B")
    iv = pd.Series(0.30, index=idx)
    rv = pd.Series(0.20, index=idx)
    vrp = vol_risk_premium(iv, rv)
    assert np.allclose(vrp.to_numpy(), 0.10)


# -- strategies --------------------------------------------------------------

def _vol_bars(n=200, seed=1):
    rng = np.random.default_rng(seed)
    close = 100 + rng.normal(0, 1, n).cumsum()
    iv = 0.20 + rng.normal(0, 0.01, n)
    return [{"close": float(close[i]), "iv": float(iv[i])} for i in range(n)]


def test_vol_arbitrage_signals() -> None:
    bars = _vol_bars()
    sig = STRATEGIES["vol_arbitrage"](bars, {"rv_window": 10, "z_window": 30, "entry_z": 0.5})
    assert len(sig) == len(bars)
    assert set(sig) <= {-1, 0, 1}


def test_vol_arbitrage_requires_iv() -> None:
    bars = [{"close": 100.0} for _ in range(50)]
    with pytest.raises(ValueError):
        STRATEGIES["vol_arbitrage"](bars, {})


def test_basis_signals() -> None:
    rng = np.random.default_rng(2)
    n = 200
    spot = 100 + rng.normal(0, 1, n).cumsum()
    future = spot * (1 + rng.normal(0, 0.002, n))
    bars = [
        {"close": float(future[i]), "spot": float(spot[i]), "days_to_expiry": 30.0}
        for i in range(n)
    ]
    sig = STRATEGIES["basis"](bars, {"z_window": 30, "entry_z": 0.5, "exit_z": 0.3})
    assert len(sig) == n
    assert set(sig) <= {-1, 0, 1}


def test_basis_requires_spot() -> None:
    bars = [{"close": 100.0} for _ in range(50)]
    with pytest.raises(ValueError):
        STRATEGIES["basis"](bars, {})


def test_calendar_spread_signals() -> None:
    rng = np.random.default_rng(3)
    n = 200
    near = 100 + rng.normal(0, 1, n).cumsum()
    far = near + rng.normal(0, 0.5, n)
    bars = [{"near_price": float(near[i]), "far_price": float(far[i])} for i in range(n)]
    sig = STRATEGIES["calendar_spread"](bars, {"z_window": 30, "entry_z": 0.5, "exit_z": 0.3})
    assert len(sig) == n
    assert set(sig) <= {-1, 0, 1}


def test_calendar_spread_requires_prices() -> None:
    bars = [{"close": 100.0} for _ in range(50)]
    with pytest.raises(ValueError):
        STRATEGIES["calendar_spread"](bars, {})


def test_derivatives_strategies_registered() -> None:
    for sid in ("vol_arbitrage", "basis", "calendar_spread"):
        assert sid in STRATEGIES


def test_derivatives_metadata_category() -> None:
    for sid in ("vol_arbitrage", "basis", "calendar_spread"):
        meta = STRATEGIES[sid].METADATA
        assert meta["category"] == "derivatives"
