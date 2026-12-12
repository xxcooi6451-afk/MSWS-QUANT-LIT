"""Semantic tests for the market-state factors (market_turnover / up_ratio)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.exceptions import ConfigurationError
from quant.factors.basic_library import compute_library_factor


def _panel():
    dates = pd.date_range("2025-01-01", periods=5, freq="D")
    close = pd.DataFrame(
        {
            "A": [10.0, 11.0, 12.0, 13.0, 14.0],   # up every day after row 0
            "B": [10.0, 9.0, 10.0, 11.0, 12.0],    # down, up, up, up
            "C": [10.0, 10.0, 10.0, 10.0, 10.0],   # flat
        },
        index=dates,
    )
    volume = pd.DataFrame(
        {"A": 100.0, "B": 200.0, "C": 300.0}, index=dates,
    )
    float_shares = pd.DataFrame(100.0, index=dates, columns=["A", "B", "C"])
    return {"close": close, "volume": volume, "float_shares": float_shares}


def test_market_turnover_is_cross_sectional_mean_broadcast():
    panel = _panel()
    out = compute_library_factor("market_turnover", panel)
    # turnover per symbol = volume / float_shares -> A=1, B=2, C=3 -> mean=2
    assert np.allclose(out.to_numpy(), 2.0)
    # market-level: same value across every symbol on a given day
    assert out.nunique(axis=1).eq(1).all()


def test_market_up_ratio_tracks_breadth():
    panel = _panel()
    out = compute_library_factor("market_up_ratio", panel)
    assert out.iloc[0].isna().all()            # 首行无收益数据 -> NaN
    # row1: A up, B down, C flat -> 1/3
    assert np.allclose(out.iloc[1].to_numpy(), 1.0 / 3.0)
    # row2: A up, B up, C flat -> 2/3
    assert np.allclose(out.iloc[2].to_numpy(), 2.0 / 3.0)
    assert out.iloc[1:].nunique(axis=1).eq(1).all()   # 同日横截面同值


def test_turnover_rel_market_is_cross_sectionally_comparable():
    panel = _panel()
    out = compute_library_factor("turnover_rel_market", panel)
    # A=0.5, B=1.0, C=1.5 relative to the market mean of 2.0
    assert np.allclose(out["A"].to_numpy(), 0.5)
    assert np.allclose(out["B"].to_numpy(), 1.0)
    assert np.allclose(out["C"].to_numpy(), 1.5)
    # genuinely cross-sectional: dispersion is non-zero
    assert out.iloc[-1].std() > 0


def test_market_turnover_missing_columns_raises():
    panel = _panel()
    del panel["float_shares"]
    with pytest.raises(ConfigurationError):
        compute_library_factor("market_turnover", panel)


def test_market_up_ratio_missing_close_raises():
    panel = _panel()
    del panel["close"]
    with pytest.raises(ConfigurationError):
        compute_library_factor("market_up_ratio", panel)
