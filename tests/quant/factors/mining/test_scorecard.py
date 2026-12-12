"""Regression tests for the GPv2 factor scorecard assembly."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.factors.mining.gp_v2.extended_eval.scorecard import (
    _daily_spearman_ics,
    generate_factor_scorecard,
)


def test_scorecard_preserves_dimension_order_and_total():
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-01", periods=45, freq="D")
    assets = [f"S{index:02d}" for index in range(12)]
    values = rng.normal(size=(len(dates), len(assets)))
    factor = pd.DataFrame(values, index=dates, columns=assets)
    forward = pd.DataFrame(
        values * 0.02 + rng.normal(0, 0.001, values.shape),
        index=dates,
        columns=assets,
    )

    scorecard = generate_factor_scorecard("probe", factor, forward)
    dimensions = scorecard.dimension_scores

    assert [item.dimension for item in dimensions] == [
        "icir",
        "stability",
        "turnover",
        "decay",
        "crowding",
        "beta_neutral",
        "tail_risk",
    ]
    expected = round(
        sum(item.normalized_score * item.weight for item in dimensions), 2
    )
    assert scorecard.total_score == pytest.approx(expected)

    daily_ics = _daily_spearman_ics(factor, forward)
    assert len(daily_ics) == len(dates)
    assert np.isfinite(daily_ics).all()
