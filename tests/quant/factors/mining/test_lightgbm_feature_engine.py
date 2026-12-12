"""Numerical contracts for LightGBM feature engineering helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.factors.mining.lightgbm.feature_engine import FeatureEngineer


def _daily(symbol: str, periods: int = 70, start: float = 10.0) -> pd.DataFrame:
    rows = np.arange(periods, dtype=float)
    close = start + rows * 0.2 + np.sin(rows)
    return pd.DataFrame({
        "ts_code": symbol,
        "trade_date": pd.date_range("2025-01-02", periods=periods, freq="B"),
        "open": close - 0.1,
        "high": close + 0.5,
        "low": close - 0.5,
        "close": close,
        "vol": 1_000 + rows * 10,
        "amount": (1_000 + rows * 10) * close,
    })


def _by_identity(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)


def test_volatility_windows_use_their_requested_periods():
    rows = np.arange(70, dtype=float)
    close = 10 + rows * 0.2 + np.sin(rows)
    frame = pd.DataFrame({
        "ts_code": "A",
        "trade_date": pd.date_range("2026-01-01", periods=70, freq="B"),
        "close": close,
        "high": close + 1,
        "low": close - 1,
    })
    original = frame.copy(deep=True)

    result = FeatureEngineer()._volatility_factors(frame)

    for window in (5, 20, 60):
        expected = original["close"].pct_change().rolling(window).std()
        pd.testing.assert_series_equal(
            result[f"volatility_{window}d"], expected, check_names=False,
        )


def test_compute_all_is_grouped_and_independent_of_row_order():
    stock_a = _daily("A", start=10)
    stock_b = _daily("B", start=100)
    combined = pd.concat([stock_a, stock_b], ignore_index=True)
    shuffled = combined.sample(frac=1, random_state=7).reset_index(drop=True)

    actual = _by_identity(FeatureEngineer().compute_all(shuffled))
    expected_a = _by_identity(FeatureEngineer().compute_all(stock_a))
    expected_b = _by_identity(FeatureEngineer().compute_all(stock_b))
    expected = _by_identity(pd.concat([expected_a, expected_b], ignore_index=True))
    columns = [
        "ret_5d", "chg_5d", "obv", "obv_chg_5", "macd", "rsi_14",
        "amihud", "volatility_20d", "mom_60d", "mom_quality",
    ]

    pd.testing.assert_frame_equal(actual[columns], expected[columns])
    first_b = actual["ts_code"].eq("B")
    assert actual.loc[first_b, "chg_5d"].iloc[:5].isna().all()


def test_compute_all_rejects_duplicate_symbol_dates():
    frame = pd.concat([_daily("A", periods=3), _daily("A", periods=3).iloc[[1]]])

    with pytest.raises(ValueError, match="Duplicate"):
        FeatureEngineer().compute_all(frame)


def test_compute_all_includes_lagged_market_breadth():
    stock_a = _daily("A", periods=4, start=10)
    stock_b = _daily("B", periods=4, start=100)
    stock_b["close"] = [100.0, 99.0, 101.0, 102.0]
    frame = pd.concat([stock_a, stock_b], ignore_index=True)

    result = FeatureEngineer(lag=1).compute_all(frame)

    third_date = stock_a["trade_date"].iloc[2]
    third_day = result[result["trade_date"].eq(third_date)]
    assert third_day["up_ratio"].notna().all()
    assert third_day["up_ratio"].eq(0.5).all()


def test_price_change_and_return_have_distinct_semantics():
    frame = _daily("A", periods=8)

    result = FeatureEngineer(lag=1).compute_all(frame)

    source_row = frame.iloc[5]
    previous_close = frame["close"].iloc[0]
    assert result["chg_5d"].iloc[6] == pytest.approx(
        source_row["close"] - previous_close
    )
    assert result["ret_5d"].iloc[6] == pytest.approx(
        source_row["close"] / previous_close - 1
    )


def test_short_horizon_momentum_does_not_duplicate_returns():
    result = FeatureEngineer().compute_all(_daily("A"))

    assert "mom_60d" in result
    for window in (5, 10, 20):
        assert f"mom_{window}d" not in result


def test_compute_all_rejects_infinity_but_allows_missing_market_data():
    invalid = _daily("A", periods=3)
    invalid.loc[1, "close"] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        FeatureEngineer().compute_all(invalid)

    missing = _daily("A", periods=3)
    missing.loc[1, "vol"] = np.nan
    result = FeatureEngineer().compute_all(missing)
    assert len(result) == 3
    assert np.isnan(result.loc[1, "vol"])


@pytest.mark.parametrize("lag", [0, -1, 1.5, True])
def test_feature_lag_must_be_a_positive_integer(lag):
    with pytest.raises(ValueError, match="lag"):
        FeatureEngineer(lag=lag)


def test_compute_all_never_lags_input_label_columns():
    frame = _daily("A", periods=8)
    frame["custom_target"] = np.arange(len(frame), dtype=float) + 100
    frame["label"] = np.arange(len(frame), dtype=float) + 200
    expected = frame[["ts_code", "trade_date", "custom_target", "label"]]

    result = FeatureEngineer(lag=1).compute_all(frame)

    pd.testing.assert_frame_equal(
        result[["ts_code", "trade_date", "custom_target", "label"]],
        expected,
    )


def _daily_basic(daily: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "ts_code": daily["ts_code"].to_numpy(),
        "trade_date": daily["trade_date"].to_numpy(),
        "pe": 10.0,
        "pe_ttm": 11.0,
        "pb": 1.5,
        "total_mv": 20_000.0,
        "circ_mv": 10_000.0,
        "float_share": 10_000.0,
    })


def test_turnover_uses_float_share_units_not_amount_over_volume():
    daily = _daily("A", periods=3)
    basic = _daily_basic(daily)

    result = FeatureEngineer(lag=1).compute_all(daily, basic)

    expected_amount_ratio = daily.loc[0, "amount"] / daily.loc[0, "vol"]
    expected_turnover = daily.loc[0, "vol"] / (10_000.0 * 100.0)
    assert result.loc[1, "amount_per_vol"] == pytest.approx(expected_amount_ratio)
    assert result.loc[1, "turnover"] == pytest.approx(expected_turnover)
    assert result.loc[1, "turnover_rate"] == pytest.approx(expected_turnover * 100)
    assert np.isnan(result.loc[0, "turnover"])


def test_turnover_rate_percentage_is_converted_to_a_fraction():
    daily = _daily("A", periods=3)
    basic = _daily_basic(daily).drop(columns="float_share")
    basic["turnover_rate"] = 2.5

    result = FeatureEngineer(lag=1).compute_all(daily, basic)

    assert result.loc[1, "turnover"] == pytest.approx(0.025)
    assert result.loc[1, "turnover_rate"] == pytest.approx(2.5)


def test_turnover_rate_from_daily_input_is_also_lagged():
    daily = _daily("A", periods=3)
    daily["turnover_rate"] = 2.5

    result = FeatureEngineer(lag=1).compute_all(daily)

    assert np.isnan(result.loc[0, "turnover"])
    assert np.isnan(result.loc[0, "turnover_rate"])
    assert result.loc[1, "turnover"] == pytest.approx(0.025)
    assert result.loc[1, "turnover_rate"] == pytest.approx(2.5)


def _announced_basic() -> pd.DataFrame:
    return pd.DataFrame({
        "ts_code": ["A", "A"],
        "trade_date": ["2024-09-30", "2024-12-31"],
        "end_date": ["2024-09-30", "2024-12-31"],
        "ann_date": ["2025-01-02", "2025-01-07"],
        "pe": [10.0, 20.0],
        "pe_ttm": [11.0, 21.0],
        "pb": [1.0, 2.0],
        "total_mv": [20_000.0, 40_000.0],
        "circ_mv": [100.0, 200.0],
    })


def test_fundamental_alignment_uses_announcement_date_before_lagging():
    daily = _daily("A", periods=5)
    basic = _announced_basic()
    engineer = FeatureEngineer(lag=1)

    aligned = engineer._fundamental_factors(daily.copy(), basic)
    expected_aligned = np.log([101.0, 101.0, 101.0, 201.0, 201.0])
    np.testing.assert_allclose(aligned["log_circ_mv"], expected_aligned)

    result = engineer.compute_all(daily, basic)
    expected_lagged = np.log([101.0, 101.0, 101.0, 201.0])
    assert np.isnan(result.loc[0, "log_circ_mv"])
    np.testing.assert_allclose(result.loc[1:, "log_circ_mv"], expected_lagged)


def test_future_announcement_cannot_change_earlier_fundamental_features():
    daily = _daily("A", periods=5)
    basic = _announced_basic()
    engineer = FeatureEngineer()

    without_future = engineer._fundamental_factors(daily.copy(), basic.iloc[[0]])
    with_future = engineer._fundamental_factors(daily.copy(), basic)
    before_announcement = daily["trade_date"] < pd.Timestamp("2025-01-07")

    pd.testing.assert_frame_equal(
        without_future.loc[before_announcement],
        with_future.loc[before_announcement],
    )


def test_statement_style_basic_data_requires_an_announcement_date():
    daily = _daily("A", periods=3)
    basic = _announced_basic().drop(columns="ann_date")

    with pytest.raises(ValueError, match="announce"):
        FeatureEngineer().compute_all(daily, basic)
