"""经典因子来源、数据契约与代表性数值行为的回归测试。"""

import numpy as np
import pandas as pd
import pytest

from quant.factors.alpha import ALPHA101, ALPHA158, ALPHA191
from quant.factors.alpha.alternative import ALTERNATIVE_FACTORS
from quant.factors.alpha.classic import get_classic_registry
from quant.factors.alpha.microstructure import MICROSTRUCTURE_FACTORS


def _panel(periods: int = 90) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(20261120)
    dates = pd.date_range("2024-01-01", periods=periods, freq="B")
    columns = ["A", "B", "C", "D"]
    close = pd.DataFrame(
        50 + np.cumsum(rng.normal(0, 0.4, (periods, 4)), axis=0),
        index=dates,
        columns=columns,
    )
    open_ = close.shift(1) * (1 + rng.normal(0, 0.003, close.shape))
    open_.iloc[0] = close.iloc[0]
    high = pd.DataFrame(
        np.maximum(open_.to_numpy(), close.to_numpy())
        * (1 + rng.uniform(0, 0.01, close.shape)),
        index=dates,
        columns=columns,
    )
    low = pd.DataFrame(
        np.minimum(open_.to_numpy(), close.to_numpy())
        * (1 - rng.uniform(0, 0.01, close.shape)),
        index=dates,
        columns=columns,
    )
    volume = pd.DataFrame(
        rng.integers(100_000, 2_000_000, close.shape).astype(float),
        index=dates,
        columns=columns,
    )
    return {
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "vwap": (open_ + high + low + close) / 4,
        "amount": volume * close / 100,
    }


def test_classic_sets_have_independent_sources_and_expected_counts():
    registry = get_classic_registry()

    assert len(registry.all("101")) == 101
    assert len(registry.all("158")) == 158
    assert len(registry.all("191")) == 191
    assert {factor.family for factor in registry.all("101")} == {"alpha101"}
    assert {factor.family for factor in registry.all("158")} == {"qlib158"}
    assert {factor.family for factor in registry.all("191")} == {"gtja191"}
    assert len({factor.id for factor in registry.all()}) == 450


def test_qlib158_distinguishes_raw_inputs_from_signal_features():
    factors = get_classic_registry().all("158")

    assert sum(factor.is_raw_input for factor in factors) == 4
    assert sum(not factor.is_raw_input for factor in factors) == 154
    assert get_classic_registry().coverage("158") == {
        "feature_count": 158,
        "signal_count": 154,
        "raw_input_count": 4,
    }


def test_legacy_alpha_names_remain_templates_not_classic_implementations():
    for factors in (ALPHA101, ALPHA158, ALPHA191):
        assert all(factor.implementation == "expression_template" for factor in factors)
        assert all(factor.source == "parametric_template" for factor in factors)


def test_alpha101_001_matches_independently_written_formula():
    panel = _panel()
    close = panel["close"]
    returns = close.pct_change()
    selected = returns.rolling(20, min_periods=20).std().where(returns < 0, close)
    positions = selected.rolling(5, min_periods=5).apply(
        lambda values: (
            np.nan if np.isnan(values).any() else float(np.argmax(values))
        ),
        raw=True,
    )
    expected = positions.rank(axis=1, method="average", pct=True) - 0.5

    actual = get_classic_registry().get("alpha101_001").compute(panel)

    pd.testing.assert_frame_equal(actual, expected)


def test_gtja191_001_matches_independently_written_formula():
    panel = _panel()
    close = panel["close"]
    log_volume_change = np.log(panel["volume"].where(panel["volume"] > 0)).diff(1)
    x = log_volume_change.rank(axis=1, method="average", pct=True)
    y = ((close - panel["open"]) / panel["open"]).rank(
        axis=1, method="average", pct=True
    )
    expected = -x.rolling(6, min_periods=6).corr(y)

    actual = get_classic_registry().get("gtja191_001").compute(panel)

    pd.testing.assert_frame_equal(actual, expected)


def test_qlib_ma5_matches_rolling_mean_definition():
    panel = _panel()
    close = panel["close"]
    denominator = close + 1e-12 * np.sign(close)
    expected = close.rolling(5, min_periods=5).mean() / denominator

    actual = get_classic_registry().get("qlib158_ma5").compute(panel)

    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize("factor_id", ["alpha101_001", "gtja191_001", "qlib158_ma5"])
def test_representative_classic_factors_do_not_read_future_rows(factor_id):
    panel = _panel()
    factor = get_classic_registry().get(factor_id)

    full = factor.compute(panel)
    prefix = {name: values.iloc[:60].copy() for name, values in panel.items()}
    truncated = factor.compute(prefix)

    pd.testing.assert_frame_equal(truncated, full.iloc[:60])


def test_missing_required_fields_fail_before_computation():
    factor = get_classic_registry().get("gtja191_001")

    with pytest.raises(KeyError, match="volume"):
        factor.compute({"open": _panel()["open"], "close": _panel()["close"]})


def test_all_classic_factors_compute_on_a_complete_panel():
    panel = _panel()

    for factor in get_classic_registry().all():
        result = factor.compute(panel)
        assert result.shape == panel["close"].shape


def test_proxy_templates_are_explicitly_labelled_and_declare_fields():
    for factor in [*ALTERNATIVE_FACTORS, *MICROSTRUCTURE_FACTORS]:
        assert factor.is_proxy is True
        assert factor.source == "ohlcv_proxy"
        assert factor.required_fields
        assert set(factor.required_fields) <= {"open", "high", "low", "close", "volume"}
