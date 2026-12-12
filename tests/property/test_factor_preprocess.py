"""Plan 2.5: Hypothesis properties for cross-sectional factor preprocessing.

``quant/factors/preprocess.py`` powers factor alignment/normalisation, so its
invariants must hold for any cross-section:

* ``winsorize`` keeps the key set, stays inside the original range, and is
  idempotent;
* ``standardize`` yields mean 0 / population std 1 (zeros when degenerate);
* ``neutralize`` residuals are orthogonal to every exposure (and to the intercept).
"""
from __future__ import annotations

import math

import pytest

hypothesis = pytest.importorskip("hypothesis", reason="pip install hypothesis")

from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from quant.factors.preprocess import neutralize, standardize, winsorize  # noqa: E402

_SETTINGS = settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

_VALUES = st.floats(
    min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False
)


def _cross_section(data, n: int) -> dict[str, float]:
    return {f"S{i}": data.draw(_VALUES) for i in range(n)}


@given(n=st.integers(min_value=0, max_value=12), data=st.data())
@_SETTINGS
def test_winsorize_preserves_keys_range_and_is_idempotent(n, data):
    xs = _cross_section(data, n)
    out = winsorize(xs)

    assert set(out) == set(xs)
    if xs:
        assert min(out.values()) >= min(xs.values()) - 1e-9
        assert max(out.values()) <= max(xs.values()) + 1e-9
    assert winsorize(out) == pytest.approx(out)


@given(n=st.integers(min_value=0, max_value=12), data=st.data())
@_SETTINGS
def test_standardize_is_unit_mean_zero_std(n, data):
    xs = _cross_section(data, n)
    out = standardize(xs)

    assert set(out) == set(xs)
    if len(xs) < 2:
        assert all(value == 0.0 for value in out.values())
        return
    values = list(out.values())
    if max(xs.values()) - min(xs.values()) <= 0:
        assert all(value == 0.0 for value in values)
        return
    assert sum(values) / len(values) == pytest.approx(0.0, abs=1e-9)
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    assert math.sqrt(variance) == pytest.approx(1.0, abs=1e-9)


@given(n=st.integers(min_value=3, max_value=12), data=st.data())
@_SETTINGS
def test_neutralize_residual_is_orthogonal_to_exposures(n, data):
    xs = _cross_section(data, n)
    exposure = {symbol: data.draw(_VALUES) for symbol in xs}
    if max(exposure.values()) - min(exposure.values()) <= 1e-9:
        return  # degenerate exposure adds nothing to test

    residual = neutralize(xs, [exposure])
    assert set(residual) == set(xs)

    # With an intercept the residual sums to zero...
    assert sum(residual.values()) == pytest.approx(0.0, abs=1e-8)
    # ...and is orthogonal to the exposure vector.
    dot = sum(residual[symbol] * exposure[symbol] for symbol in residual)
    assert dot == pytest.approx(0.0, abs=1e-7)


@given(n=st.integers(min_value=1, max_value=8), data=st.data())
@_SETTINGS
def test_neutralize_never_invents_symbols(n, data):
    xs = _cross_section(data, n)
    partial = dict(list(xs.items())[: max(n - 1, 0)])
    residual = neutralize(xs, [partial])
    assert set(residual) <= set(xs)
    assert set(residual) <= set(partial) or not partial


@pytest.mark.parametrize(
    ("value", "size"),
    [(0.0, 4), (0.7, 4), (-3.25, 4), (1e6, 4), (0.1, 3)],
)
def test_standardize_constant_cross_section_is_all_zero(value, size):
    # Regression found by the property test: np.mean rounding used to leave a
    # tiny positive std, normalising a constant factor to all ±1.0.
    xs = {f"S{i}": value for i in range(size)}
    assert standardize(xs) == {f"S{i}": 0.0 for i in range(size)}


@pytest.mark.parametrize(
    "xs",
    [
        {"S0": 0.0, "S1": 1.7734693701522341e-53},
        {"S0": 1e6, "S1": math.nextafter(1e6, math.inf)},
    ],
)
def test_standardize_preserves_distinct_values_at_extreme_scales(xs):
    assert list(standardize(xs).values()) == pytest.approx([-1.0, 1.0])
