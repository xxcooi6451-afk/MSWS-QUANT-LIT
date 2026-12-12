"""Unary and cross-sectional operators in the factor Lisp evaluator.

Only ``neg`` had coverage before: the other seven unary operators and the four
cross-sectional aggregators had never been exercised, so their behaviour was
unverified.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from quant.factors.mining.factor_library.lisp_eval import (
    evaluate_lisp_expression,
    parse,
)


def _eval(expr: str, **data) -> np.ndarray:
    return evaluate_lisp_expression(
        expr, {k: np.asarray(v, dtype=float) for k, v in data.items()})


def test_unary_operators_match_their_expected_math():
    x = np.array([-4.0, 0.25, 9.0])

    assert np.allclose(_eval("(neg close)", close=x), -x)
    assert np.allclose(_eval("(abs close)", close=x), np.abs(x))
    assert np.allclose(_eval("(sqrt close)", close=x), np.sqrt(np.abs(x)))
    assert np.allclose(_eval("(exp close)", close=x), np.exp(np.clip(x, -10, 10)))
    assert np.allclose(_eval("(sin close)", close=x), np.sin(x))
    assert np.allclose(_eval("(cos close)", close=x), np.cos(x))
    assert np.allclose(_eval("(tan close)", close=x), np.tan(x))


def test_log_uses_absolute_value_and_stays_finite_at_zero():
    out = _eval("(log close)", close=np.array([0.0, np.e, -np.e]))

    assert np.isfinite(out).all()
    # |0| + 1e-8 -> log(1e-8); the epsilon keeps it finite instead of -inf.
    assert out[0] == pytest.approx(np.log(1e-8))
    assert out[1] == pytest.approx(1.0, abs=1e-6)
    assert out[2] == pytest.approx(1.0, abs=1e-6)


def test_exp_is_clipped_to_avoid_overflow():
    out = _eval("(exp close)", close=np.array([1000.0]))

    assert np.isfinite(out).all()
    assert out[0] == pytest.approx(np.exp(10.0))


def test_cross_sectional_operators_broadcast_the_aggregate():
    x = np.array([1.0, 2.0, 3.0, 4.0])

    assert np.allclose(_eval("(cs_mean close)", close=x),
                       np.full_like(x, np.mean(x)))
    assert np.allclose(_eval("(cs_std close)", close=x),
                       np.full_like(x, np.std(x)))
    assert np.allclose(_eval("(cs_max close)", close=x),
                       np.full_like(x, np.max(x)))
    assert np.allclose(_eval("(cs_min close)", close=x),
                       np.full_like(x, np.min(x)))


def test_cs_zscore_standardises_across_the_row():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    out = _eval("(cs_zscore close)", close=x)

    assert out.mean() == pytest.approx(0.0, abs=1e-9)
    assert out.std() == pytest.approx(1.0, abs=1e-6)


def test_parse_rejects_malformed_expressions():
    with pytest.raises(ValueError):
        parse("(neg close")          # unbalanced parentheses
    with pytest.raises(ValueError):
        parse("(neg")                # expression ends mid-form
    with pytest.raises(ValueError):
        parse(")")                   # a stray closing paren


def test_parse_tolerates_trailing_closing_parens():
    # Documented quirk: tokens after a complete top-level form are ignored, so a
    # surplus ')' is accepted rather than rejected.
    assert parse("(neg close))") == ["neg", "close"]
