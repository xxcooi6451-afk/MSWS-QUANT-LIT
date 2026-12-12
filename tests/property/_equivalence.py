"""Harness for "optimised implementation == naive reference".

Written after a real incident: a vectorised rewrite of the IC-decay path was
equivalent for complete panels and **wrong** once NaNs appeared, because two
differently-filtered Series were multiplied positionally.  A hand-written
example test with no NaNs missed it; randomised inputs hit it immediately.

Usage::

    @given(case=frame_case())
    @_SETTINGS
    def test_x(case):
        assert_matches_reference(scoring_fn_ic, _reference_scoring_fn_ic, case)

The failure message carries the generated values, so a counter-example is
replayable by hand rather than being an opaque "not equal".
"""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from hypothesis import strategies as st

DEFAULT_REL = 1e-9
DEFAULT_ABS = 1e-12


def _describe(value: Any) -> str:
    if isinstance(value, (pd.DataFrame, pd.Series)):
        preview = value.to_numpy().ravel()[:6]
        return f"{type(value).__name__}(shape={value.shape}, head={preview!r})"
    if isinstance(value, np.ndarray):
        return f"ndarray(shape={value.shape}, head={value.ravel()[:6]!r})"
    return repr(value)


def _close(got: Any, want: Any, rel: float, abs_: float) -> bool:
    """Structural comparison that tolerates float noise but not shape drift."""
    if isinstance(want, dict):
        if not isinstance(got, dict) or got.keys() != want.keys():
            return False
        return all(_close(got[k], want[k], rel, abs_) for k in want)
    if isinstance(want, (list, tuple)):
        if not isinstance(got, (list, tuple)) or len(got) != len(want):
            return False
        return all(_close(g, w, rel, abs_) for g, w in zip(got, want, strict=False))
    if isinstance(want, (pd.Series, np.ndarray)):
        got_arr = np.asarray(got, dtype=float)
        want_arr = np.asarray(want, dtype=float)
        if got_arr.shape != want_arr.shape:
            return False
        return bool(np.allclose(got_arr, want_arr, rtol=rel, atol=abs_,
                                equal_nan=True))
    try:
        if math.isnan(float(want)) and math.isnan(float(got)):
            return True
    except (TypeError, ValueError):
        pass
    return math.isclose(float(got), float(want), rel_tol=rel, abs_tol=abs_)


def assert_matches_reference(
    optimized: Callable[..., Any],
    reference: Callable[..., Any],
    *args: Any,
    rel: float = DEFAULT_REL,
    abs_: float = DEFAULT_ABS,
    **kwargs: Any,
) -> None:
    """Run both implementations on the same input and compare the results."""
    got = optimized(*args, **kwargs)
    want = reference(*args, **kwargs)
    if not _close(got, want, rel, abs_):
        inputs = ", ".join(_describe(a) for a in args)
        raise AssertionError(
            f"{optimized.__name__} disagrees with {reference.__name__}\n"
            f"  inputs : {inputs}\n"
            f"  got    : {got!r}\n"
            f"  want   : {want!r}"
        )


# ── input strategies ──────────────────────────────────────────────────────

_FINITE = st.floats(min_value=-20.0, max_value=20.0,
                    allow_nan=False, allow_infinity=False)
# A tiny value set forces ties, which is where rank-based code diverges.
_TIED = st.sampled_from([-1.0, 0.0, 1.0, 2.0, 2.0])


def _cell(ties: bool):
    values = _TIED if ties else _FINITE
    # NaNs are offered as one more alternative rather than a weighted choice.
    return st.one_of(st.just(float("nan")), values)


@st.composite
def frame_case(draw, min_rows: int = 4, max_rows: int = 20,
               min_cols: int = 4, max_cols: int = 12, ties: bool = False,
               rows: int | None = None, cols: int | None = None):
    """DataFrame with random NaNs (and optionally heavy ties).

    Pass ``rows`` / ``cols`` to pair two frames on the same shape - the real
    callers align their panels first, and the naive references assume that.
    """
    if rows is None:
        rows = draw(st.integers(min_rows, max_rows))
    if cols is None:
        cols = draw(st.integers(min_cols, max_cols))
    row = st.lists(_cell(ties), min_size=cols, max_size=cols)
    data = draw(st.lists(row, min_size=rows, max_size=rows))
    index = pd.date_range("2023-01-02", periods=rows, freq="B")
    return pd.DataFrame(data, index=index,
                        columns=[f"A{i:03d}" for i in range(cols)])


@st.composite
def series_case(draw, min_len: int = 6, max_len: int = 80, ties: bool = False):
    """1-D Series with random NaNs."""
    length = draw(st.integers(min_len, max_len))
    values = draw(st.lists(_cell(ties), min_size=length, max_size=length))
    index = pd.date_range("2023-01-02", periods=length, freq="B")
    return pd.Series(values, index=index, dtype=float)


@st.composite
def vector_list_case(draw, min_count: int = 2, max_count: int = 6,
                     min_len: int = 4, max_len: int = 30):
    """List of 1-D arrays, deliberately of mixed lengths."""
    count = draw(st.integers(min_count, max_count))
    out = []
    for _ in range(count):
        length = draw(st.integers(min_len, max_len))
        out.append(np.array(
            draw(st.lists(_FINITE, min_size=length, max_size=length)),
            dtype=float))
    return out
