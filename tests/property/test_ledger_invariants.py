"""Plan 2.5: Hypothesis properties for the A-share cash-pool ledger.

Randomised trade sequences must never break the core invariants:

* ``qty >= 0`` for every position (A 股无做空);
* ``cash >= 0`` (buys are refused when unaffordable);
* ``equity == cash + market_value`` at all times;
* a duplicate ``fill_id`` is a no-op;
* selling more than held raises ``LedgerViolation`` instead of shorting.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

hypothesis = pytest.importorskip("hypothesis", reason="pip install hypothesis")

from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from quant.common.errors import LedgerViolation  # noqa: E402
from quant.ledger.ledger import Ledger  # noqa: E402

_SETTINGS = settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

SYMBOLS = ("600519", "000001", "510300")


@dataclass(frozen=True)
class _Fill:
    """Minimal FillLike implementation for the property tests."""

    security_id: str
    side: str
    quantity: int
    fill_price: float
    commission: float = 0.0
    fill_id: str | None = None


@given(
    trades=st.lists(
        st.tuples(
            st.sampled_from(SYMBOLS),
            st.sampled_from(("buy", "sell")),
            st.integers(min_value=1, max_value=200),
            st.floats(min_value=1.0, max_value=100.0, allow_nan=False),
            st.floats(min_value=0.0, max_value=20.0, allow_nan=False),
        ),
        min_size=0,
        max_size=25,
    )
)
@_SETTINGS
def test_ledger_invariants_hold_under_random_trades(trades):
    ledger = Ledger(cash=1_000_000.0)  # large enough that buys are affordable

    for index, (symbol, side, qty, price, fee) in enumerate(trades):
        fill = _Fill(symbol, side, qty, price, fee)
        try:
            ledger.apply_fill(fill)
        except LedgerViolation:
            continue  # an over-sell is a legitimate rejection, not a corruption
        snap = ledger.snapshot()
        assert snap["cash"] >= -1e-6
        assert all(pos["qty"] >= 0 for pos in snap["positions"].values())
        assert snap["equity"] == pytest.approx(
            snap["cash"] + snap["market_value"], abs=1e-6
        )
        assert snap["unrealized_pnl"] == pytest.approx(
            sum(
                pos["qty"] * (pos["last_price"] - pos["avg_cost"])
                for pos in snap["positions"].values()
            ),
            abs=1e-6,
        )
        assert index < 1000  # guard against runaway loops


@given(
    qty=st.integers(min_value=1, max_value=500),
    price=st.floats(min_value=1.0, max_value=200.0, allow_nan=False),
)
@_SETTINGS
def test_duplicate_fill_id_is_idempotent(qty, price):
    ledger = Ledger(cash=1_000_000.0)
    fill = _Fill("600519", "buy", qty, price, fill_id="f-1")
    assert ledger.apply_fill(fill) is True
    before = ledger.snapshot()

    assert ledger.apply_fill(fill) is False
    assert ledger.snapshot() == before


@given(
    held=st.integers(min_value=1, max_value=300),
    extra=st.integers(min_value=1, max_value=300),
    price=st.floats(min_value=1.0, max_value=200.0, allow_nan=False),
)
@_SETTINGS
def test_oversell_is_rejected_and_never_shorts(held, extra, price):
    ledger = Ledger(cash=1_000_000.0)
    ledger.apply_fill(_Fill("600519", "buy", held, price))
    with pytest.raises(LedgerViolation):
        ledger.apply_fill(_Fill("600519", "sell", held + extra, price))
    assert ledger.snapshot()["positions"]["600519"]["qty"] == held


@given(
    qty=st.integers(min_value=1, max_value=200),
    price=st.floats(min_value=1.0, max_value=200.0, allow_nan=False),
)
@_SETTINGS
def test_full_liquidation_resets_position_bookkeeping(qty, price):
    ledger = Ledger(cash=1_000_000.0)
    ledger.apply_fill(_Fill("600519", "buy", qty, price, commission=5.0))
    ledger.apply_fill(_Fill("600519", "sell", qty, price * 1.1))

    position = ledger.snapshot()["positions"]["600519"]
    assert position["qty"] == 0
    assert position["avg_cost"] == 0.0
    assert position["last_price"] == 0.0
