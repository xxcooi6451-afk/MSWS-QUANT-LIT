"""P0-C 后续：现金调整事件（注资/撤资/对账差异），只追加不改历史。"""
import pytest

from quant.common.errors import LedgerViolation
from quant.ledger.ledger import Ledger
from quant.ledger.port import CashAdjustmentEvent


def test_apply_cash_adjustment_positive_and_negative():
    led = Ledger(1e5)
    led.apply_cash_adjustment(CashAdjustmentEvent(delta=5000.0, reason="注资"))
    led.apply_cash_adjustment(CashAdjustmentEvent(delta=-2000.0, reason="撤资"))
    assert led.snapshot()["cash"] == pytest.approx(103000.0)
    adjs = led.cash_adjustments()
    assert len(adjs) == 2
    assert adjs[0].delta == 5000.0 and adjs[0].reason == "注资"
    assert adjs[1].delta == -2000.0


def test_cash_adjustment_requires_reason_and_nonzero_delta():
    with pytest.raises(ValueError):
        CashAdjustmentEvent(delta=1.0, reason="")
    with pytest.raises(ValueError):
        CashAdjustmentEvent(delta=0.0, reason="x")


def test_negative_adjustment_cannot_overdraw():
    led = Ledger(1e5)
    with pytest.raises(LedgerViolation):
        led.apply_cash_adjustment(CashAdjustmentEvent(delta=-100001.0, reason="撤资过头"))
    assert led.snapshot()["cash"] == pytest.approx(1e5)
    assert led.cash_adjustments() == []
