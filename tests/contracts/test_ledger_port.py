"""P0-C: LedgerPort 抽象与 CorrectionEvent 契约。"""
from dataclasses import dataclass

import pytest

from quant.exceptions import LedgerViolation
from quant.ledger.ledger import Ledger
from quant.ledger.port import CorrectionEvent, FillLike, LedgerPort


@dataclass(frozen=True)
class _Fill:
    security_id: str
    side: str
    quantity: int
    fill_price: float
    commission: float = 0.0


def test_ledger_satisfies_port():
    assert isinstance(Ledger(1e5), LedgerPort)


def test_fill_like_protocol():
    assert isinstance(_Fill("a", "buy", 100, 10.0), FillLike)

    class Bad:
        pass

    assert not isinstance(Bad(), FillLike)


def test_apply_correction_reverses_fill():
    led = Ledger(1e5)
    led.apply_fill(_Fill("a", "buy", 100, 10.0, commission=1.0))
    snap0 = led.snapshot()
    assert snap0["positions"]["a"]["qty"] == 100
    assert snap0["cash"] == pytest.approx(1e5 - 1001.0)

    corr = CorrectionEvent(corrects="fill-1", security_id="a",
                           side="sell", quantity=100, fill_price=10.0,
                           commission=0.0, reason="成交价错误")
    led.apply_correction(corr)
    snap = led.snapshot()
    assert snap["positions"]["a"]["qty"] == 0
    assert snap["cash"] == pytest.approx(1e5 - 1.0)
    assert len(led.corrections()) == 1


def test_correction_requires_reference_and_reason():
    with pytest.raises(LedgerViolation):
        CorrectionEvent(corrects="", security_id="a", side="sell",
                        quantity=1, fill_price=1.0, commission=0.0,
                        reason="")
    with pytest.raises(LedgerViolation):
        CorrectionEvent(corrects="f1", security_id="a", side="sell",
                        quantity=1, fill_price=1.0, commission=0.0,
                        reason="")


def test_correction_validation_delegates_to_fill_rules():
    led = Ledger(1e5)
    with pytest.raises(Exception):
        led.apply_correction(CorrectionEvent(
            corrects="f1", security_id="a", side="sell", quantity=100,
            fill_price=10.0, commission=0.0, reason="x"))
