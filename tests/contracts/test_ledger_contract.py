"""IFC-R3 §3.12：状态不可逆契约（Ledger）。

Signal -> Order -> Fill -> Position 只允许向前演进；
Fill 错误用 Correction Event，禁止原地修改（§10 Immutable Data Rule）。
"""
from dataclasses import dataclass

import pytest

from quant.exceptions import LedgerViolation
from quant.ledger.ledger import Ledger
from quant.ledger.port import CorrectionEvent, LedgerPort


@dataclass(frozen=True)
class _Fill:
    security_id: str
    side: str
    quantity: int
    fill_price: float
    commission: float = 0.0


def test_ledger_conforms_to_port():
    """Ledger 必须满足 LedgerPort 结构契约（IFC §3.12 最小接口）。"""
    assert isinstance(Ledger(1e5), LedgerPort)


def test_correction_append_only_and_no_in_place_update():
    """纠错只追加：corrections 单调增长；Ledger 不提供原地改 fill 的口。"""
    led = Ledger(1e5)
    led.apply_fill(_Fill("a", "buy", 100, 10.0))
    assert led.corrections() == []

    corr = CorrectionEvent(corrects="fill-1", security_id="a", side="sell",
                           quantity=100, fill_price=10.0, commission=0.0,
                           reason="成交价错误")
    led.apply_correction(corr)
    first = led.corrections()
    assert len(first) == 1 and first[0] is corr

    led.apply_correction(CorrectionEvent(
        corrects="fill-2", security_id="a", side="buy", quantity=100,
        fill_price=10.0, commission=0.0, reason="二次冲正"))
    second = led.corrections()
    assert len(second) == 2
    assert second[:1] == first  # 历史 correction 不可被改写
    assert first is not second  # 读侧返回副本，外部无法反向篡改内部账本

    # 禁止原地修改历史 fill：不暴露 update/replace/erase 等口
    for forbidden in ("update_fill", "replace_fill", "remove_fill"):
        assert not hasattr(led, forbidden)


def test_correction_must_reference_original_and_carry_reason():
    """CorrectionEvent 必须引用原 fill_id 且携带 reason（§10 审计性）。"""
    with pytest.raises(LedgerViolation):
        CorrectionEvent(corrects="", security_id="a", side="sell",
                        quantity=1, fill_price=1.0, commission=0.0,
                        reason="x")
    with pytest.raises(LedgerViolation):
        CorrectionEvent(corrects="f1", security_id="a", side="sell",
                        quantity=1, fill_price=1.0, commission=0.0,
                        reason="")
    with pytest.raises(LedgerViolation):
        CorrectionEvent(corrects="f1", security_id="a", side="hold",
                        quantity=1, fill_price=1.0, commission=0.0,
                        reason="x")
