"""LiveLedger：以外部权威账户为准对账，差异只追加冲正/现金调整（仓库不做实盘接口，
"live" 在此 = 对账语义；可参考 docs/V2.1_Legacy迁移方案.md P2 口径）。"""
from dataclasses import dataclass

import pytest

from quant.common.errors import LedgerViolation
from quant.ledger.live import LiveLedger


@dataclass(frozen=True)
class _Fill:
    security_id: str
    side: str
    quantity: int
    fill_price: float
    commission: float = 0.0


def test_reconcile_noop_when_consistent():
    led = LiveLedger(1e5)
    led.apply_fill(_Fill("a", "buy", 100, 10.0))
    result = led.reconcile({"cash": 1e5 - 1000.0, "positions": {"a": 100}})
    assert result == {"position_corrections": 0, "cash_adjustment": 0.0, "skipped": []}
    assert led.corrections() == [] and led.cash_adjustments() == []


def test_reconcile_position_diff_generates_corrections():
    led = LiveLedger(1e5)
    led.apply_fill(_Fill("a", "buy", 300, 10.0))      # 内部 300 股
    led.apply_fill(_Fill("b", "buy", 100, 5.0))       # b 权威方没有 → 全部冲正
    result = led.reconcile({"cash": 1e5 - 3000.0 - 500.0, "positions": {"a": 100}})
    assert result["position_corrections"] == 2
    corrs = led.corrections()
    assert len(corrs) == 2
    by_sid = {c.security_id: c for c in corrs}
    assert by_sid["a"].side == "sell" and by_sid["a"].quantity == 200
    assert by_sid["b"].side == "sell" and by_sid["b"].quantity == 100
    snap = led.snapshot()
    assert snap["positions"]["a"]["qty"] == 100
    assert snap["positions"]["b"]["qty"] == 0


def test_reconcile_buy_shortfall_uses_last_price():
    led = LiveLedger(1e5)
    led.apply_fill(_Fill("a", "buy", 100, 10.0))
    result = led.reconcile({"cash": 1e5 - 3000.0, "positions": {"a": 300}})
    corr = led.corrections()[-1]
    assert corr.side == "buy" and corr.quantity == 200
    assert corr.fill_price == pytest.approx(10.0)
    assert result["position_corrections"] == 1


def test_reconcile_cash_diff_generates_cash_adjustment():
    led = LiveLedger(1e5)
    result = led.reconcile({"cash": 99500.0, "positions": {}})
    assert result["cash_adjustment"] == pytest.approx(-500.0)
    assert led.cash_adjustments()[-1].delta == pytest.approx(-500.0)
    assert "对账" in led.cash_adjustments()[-1].reason


def test_reconcile_missing_last_price_skips_sell_and_raises_on_buy():
    led = LiveLedger(1e5)
    # 权威方持有但内部完全没有该标的：无法定冲正价 → 卖出方向跳过并报告
    result = led.reconcile({"cash": 1e5, "positions": {"ghost": 100}})
    assert "ghost" in result["skipped"]
    assert result["position_corrections"] == 0
    # buy 方向冲正必然落账需要现金充足：现金不足时抛 LedgerViolation
    led.apply_fill(_Fill("a", "buy", 100, 10.0))
    with pytest.raises(LedgerViolation):
        led.reconcile({"cash": 0.0, "positions": {"a": 10_000_000}})
