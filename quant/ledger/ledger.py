"""Ledger：多标的现金池账本（A1 主线，纯组件）。

设计：docs/superpowers/specs/2026-09-12-a1-ledger-design.md
- qty >= 0（A 股无做空）
- buy 需 qty*price + fee <= cash；sell 需 qty <= 持仓
- mark_to_market 不动现金；平仓后价格残留清零
- snapshot() 返回字段：cash / market_value / equity / realized_pnl /
  unrealized_pnl / positions{sid:{qty,avg_cost,last_price}}
"""
import copy
from typing import Any

from quant.common.errors import LedgerViolation
from quant.ledger.port import (
    CashAdjustmentEvent,
    CorrectionEvent,
    FillLike,
)
from quant.ledger.position import Position

_EPS = 1e-6


class Ledger:
    def __init__(self, cash: float) -> None:
        cash = float(cash)
        if cash < 0:
            raise LedgerViolation(f'初始现金为负: {cash!r}')
        self._cash: float = cash
        self._positions: dict[str, Position] = {}
        self._realized: float = 0.0
        self._curve: list[dict[str, Any]] = []
        self._corrections: list[CorrectionEvent] = []
        self._seen_fill_ids: set[str] = set()
        self._cash_adjustments: list[CashAdjustmentEvent] = []

    # ---- 成交 ----
    def apply_fill(self, fill: FillLike) -> bool:
        price = float(fill.fill_price)
        qty = int(fill.quantity)
        fee = float(fill.commission)
        sid = fill.security_id
        if price <= 0:
            raise LedgerViolation(f'成交价非正: {price!r}')
        if qty <= 0:
            raise LedgerViolation(f'成交量非正: {qty!r}')
        fill_id = getattr(fill, 'fill_id', None)
        if fill_id:
            key = str(fill_id)
            if key in self._seen_fill_ids:
                return False
        pos = self._positions.setdefault(sid, Position())

        if fill.side == 'buy':
            cost = qty * price + fee
            if cost > self._cash + _EPS:
                raise LedgerViolation(
                    f'现金不足: 需 {cost:.4f}，可用 {self._cash:.4f}')
            self._cash -= cost
            total_cost = pos.avg_cost * pos.qty + price * qty
            pos.qty += qty
            pos.avg_cost = total_cost / pos.qty
            pos.cum_buy_fee += fee
            pos.cum_buy_qty += qty
            pos.last_price = price
        elif fill.side == 'sell':
            if qty > pos.qty:
                raise LedgerViolation(
                    '卖出超持仓: %s 卖 %d，持 %d' % (sid, qty, pos.qty))
            fee_portion = 0.0
            if pos.qty and pos.cum_buy_fee:
                fee_portion = pos.cum_buy_fee * qty / pos.qty
            self._realized += qty * (price - pos.avg_cost) - fee - fee_portion
            self._cash += qty * price - fee
            pos.qty -= qty
            pos.cum_buy_fee -= fee_portion
            pos.cum_buy_qty -= qty
            if pos.qty == 0:
                pos.avg_cost = 0.0
                pos.last_price = 0.0
                pos.cum_buy_fee = 0.0
                pos.cum_buy_qty = 0
            else:
                pos.last_price = price
        else:
            raise LedgerViolation(f'未知 side: {fill.side!r}')
        if fill_id:
            self._seen_fill_ids.add(str(fill_id))
        return True

    # ---- 市价 ----
    def mark_to_market(
        self, security_id: str, price: float, date: str | None = None
    ) -> None:
        price = float(price)
        if security_id not in self._positions:
            raise LedgerViolation(f'对未知持仓记市价: {security_id!r}')
        if price <= 0:
            raise LedgerViolation(f'市价非正: {price!r}')
        pos = self._positions[security_id]
        if pos.qty == 0:
            if date is not None:
                self._record_curve(date)
            return
        pos.last_price = price
        if date is not None:
            self._record_curve(date)

    # ---- 读侧 ----
    def _record_curve(self, date: str) -> None:
        mv = sum(p.market_value() for p in self._positions.values())
        self._curve.append({'date': date, 'cash': self._cash,
                            'market_value': mv, 'equity': self._cash + mv})

    def snapshot(self) -> dict[str, Any]:
        mv = sum(p.market_value() for p in self._positions.values())
        positions = {sid: {'qty': p.qty, 'avg_cost': p.avg_cost,
                           'last_price': p.last_price}
                     for sid, p in self._positions.items()}
        unrealized = sum(p.qty * (p.last_price - p.avg_cost)
                         for p in self._positions.values())
        return {'cash': self._cash, 'market_value': mv,
                'equity': self._cash + mv,
                'realized_pnl': self._realized,
                'unrealized_pnl': unrealized,
                'positions': positions}

    def equity_curve(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._curve)

    # ---- 纠错（IFC §3.12：只追加冲正，不改历史）----
    def apply_correction(self, event: CorrectionEvent) -> None:
        if not isinstance(event, CorrectionEvent):
            raise LedgerViolation(
                f'apply_correction 仅接受 CorrectionEvent: {type(event)!r}')
        self.apply_fill(event)
        self._corrections.append(event)

    def corrections(self) -> list[CorrectionEvent]:
        return list(self._corrections)

    def apply_cash_adjustment(self, event: CashAdjustmentEvent) -> None:
        if not isinstance(event, CashAdjustmentEvent):
            raise LedgerViolation(
                f'apply_cash_adjustment 仅接受 CashAdjustmentEvent: {type(event)!r}')
        new_cash = self._cash + event.delta
        if new_cash < -_EPS:
            raise LedgerViolation(
                f'现金调整导致透支: 现金 {self._cash:.4f}, 调整 {event.delta:.4f}')
        self._cash = max(new_cash, 0.0)
        self._cash_adjustments.append(event)

    def cash_adjustments(self) -> list[CashAdjustmentEvent]:
        return list(self._cash_adjustments)
