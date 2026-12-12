"""P0-C: LedgerPort 抽象接口 + CorrectionEvent（IFC §3.12 / §10）。

- LedgerPort: backtest / paper / live 账本必须满足的最小接口（结构性）。
- FillLike: apply_fill 入参的最小属性集。
- CorrectionEvent: 纠错事件——只追加冲正、禁止原地修改历史 fill。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from quant.exceptions import ConfigurationError, LedgerViolation


@runtime_checkable
class FillLike(Protocol):
    @property
    def security_id(self) -> str: ...

    @property
    def side(self) -> str: ...

    @property
    def quantity(self) -> int: ...

    @property
    def fill_price(self) -> float: ...

    @property
    def commission(self) -> float: ...


@runtime_checkable
class LedgerPort(Protocol):
    def apply_fill(self, fill: FillLike) -> None: ...
    def mark_to_market(self, security_id: str, price: float,
                       date: str | None = None) -> None: ...
    def snapshot(self) -> dict[str, Any]: ...
    def equity_curve(self) -> list[dict[str, Any]]: ...


@dataclass(frozen=True)
class CorrectionEvent:
    """纠错事件：引用被纠正的 fill_id，语义为一次反向冲正成交。"""
    corrects: str
    security_id: str
    side: str
    quantity: int
    fill_price: float
    commission: float
    reason: str

    def __post_init__(self) -> None:
        if not self.corrects:
            raise LedgerViolation("CorrectionEvent 必须引用被纠正的 fill_id")
        if not self.reason:
            raise LedgerViolation("CorrectionEvent 必须携带 reason")
        if self.side not in ("buy", "sell"):
            raise LedgerViolation(f"未知 side: {self.side!r}")


@dataclass(frozen=True)
class CashAdjustmentEvent:
    """现金增减事件（注资/撤资/对账差异），只追加不改历史（IFC §10）。"""
    delta: float
    reason: str

    def __post_init__(self) -> None:
        if not self.reason:
            raise ConfigurationError("CashAdjustmentEvent 必须携带 reason")
        if float(self.delta) == 0.0:
            raise ConfigurationError("CashAdjustmentEvent delta 不能为 0")
        object.__setattr__(self, "delta", float(self.delta))
