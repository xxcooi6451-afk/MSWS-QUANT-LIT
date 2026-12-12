"""Position：单标的持仓内部状态（A1 主线，avg-cost FIFO 结算）。

现金守恒：
  buy  : cash -= qty*price + fee
  sell : cash += qty*price - fee
已实现盈亏（净额，含摊入买入费）：
  cost_basis = qty*avg_cost + 买入总费 * (qty/持仓累计量)  —— 比例摊入
  realized += qty*(price - avg_cost) - fee - 按比例摊入的买入费
"""
from dataclasses import dataclass


@dataclass
class Position:
    qty: int = 0
    avg_cost: float = 0.0
    last_price: float = 0.0
    cum_buy_fee: float = 0.0     # 当前持仓建仓费累计（按卖出比例摊还）
    cum_buy_qty: int = 0         # 当前持仓建仓累计量（摊还分母）

    def market_value(self) -> float:
        return self.qty * self.last_price
