"""quant/backtest/corporate_actions.py

P1-A2：Corporate Action 处理（IFC §5 / P0 §9 扩展）。

涨跌停成交约束现已在执行层建模：engine_v2 与 PortfolioEngine 在撮合前调用
``policies.blocked_by_price_limit``（涨停拦买 / 跌停拦卖，宽度按板块自适应）。
单标的 ``run_next_open`` 未提供 ``code`` 时无法判定板块，此时不建模。
分红复权仍待 P1 补全。

设计原则：
  - 所有 corporate action 通过 PIT record 建模
  - 涨跌停检测在 ExecutionPolicy 层处理（策略对象经 BacktestContext 注入）
  - 复权：SnapshotLoader 返回复权后 bars；engine 本身不处理复权
"""
from dataclasses import dataclass
from typing import Any, Literal

from ..policies import PriceLimitPolicy, check_price_limit

__all__ = [
    "CorporateAction",
    "ActionType",
    "AdjustmentFactor",
    "apply_forward_adjustment",
    "PriceLimitPolicy",
    "check_price_limit",
]

# ── Corporate Action 类型 ─────────────────────────────────────────────────────

ActionType = Literal[
    "dividend",      # 分红
    "split",         # 拆股/合股
    "rights_issue",  # 配股
    "ipo",           # 上市
    "delisting",     # 退市
]


@dataclass(frozen=True)
class CorporateAction:
    """一条 Corporate Action（P1 内存模型）。"""
    code: str
    action_type: ActionType
    ex_date: str           # 除权除息日（action 生效日）
    effective_date: str     # 正式生效日
    value: float           # 分红金额（元/股）或 拆股比例
    currency: str = "CNY"
    announcement_date: str = ""



# ── 复权处理 ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class AdjustmentFactor:
    """复权因子。"""
    code: str
    date: str
    factor: float          # 复权因子（>1 前复权，<1 后复权）


def apply_forward_adjustment(bars: list[dict[str, Any]], factors: list[AdjustmentFactor]) -> list[dict[str, Any]]:
    """应用前复权因子（P1：SnapshotLoader 预计算，此处为验证）。"""
    factor_map = {f.date: f.factor for f in factors}
    adjusted = []
    for bar in bars:
        f = factor_map.get(bar["date"], 1.0)
        adjusted.append({
            **bar,
            "open": round(bar["open"] * f, 3),
            "close": round(bar["close"] * f, 3),
            "high": round(bar["high"] * f, 3),
            "low": round(bar["low"] * f, 3),
        })
    return adjusted
