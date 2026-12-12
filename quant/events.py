from dataclasses import dataclass

from .exceptions import LookAheadViolation

# ── IFC-R3 §1.1 + engine_v2 实际字段对照 ────────────────────────────────────
# IFC §1.1 规定时间字段名；engine_v2 实际 trade dict 字段名。
# 两边都要照顾：既有 IFC 规范字段，也有 engine_v2 dict 的 working name。
# ──────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class SignalEvent:
    """F10 信号事件（frozen）。

    时间不变量：factor_observation_time <= factor_available_time <= signal_time
    （由 integrity.validate_signal 硬校验）。
    engine_v2 实际字段：symbol / direction / signal_time。
    """
    signal_id: str            # F10: signal_id
    run_id: str               # F10: run_id
    security_id: str          # IFC: security_id   (engine_v2: symbol)
    factor_observation_time: str  # F10: 因子观察时点
    factor_available_time: str    # F10: 因子可见时点（PIT）
    signal_time: str          # IFC: signal_time   (T 日收盘时间戳)
    direction: int            # IFC: direction     (+1 买, -1 卖, 0 无信号)
    score: float = 0.0        # F10: 信号强度


@dataclass(frozen=True)
class Order:
    """F10 订单（frozen）。

    时间不变量：signal_time <= submitted_time（相等合法，IFC §30 裁决）。
    engine_v2 实际字段：symbol / direction / signal_time / submitted_time。
    """
    order_id: str             # IFC: order_id（V2 由 engine_v2 内部生成，落地时附于 trade）
    run_id: str               # F10: run_id
    signal_id: str            # F10: 关联 SignalEvent.signal_id
    submitted_time: str       # IFC: submitted_time
    security_id: str          # IFC: security_id   (engine_v2: symbol)
    quantity: int             # IFC: quantity     (engine_v2: shares)
    side: str                 # engine_v2 working name (buy/sell)
    direction: int            # IFC: direction    (+1/-1)
    signal_time: str          # IFC §1.4：signal_time ≤ submitted_time


@dataclass(frozen=True)
class Fill:
    """F10 成交（frozen）。

    时间不变量：submitted_time < fill_time（fill_time <= signal_time → LookAheadViolation）。
    engine_v2 实际字段：date / side / price / shares / fee / fill_time。
    """
    fill_id: str              # F10: fill_id
    run_id: str               # F10: run_id
    order_id: str             # IFC: 关联 Order.order_id
    fill_time: str            # IFC §1.1：fill_time
    fill_price: float         # F10: fill_price（IFC §5 滑点方向）
    quantity: int             # IFC: quantity     (engine_v2: shares)
    commission: float         # IFC: commission   (engine_v2: fee)
    security_id: str          # IFC: security_id   (engine_v2: symbol)
    side: str                 # engine_v2 working name (buy/sell)
    direction: int            # IFC: direction
    submitted_time: str = ""  # IFC §1.4：submitted_time < fill_time
    signal_time: str = ""     # IFC §1.4：signal_time ≤ submitted_time
    source: str = "execution" # F10: 来源（execution = 引擎撮合，非 reconstructed）


def check_partial_order(signal_time, submitted_time, fill_time, valuation_time):
    """IFC §1.4 时间偏序硬校验：signal ≤ submitted < fill ≤ valuation。

    仅两条严格不等式：
      - submitted_time < fill_time（成交必然晚于提交）
      - fill_time ≤ valuation_time（估值不早于成交）
    注意：signal_time < submitted_time **不**算违规（信号产生即下单合法）。
    """
    if not (signal_time <= submitted_time < fill_time <= valuation_time):
        raise LookAheadViolation(
            f"partial order violated: signal={signal_time} submitted={submitted_time} "
            f"fill={fill_time} valuation={valuation_time}"
        )
