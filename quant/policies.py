from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from .exceptions import ConfigurationError


class ExecutionTiming(StrEnum):
    """A2：执行时点枚举（语义详见 EXECUTION_TIMING_SPECS）。"""

    NEXT_OPEN = "next_open"    # T 收盘信号，T+1 开盘价成交（已实现）
    NEXT_CLOSE = "next_close"  # T 收盘信号，T+1 收盘价成交（已实现）
    SAME_CLOSE = "same_close"  # T 收盘信号，T 收盘价成交（已实现）


@dataclass(frozen=True)
class TimingSpec:
    """单个时点的语义目录条目（防未来函数口径的唯一出处）。"""

    timing: ExecutionTiming
    signal_visibility: str  # 信号可见数据上界，恒为 "T_close"（I-T1）
    fill_bar: str           # 成交所在 bar："T+1" / "T"
    price_field: str        # 取价字段："open" / "close"
    implemented: bool       # 是否已被引擎撮合实现


EXECUTION_TIMING_SPECS = {
    ExecutionTiming.NEXT_OPEN: TimingSpec(
        timing=ExecutionTiming.NEXT_OPEN,
        signal_visibility="T_close", fill_bar="T+1",
        price_field="open", implemented=True),
    ExecutionTiming.NEXT_CLOSE: TimingSpec(
        timing=ExecutionTiming.NEXT_CLOSE,
        signal_visibility="T_close", fill_bar="T+1",
        price_field="close", implemented=True),
    ExecutionTiming.SAME_CLOSE: TimingSpec(
        timing=ExecutionTiming.SAME_CLOSE,
        signal_visibility="T_close", fill_bar="T",
        price_field="close", implemented=True),
}


@dataclass(frozen=True)
class ExecutionPolicy:
    timing: object = ExecutionTiming.NEXT_OPEN
    delay_bars: int = 1
    max_wait_bars: int = 10

    def __post_init__(self):
        # timing 归一化：枚举成员或等值字符串均接受，其余构造期即拒绝
        try:
            timing = ExecutionTiming(self.timing)
        except ValueError:
            valid = ", ".join(sorted(t.value for t in ExecutionTiming))
            raise ConfigurationError(
                f"非法执行时点: {self.timing!r}（合法取值: {valid}）") from None
        if self.delay_bars < 1:
            raise ConfigurationError("ExecutionPolicy.delay_bars 必须 >= 1")
        if self.max_wait_bars < 1:
            raise ConfigurationError("ExecutionPolicy.max_wait_bars 必须 >= 1")
        object.__setattr__(self, "timing", timing)


@dataclass(frozen=True)
class CostPolicy:
    fee_rate: float = 0.0003
    slippage_rate: float = 0.001
    fee_rate_sell: float | None = None   # None → 用 fee_rate
    min_fee: float = 0.0
    enforce_t1: bool = False   # 引擎原语默认关；生产 profile 由
                               # resolve_enforce_t1 强制 True（见 backtest_service_config）
    max_order_value_pct: float = 0.1
    enforce_max_order_value: bool = False

    def __post_init__(self):
        if not (0 < self.max_order_value_pct <= 1):
            raise ValueError("max_order_value_pct must be in (0, 1]")


@dataclass
class PriceLimitPolicy:
    """涨跌停约束策略（P1 ExecutionPolicy 扩展）。"""
    enabled: bool = True          # 默认建模涨跌停（P0 缺口修复：涨停买不进/跌停卖不出）
    upper_limit_pct: float = 0.10  # 默认 ±10%（主板）
    lower_limit_pct: float = 0.10

    # 科创板/创业板 ±20%
    STARBOARD_UPPER = 0.20
    STARBOARD_LOWER = 0.20
    # 北交所 ±30%
    BJ_UPPER = 0.30
    BJ_LOWER = 0.30

    def is_limit_up(self, prev_close: float, open_price: float) -> bool:
        if not self.enabled:
            return False
        limit = prev_close * (1 + self.upper_limit_pct)
        return abs(open_price - limit) < 0.01 * prev_close

    def is_limit_down(self, prev_close: float, open_price: float) -> bool:
        if not self.enabled:
            return False
        limit = prev_close * (1 - self.lower_limit_pct)
        return abs(open_price - limit) < 0.01 * prev_close


def check_price_limit(prev_close: float, open_price: float,
                      policy: PriceLimitPolicy) -> dict:
    """检测涨跌停。

    Returns:
        {"blocked": bool, "reason": str|None, "limit_price": float}
    """
    upper = prev_close * (1 + policy.upper_limit_pct)
    lower = prev_close * (1 - policy.lower_limit_pct)

    if policy.is_limit_up(prev_close, open_price):
        return {
            "blocked": True,
            "reason": "涨停，无法以 open 价成交",
            "limit_price": round(upper, 2),
        }
    if policy.is_limit_down(prev_close, open_price):
        return {
            "blocked": True,
            "reason": "跌停，无法以 open 价成交",
            "limit_price": round(lower, 2),
        }
    return {"blocked": False, "reason": None, "limit_price": 0.0}


def limit_pct_for_symbol(code: str, *, is_st: bool = False) -> float:
    """单个标的的日涨跌幅限制宽度（唯一出处）。

    ST 名称无论板块均 ±5%；科创板（688/689）与创业板（300/301）±20%；
    北交所（43/83/87/88 开头）±30%；其余按主板 ±10%。
    接受带交易所后缀的代码（如 ``300750.SZ``）。
    """
    if is_st:
        return 0.05
    digits = str(code).strip().upper().split(".")[0].zfill(6)
    if digits.startswith(("688", "689", "300", "301")):
        return 0.20
    if digits.startswith(("43", "83", "87", "88")):
        return 0.30
    return 0.10


def default_price_limit_policy() -> PriceLimitPolicy:
    """默认涨跌停策略：启用（涨停买不进 / 跌停卖不出）。

    这是现实口径——关掉会把一字板当成可成交，系统性高估趋势类策略收益。
    """
    return PriceLimitPolicy(enabled=True)


def with_default_price_limit_policy(
    policy: PriceLimitPolicy | None,
) -> PriceLimitPolicy:
    """``None`` → 默认启用；显式传入（含 ``enabled=False``）则原样返回。

    调用方要显式关闭时传 ``PriceLimitPolicy(enabled=False)``，语义保持可审计。
    """
    return policy if policy is not None else default_price_limit_policy()


def effective_limit_pct(
    policy: PriceLimitPolicy, security_id: str | None
) -> float:
    """板块自适应涨跌停宽度。

    显式配置了非 10% 的宽度 → 尊重配置；否则按证券代码推导板块宽度
    （科创板/创业板 20%、北交所 30%、主板 10%）。这样默认策略不会把
    北交所 20% 的正常波动误判成"涨停买不到"。
    """
    configured = float(getattr(policy, "upper_limit_pct", 0.10))
    if security_id is None or abs(configured - 0.10) > 1e-9:
        return configured
    return limit_pct_for_symbol(security_id)


def blocked_by_price_limit(
    direction: int,
    prev_close: float | None,
    fill_price: float,
    policy: PriceLimitPolicy | None,
    security_id: str | None = None,
) -> bool:
    """按方向判断涨跌停是否阻断成交：涨停拦买、跌停拦卖。

    engine_v2 与 portfolio 引擎共用此函数，避免两处各写一份判定。
    """
    if policy is None or prev_close is None or prev_close <= 0:
        return False
    if not getattr(policy, "enabled", True):
        return False
    pct = effective_limit_pct(policy, security_id)
    # A 股最小报价单位是 0.01 元；用 tick 级容差，避免把 +9% 的正常
    # 主板开盘误判成涨停。不能使用 prev_close 的 1% 作为带宽。
    band = 0.005
    if direction == 1:
        return abs(fill_price - prev_close * (1 + pct)) <= band
    if direction == -1:
        return abs(fill_price - prev_close * (1 - pct)) <= band
    return False


def bar_is_tradeable(bar: object) -> bool:
    """该 bar 是否可成交（A 股停牌口径的唯一出处）。

    ``quant/universe.py`` 明确「日线缺 bar ≠ 停牌，由 ExecutionEngine 判定」，
    所以停牌判定收敛到这里，供两个引擎共用：

    1. 显式标记优先——``bar["available"] is False`` → 不可成交（数据层已知停牌）；
    2. 否则按成交量推断——``volume <= 0`` 视为停牌（A 股停牌日通常零成交），
       避免真实数据里"有 bar 但整日无成交"被当成可成交；
    3. 没给 ``volume`` 或值非法 → 视为可成交（**不臆造停牌**），保持旧行为。
    """
    if not isinstance(bar, Mapping):
        return True
    if not bar.get("available", True):
        return False
    volume = bar.get("volume")
    if volume is None:
        return True
    try:
        return float(volume) > 0
    except (TypeError, ValueError):
        return True
