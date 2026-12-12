"""W3.3 滑点模型（量化交易员 P0）。

背景：
  当前回测假设「T+1 open 完全按收盘信号成交」，无冲击成本。
  大资金策略（市值>1亿 / 日成交>5%）实际滑点可达 2-5%。

目标：
  实现 **Square-Root Impact** 模型（Almgren-Chriss 2000）：
      impact_rate = η × √(order_size / daily_volume)
  在 zero-impulse 假设下加性可分解。

设计原则：
  1. **零侵入**：通过 CostPolicy 注入，不改 BacktestService 链路
  2. **向后兼容**：未提供新参数时 = 固定滑点（与 V1 行为一致）
  3. **三层叠加**：固定 + 成交量冲击 + 波动率溢价
  4. **数据依赖**：日成交量（bars["volume"]）+ 当日波动率

API：
  cost = compute_slippage_rate(
      order_size, bar, model=..., base_rate=0.001,
  )
  fill_price = ref_price × (1 + cost)  # 买入
  fill_price = ref_price × (1 - cost)  # 卖出

约束（K7 G7 立法）：
  quant/backtest 内禁止网络/DB/snapshot 操作；
  本模块纯数学计算，零外部依赖（除 stdlib）。
"""

import logging
import math
from dataclasses import dataclass
from typing import Any, Final, Literal

from quant.exceptions import ConfigurationError

log = logging.getLogger(__name__)


# ── 模型常量 ───────────────────────────────────────────────────────────────

# A 股默认参数（来源：学术文献 + 实盘经验值）
DEFAULT_ETA: Final[float] = 0.10       # 冲击系数（行业平均）
DEFAULT_VOLATILITY_BETA: Final[float] = 0.5  # 波动率溢价指数
BPS_PER_UNIT: Final[float] = 10_000.0
DEFAULT_MAX_SLIPPAGE_BPS: Final[float] = 500.0
DEFAULT_MAX_IMPACT: Final[float] = (
    DEFAULT_MAX_SLIPPAGE_BPS / BPS_PER_UNIT)


# ── 滑点模型枚举 ────────────────────────────────────────────────────────────

SlippageModel = Literal["fixed", "sqrt_impact", "layered"]
"""支持的滑点模型：
  - fixed:       固定滑点（V1 行为，仅 base_rate 生效）
  - sqrt_impact: Almgren-Chriss Square-Root 冲击模型
  - layered:     三层叠加（固定 + sqrt + 波动率）
"""


# ── 数据结构 ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class SlippageConfig:
    """滑点配置（冻结 CostPolicy 扩展点）。

    Attributes:
        model: 模型名称（fixed / sqrt_impact / layered）
        base_rate: 基础固定滑点（如 0.001 = 0.1%）
        eta: Square-Root 冲击系数（仅 sqrt_impact/layered 生效）
        volatility_beta: 波动率溢价指数（仅 layered 生效）
        max_impact: 滑点上限制（防异常 bar 产生离谱成本）
        max_slippage_bps: 同一上限的 BPS 口径，作为权威配置
    """
    model: SlippageModel = "fixed"
    base_rate: float = 0.001
    eta: float = DEFAULT_ETA
    volatility_beta: float = DEFAULT_VOLATILITY_BETA
    max_slippage_bps: float | None = None
    max_impact: float | None = None

    def __post_init__(self) -> None:
        bps = self.max_slippage_bps
        impact = self.max_impact
        if bps is None and impact is None:
            bps = DEFAULT_MAX_SLIPPAGE_BPS
        elif bps is None and impact is not None:
            bps = impact * BPS_PER_UNIT
        elif impact is not None and bps is not None and not math.isclose(
                impact, bps / BPS_PER_UNIT, rel_tol=1e-9, abs_tol=1e-12):
            raise ConfigurationError(
                "max_slippage_bps and max_impact must describe the same limit")
        # After the above logic, bps is guaranteed to be not None
        assert bps is not None
        if bps <= 0:
            raise ConfigurationError("max_slippage_bps must be > 0")
        object.__setattr__(self, "max_slippage_bps", float(bps))
        object.__setattr__(self, "max_impact", bps / BPS_PER_UNIT)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "base_rate": self.base_rate,
            "eta": self.eta,
            "volatility_beta": self.volatility_beta,
            "max_slippage_bps": self.max_slippage_bps,
            "max_impact": self.max_impact,
        }


# ── 核心计算 ───────────────────────────────────────────────────────────────

def compute_slippage_rate(
    order_value: float,
    bar: dict[str, Any],
    config: SlippageConfig,
    prev_bar: dict[str, Any] | None = None,
) -> float:
    """计算单笔订单的总滑点率（buy = 价格上浮，sell = 价格下浮）。

    Args:
        order_value: 订单金额（绝对值，正数）。例如 50_000（5万元）。
        bar: 当日 bar，须包含 'volume' 字段（日成交量，单位：股或元）。
              可选 'open' 'high' 'low' 'close'（用于波动率估算）。
        config: SlippageConfig

    Returns:
        滑点率（小数），范围 [0, max_impact]。
        调用方决定方向（买 + rate / 卖 - rate）。

    Algorithm:
        layered 模型 = base_rate + sqrt_impact(order, volume) + volatility_premium

    Notes:
        - 当日成交量缺失（bar 缺 'volume'）→ 退化为固定滑点（隐含假设 volume=∞）
        - 订单金额 <= 0 → 返回 base_rate（无订单不产生滑点）
        - 日成交量 <= 0 → 返回 base_rate（除零保护）
    """
    if order_value <= 0:
        return config.base_rate  # 无订单或净零下单

    if config.model == "fixed":
        max_impact = config.max_impact if config.max_impact is not None else config.base_rate
        return min(config.base_rate, max_impact)

    # 其他模型需要 volume
    daily_volume = _get_daily_volume(bar)
    if daily_volume <= 0:
        log.debug("[slippage] bar 无有效 volume，退化为固定滑点 base_rate=%.4f",
                  config.base_rate)
        max_impact = config.max_impact if config.max_impact is not None else config.base_rate
        return min(config.base_rate, max_impact)

    sqrt_impact = _sqrt_impact(order_value, daily_volume, config.eta)

    if config.model == "sqrt_impact":
        total = config.base_rate + sqrt_impact
    elif config.model == "layered":
        vol_premium = _volatility_premium(bar, config.volatility_beta, prev_bar)
        total = config.base_rate + sqrt_impact + vol_premium
    else:
        # 防御性 fallback
        log.warning("[slippage] 未知模型 %r，退化为 fixed", config.model)
        max_impact = config.max_impact if config.max_impact is not None else config.base_rate
        return min(config.base_rate, max_impact)

    max_impact = config.max_impact if config.max_impact is not None else total
    return min(total, max_impact)


def _sqrt_impact(order_value: float, daily_volume: float, eta: float) -> float:
    """Square-Root Impact（Almgren-Chriss 2000）。

    impact = η × √(order_value / daily_volume)

    Args:
        order_value: 订单金额（与 daily_volume 同单位）
        daily_volume: 当日成交量
        eta: 冲击系数

    Returns:
        冲击率（decimal）
    """
    if daily_volume <= 0:
        return 0.0
    ratio = order_value / daily_volume
    if ratio <= 0:
        return 0.0
    return eta * math.sqrt(ratio)


def _volatility_premium(bar: dict[str, Any], beta: float, prev_bar: dict[str, Any] | None = None) -> float:
    """波动率溢价 — 高波动日额外滑点。

    用前一日 (high-low)/close 作为日内波动率代理（避免当日 high/low 前视），
    假设：波动越剧烈 → 流动性越差 → 滑点越大。

    Args:
        bar: 当日 K 线
        beta: 溢价指数（0.5 表示日内波幅每 1% 加 0.5bp 滑点）
        prev_bar: 前一日 K 线；提供时优先用其 high/low（Round 4 审计修复）

    Returns:
        额外滑点率
    """
    try:
        source = prev_bar or bar
        h = float(source.get("high", 0))
        l = float(source.get("low", 0))
        c = float(source.get("close", 0))
        if h <= 0 or l <= 0 or c <= 0 or h < l:
            return 0.0
        intraday_range = (h - l) / c  # 日内振幅
        return beta * intraday_range * 0.01  # 转为小数（β=0.5 → 振幅1%→5bp）
    except (TypeError, ValueError):
        return 0.0


def _get_daily_volume(bar: dict[str, Any]) -> float:
    """提取 bar 的日成交量（兼容字段名：volume / vol / amount）。"""
    for k in ("volume", "vol", "amount"):
        v = bar.get(k)
        if v is None:
            continue
        try:
            fv = float(v)
            if fv > 0:
                return fv
        except (TypeError, ValueError):
            continue
    return 0.0


# ── 撮合适配器 ────────────────────────────────────────────────────────────

def compute_fill_price(
    ref_price: float,
    direction: int,
    order_value: float,
    bar: dict[str, Any],
    config: SlippageConfig,
    prev_bar: dict[str, Any] | None = None,
) -> float:
    """计算实际成交价（撮合层调用）。

    Args:
        ref_price: 基准价（通常 = bar["open"]）
        direction: +1 买入（价格上涨）/ -1 卖出（价格下跌）
        order_value: 订单绝对金额
        bar: 当日 bar
        config: 滑点配置

    Returns:
        fill_price（已含滑点）

    Notes:
        与 _fill_pending 兼容：旧逻辑使用 `ref_price × (1 + slip)` 现替换为
        `compute_fill_price(ref_price, 1, order_value, bar, config)`
        当 config.model == "fixed" 时，结果与旧版**数值一致**。
    """
    rate = compute_slippage_rate(order_value, bar, config, prev_bar)
    if direction == 1:
        return ref_price * (1 + rate)
    if direction == -1:
        return ref_price * (1 - rate)
    return ref_price


# ── CostPolicy 兼容层 ─────────────────────────────────────────────────────

def cost_policy_to_slippage_config(cost_policy: Any) -> SlippageConfig:
    """从 CostPolicy dataclass 提取滑点配置。

    兼容：V1 CostPolicy 仅含 fee_rate/slippage_rate，
    返回 SlippageConfig(model="fixed", base_rate=slippage_rate)。

    扩展：未来 CostPolicy 携带 _slippage_config 字段时优先使用。
    """
    # 扩展位（未来 CostPolicy 升级时使用）
    explicit = getattr(cost_policy, "_slippage_config", None)
    if explicit is not None:
        return explicit  # type: ignore[no-any-return]
    return SlippageConfig(
        model="fixed",
        base_rate=cost_policy.slippage_rate,
    )


def upgrade_cost_policy(
    base_cost_policy: Any,
    slippage_config: SlippageConfig,
) -> Any:
    """构造带滑点配置的 CostPolicy（不破坏 frozen 契约）。

    Args:
        base_cost_policy: 原始 CostPolicy
        slippage_config: 新增滑点配置

    Returns:
        新 CostPolicy（frozen），通过 __replace__ 注入 _slippage_config

    Notes:
        Python dataclass(frozen=True) 不支持 __replace__，通过 types.SimpleNamespace
        替代品不通过类型检查。这里采用 hack：复制原 policy 属性 + 注入 _slippage_config。
    """
    import dataclasses
    fields = {f.name: getattr(base_cost_policy, f.name)
              for f in dataclasses.fields(base_cost_policy)}
    obj = dataclasses.replace(base_cost_policy, **fields)
    object.__setattr__(obj, "_slippage_config", slippage_config)
    return obj


# ── 聚合报告（用于回测输出） ───────────────────────────────────────────────

@dataclass
class SlippageBreakdown:
    """单次回测的滑点分解报告。"""
    total_orders: int = 0
    avg_slippage_rate: float = 0.0      # 平均滑点率
    max_slippage_rate: float = 0.0      # 最大单笔滑点
    total_impact_cost: float = 0.0      # 累计冲击成本（金额）
    base_rate: float = 0.0
    avg_sqrt_impact: float = 0.0
    avg_volatility_premium: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_orders": self.total_orders,
            "avg_slippage_rate": round(self.avg_slippage_rate, 6),
            "max_slippage_rate": round(self.max_slippage_rate, 6),
            "total_impact_cost": round(self.total_impact_cost, 2),
            "base_rate": round(self.base_rate, 6),
            "avg_sqrt_impact": round(self.avg_sqrt_impact, 6),
            "avg_volatility_premium": round(self.avg_volatility_premium, 6),
        }


class SlippageTracker:
    """回测期间的滑点追踪器（记录每笔订单的滑点）。"""

    def __init__(self, config: SlippageConfig):
        self.config = config
        self._orders: list[dict[str, Any]] = []

    def record(self, order_value: float, bar: dict[str, Any], prev_bar: dict[str, Any] | None = None) -> float:
        """记录一次订单，返回其滑点率。"""
        rate = compute_slippage_rate(order_value, bar, self.config, prev_bar)
        # 拆解三部分用于报告
        daily_volume = _get_daily_volume(bar)
        if daily_volume > 0 and order_value > 0:
            sqrt_imp = _sqrt_impact(order_value, daily_volume, self.config.eta)
            vol_prem = _volatility_premium(bar, self.config.volatility_beta, prev_bar) \
                if self.config.model == "layered" else 0.0
        else:
            sqrt_imp = 0.0
            vol_prem = 0.0
        cost = rate * order_value  # 冲击金额（base_rate*order 不算纯冲击，但计入报告）

        self._orders.append({
            "rate": rate,
            "sqrt_impact": sqrt_imp,
            "vol_premium": vol_prem,
            "impact_cost": cost,
        })
        return rate

    def breakdown(self) -> SlippageBreakdown:
        """汇总当前追踪的所有订单。"""
        if not self._orders:
            return SlippageBreakdown(base_rate=self.config.base_rate)
        rates = [o["rate"] for o in self._orders]
        costs = [o["impact_cost"] for o in self._orders]
        sqrt_imps = [o["sqrt_impact"] for o in self._orders]
        vol_prems = [o["vol_premium"] for o in self._orders]
        return SlippageBreakdown(
            total_orders=len(self._orders),
            avg_slippage_rate=sum(rates) / len(rates),
            max_slippage_rate=max(rates),
            total_impact_cost=sum(costs),
            base_rate=self.config.base_rate,
            avg_sqrt_impact=sum(sqrt_imps) / len(sqrt_imps),
            avg_volatility_premium=sum(vol_prems) / len(vol_prems),
        )
