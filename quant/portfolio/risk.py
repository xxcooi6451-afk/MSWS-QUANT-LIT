"""A4 事前强制风控插件链（挂载于 PortfolioEngine）。

口径见 docs/superpowers/specs/2026-09-14-a4-risk-chain-design.md：
- 仅拦截买单（卖出永不阻断，I-R1）；
- block 由链短路判定，每单仅取首个拦截原因；
- 引擎维护 avg_cost（未接 ledger 时 FIFO），供 DrawdownGate 用。
"""
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from quant.exceptions import ConfigurationError


@dataclass(frozen=True)
class RiskDecision:
    """风控判定结果。"""
    action: str            # "allow" | "block"
    reason: str = ""       # 拦截原因（仅 block 有意义）
    plugin: str = ""       # 触发插件的 name


@dataclass(frozen=True)
class RiskContext:
    """传给风控插件的组合快照（只读语义由调用方保证）。"""
    bar: dict[str, Any]
    cash: float
    shares: dict[str, int]
    avg_cost: dict[str, float]
    date: str


@dataclass(frozen=True)
class OrderIntent:
    """待风控裁决的买单意向量。"""
    security_id: str
    qty: int
    price: float
    side: str            # "buy"/"sell"
    date: str


@dataclass(frozen=True)
class RejectEvent:
    """被阻断订单的记录（I-R3）。"""
    security_id: str
    plugin: str
    reason: str
    date: str


class RiskPlugin:
    """风控插件基类（延迟导入 ConfigurationError，保持 F26 纯净）。"""
    name: str = "risk"

    def evaluate(self, ctx: RiskContext, order: OrderIntent) -> RiskDecision:
        raise NotImplementedError

    def reset(self) -> None:
        """换日重置（熔断计数等）。默认无操作。"""

    def validate(self) -> None:
        """参数合法性，非法抛 ConfigurationError。默认合法。"""

    def _block(self, reason: str) -> RiskDecision:
        return RiskDecision("block", reason=reason, plugin=self.name)

    def _allow(self) -> RiskDecision:
        return RiskDecision("allow", plugin=self.name)


class PositionCap(RiskPlugin):
    """限额：单标的目标持仓上限（股数）。"""
    name = "position_cap"

    def __init__(self, max_qty: float) -> None:
        self.max_qty = max_qty
        if not isinstance(max_qty, (int, float)) or max_qty <= 0:
            raise ConfigurationError(f"PositionCap.max_qty 须为正数，got {max_qty!r}")

    def evaluate(self, ctx: RiskContext, order: OrderIntent) -> RiskDecision:
        if order.side != "buy":
            return self._allow()
        post = ctx.shares.get(order.security_id, 0) + order.qty
        if post > self.max_qty:
            return self._block("position_cap")
        return self._allow()


class DrawdownGate(RiskPlugin):
    """止损：某标的自建仓成本的未实现回撤超阈值 → 阻断加仓。"""
    name = "drawdown_gate"

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold
        if not isinstance(threshold, (int, float)) or not 0 < threshold < 1:
            raise ConfigurationError(
                f"DrawdownGate.threshold 须在 (0,1)，got {threshold!r}")

    def evaluate(self, ctx: RiskContext, order: OrderIntent) -> RiskDecision:
        if order.side != "buy":
            return self._allow()
        sid = order.security_id
        ac = ctx.avg_cost.get(sid)
        if not ac or ac <= 0:
            return self._allow()  # 无成本记录＝未建仓，不适用
        cost_basis = ctx.shares.get(sid, 0) * ac
        if cost_basis <= 0:
            return self._allow()
        now_price = order.price
        drawdown = (cost_basis - now_price *
                    ctx.shares.get(sid, 0)) / cost_basis
        if drawdown > self.threshold:
            return self._block("drawdown_gate")
        return self._allow()


class CircuitBreaker(RiskPlugin):
    """熔断：组合当日累计买单金额超阈值后阻断当日新增买单。"""
    name = "circuit_breaker"

    def __init__(self, daily_notional: float) -> None:
        self.daily_notional = daily_notional
        if not isinstance(daily_notional, (int, float)) or daily_notional <= 0:
            raise ConfigurationError(
                f"CircuitBreaker.daily_notional 须为正数，got {daily_notional!r}")
        self.day = ""
        self.notional = 0.0

    def evaluate(self, ctx: RiskContext, order: OrderIntent) -> RiskDecision:
        if self.day != ctx.date:      # 换日 reset
            self.day = ctx.date
            self.notional = 0.0
        if order.side != "buy":
            return self._allow()
        if self.notional + order.qty * order.price > self.daily_notional:
            return self._block("circuit_breaker")
        self.notional += order.qty * order.price
        return self._allow()

    def reset(self) -> None:
        self.day = ""
        self.notional = 0.0


class RiskPluginChain:
    """有序风控链：任一 block 即短路，返回首个拦截决策并记录事件。"""

    def __init__(self, plugins: list[RiskPlugin] | RiskPlugin) -> None:
        if isinstance(plugins, RiskPlugin):
            plugins = [plugins]
        if not isinstance(plugins, (list, tuple)):
            raise ConfigurationError("risk_chain 须为 RiskPlugin 或插件列表")
        if not plugins:
            raise ConfigurationError("risk_chain 不允许为空")
        for p in plugins:
            if not isinstance(p, RiskPlugin):
                raise ConfigurationError(f"非法风控插件: {p!r}")
            p.validate()
        self.plugins = list(plugins)
        self.rejected: list[RejectEvent] = []

    def evaluate(
        self, ctx: RiskContext, order: OrderIntent
    ) -> tuple[RiskDecision, RejectEvent | None]:
        """返回 (decision, reject_event|None)。"""
        for p in self.plugins:
            dec = p.evaluate(ctx, order)
            if dec.action == "block":
                ev = RejectEvent(order.security_id, dec.plugin, dec.reason,
                                 order.date)
                self.rejected.append(ev)
                return dec, ev
        return RiskDecision("allow"), None

    def reset_day(self, date: str) -> None:
        for p in self.plugins:
            if hasattr(p, "same_day") or isinstance(p, CircuitBreaker):
                p.reset()

    def rejected_since(self, start_date: str | None = None) -> list[RejectEvent]:
        """返回 ``start_date``（含）之后被阻断的记录；不传则返回全部。

        原实现直接返回整个列表，``start_date`` 完全没参与过滤——调用方按日期
        取最近拒单时会拿到全部历史。
        """
        if start_date is None:
            return list(self.rejected)
        boundary = str(start_date)
        return [ev for ev in self.rejected if str(ev.date) >= boundary]


def build_risk_plugins(config: Any) -> list[RiskPlugin]:
    """Build whitelisted risk plugins from JSON declarations or plugin objects."""
    specs = config if isinstance(config, (list, tuple)) else [config]
    registry: dict[str, type[RiskPlugin]] = {
        "PositionCap": PositionCap,
        "DrawdownGate": DrawdownGate,
        "CircuitBreaker": CircuitBreaker,
    }
    plugins: list[RiskPlugin] = []
    for spec in specs:
        if isinstance(spec, RiskPlugin):
            plugins.append(spec)
            continue
        if not isinstance(spec, Mapping):
            raise ConfigurationError(f"非法风控配置: {spec!r}")
        kind = spec.get("type")
        if not isinstance(kind, str):
            raise ConfigurationError(f"风控插件 type 必须为字符串，got {kind!r}")
        plugin_cls = registry.get(kind)
        if plugin_cls is None:
            raise ConfigurationError(f"不支持的风控插件: {kind!r}")
        params = {
            key: value for key, value in spec.items()
            if key not in {"type", "name"}
        }
        try:
            plugins.append(plugin_cls(**params))
        except TypeError as exc:
            raise ConfigurationError(f"{kind} 参数无效: {exc}") from exc
    return plugins
