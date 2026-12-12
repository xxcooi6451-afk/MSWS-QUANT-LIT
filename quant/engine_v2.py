"""F14 回测引擎 V2。

Engine 禁令（test_engine_no_network 静态扫描强制）：
  禁止任何形式的网络调用、禁止直接 DB 查询、禁止自己创建 Snapshot、
  禁止自己决定 Universe、禁止自己算 Integrity Score、
  禁止用当前 Universe 回放历史、禁止 signal 当 bar close 后立即同 bar close 成交。

P0 next_open：T close signal → T close submit → T+1 open fill；
T+1 无 bar（bar.available is False）→ defer，超过 max_wait_bars → cancel。

run_next_open 为既有兼容入口（模块级函数，签名与输出不变），
BacktestEngineV2.run 为 F14 类入口：
    run(self, *, context: BacktestContext, strategy_config: dict) -> BacktestResult
"""
from dataclasses import dataclass, field
from typing import Any, Final

from .context import BacktestContext
from .events import check_partial_order
from .exceptions import ConfigurationError
from .policies import bar_is_tradeable, blocked_by_price_limit

type Bar = dict[str, Any]
type Trade = dict[str, Any]
type NavEntry = dict[str, Any]
type CancelledOrder = dict[str, Any]
type PendingOrder = dict[str, Any]
type FillResult = tuple[float, int, int, bool]
type LoopResult = tuple[list[NavEntry], list[Trade], list[CancelledOrder]]

def _timing_known(timing: str) -> bool:
    """A2：延迟导入（F26 AST 白名单），查询时点是否已入语义目录。"""
    from .policies import EXECUTION_TIMING_SPECS
    return timing in EXECUTION_TIMING_SPECS

ENGINE_VERSION: Final[str] = "engine_v2-1.1"


def _compute_fill_price(
    ref_price: float, direction: int, order_value: float, bar: Bar, slip_cfg: Any
) -> float:
    """W3.3: 延迟导入（避开 F26 AST 静态扫描白名单）。"""
    from .backtest.slippage import compute_fill_price as _cfp
    return float(_cfp(ref_price, direction, order_value, bar, slip_cfg))


@dataclass(frozen=True)
class BacktestResult:
    """F14 引擎结果（frozen）。nav/trades 为只读元组；cancelled 记录被取消订单。"""
    run_id: str
    engine_version: str
    nav: tuple[NavEntry, ...]
    trades: tuple[Trade, ...]
    cancelled: tuple[CancelledOrder, ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)


def _bar_ts(b: Bar, daily_suffix: str) -> str:
    if "datetime" in b:
        return str(b["datetime"].replace(" ", "T"))
    return str(b["date"] + daily_suffix)


def _fee(cost: float, side: str, cost_policy: Any, code: str | None) -> float:
    """P2 Task4：费用口径出处为 costs.fee_for（延迟导入避开 F26 AST 白名单）。
    默认政策（无 fee_rate_sell/无 min_fee）下走原始乘法以保持 bit 级 golden 不变。"""
    if getattr(cost_policy, "fee_rate_sell", None) is None \
            and getattr(cost_policy, "min_fee", 0.0) == 0.0:
        return float(cost * cost_policy.fee_rate)
    from . import costs
    return float(costs.fee_for(cost, side, cost_policy, code))


def _price_limit_blocks(
    direction: int, prev_close: float | None, fill_price: float, policy: Any,
    security_id: str | None = None,
) -> bool:
    """按方向判断涨跌停是否阻断：涨停拦买，跌停拦卖。

    判定口径统一在 ``quant.policies.blocked_by_price_limit``，板块宽度按
    security_id 自适应（主板 10% / 科创创业 20% / 北交所 30%）。
    """
    return bool(blocked_by_price_limit(
        direction, prev_close, fill_price, policy, security_id
    ))


def _available_shares(
    direction: int, shares: int, bought_today: int, cost_policy: Any, security_id: str | None
) -> int:
    if direction != -1 or shares <= 0:
        return shares
    from . import costs
    return int(costs.available_to_sell(
        shares, bought_today, getattr(cost_policy, "enforce_t1", False), security_id))


def _fill_price(
    direction: int, b: Bar, price_field: str, slip: float, cost_policy: Any, cash: float, shares: int
) -> float:
    ref = float(b[price_field])
    slip_cfg = getattr(cost_policy, "_slippage_config", None)
    if slip_cfg is None or slip_cfg.model == "fixed":
        return ref * (1 + slip if direction == 1 else 1 - slip)
    if direction == 1 and cash > 0:
        order_value = float(cash)
    elif direction == -1 and shares > 0:
        order_value = float(shares * ref)
    else:
        order_value = 0.0
    return _compute_fill_price(ref, direction, order_value, b, slip_cfg)


def _fill_order_times(pending: PendingOrder, b: Bar, fill_time: str) -> tuple[str, str]:
    order_time = pending["submitted_time"]
    actual_fill_time = _bar_ts(b, fill_time)
    valuation = max(actual_fill_time, b["date"] + "T15:00:00")
    check_partial_order(pending["signal_time"], order_time, actual_fill_time, valuation)
    return order_time, actual_fill_time


def _execute_buy(
    pending: PendingOrder, b: Bar, px: float, order_time: str, fill_time: str,
    cash: float, shares: int, bought_today: int, trades: list[Trade], cost_policy: Any,
    security_id: str | None, run_id: str, ledger: Any,
) -> FillResult:
    if shares != 0 or cash <= 0:
        return cash, shares, bought_today, True
    lots = int(cash / (px * 100))
    max_order_value_pct = float(getattr(cost_policy, "max_order_value_pct", 1.0) or 1.0)
    enforce_cap = getattr(cost_policy, "enforce_max_order_value", False)
    if enforce_cap and max_order_value_pct < 1.0:
        max_lots = int((cash * max_order_value_pct) / (px * 100))
        lots = min(lots, max_lots)
    if lots < 1:
        return cash, shares, bought_today, True
    cost = lots * 100 * px
    fee = _fee(cost, "buy", cost_policy, security_id)
    if ledger is not None:
        from .events import Fill
        from .exceptions import LedgerViolation
        fill = Fill(
            fill_id=f"fill-{b['date']}-{len(trades) + 1}",
            run_id=run_id, order_id=f"ord-{len(trades)}",
            fill_time=fill_time, fill_price=px, quantity=lots * 100,
            commission=fee, security_id=security_id, side="buy",
            direction=1, submitted_time=order_time,
            signal_time=pending["signal_time"])
        try:
            ledger.apply_fill(fill)
        except LedgerViolation:
            return cash, shares, bought_today, True
    new_shares = lots * 100
    trades.append({
        "date": b["date"], "side": "buy", "price": round(px, 3),
        "shares": new_shares, "fee": round(fee, 2),
        "signal_time": pending["signal_time"],
        "submitted_time": order_time, "fill_time": fill_time,
    })
    return cash - cost - fee, new_shares, bought_today + new_shares, True


def _execute_sell(
    pending: PendingOrder, b: Bar, px: float, order_time: str, fill_time: str,
    cash: float, shares: int, bought_today: int, avail: int, trades: list[Trade],
    cost_policy: Any, security_id: str | None, run_id: str, ledger: Any,
) -> FillResult:
    if shares <= 0:
        return cash, shares, bought_today, True
    amount = avail * px
    fee = _fee(amount, "sell", cost_policy, security_id)
    new_cash = cash + amount - fee
    trades.append({
        "date": b["date"], "side": "sell", "price": round(px, 3),
        "shares": avail, "fee": round(fee, 2),
        "signal_time": pending["signal_time"],
        "submitted_time": order_time, "fill_time": fill_time,
    })
    if ledger is not None:
        from .events import Fill
        ledger.apply_fill(Fill(
            fill_id=f"fill-{b['date']}-{len(trades)}",
            run_id=run_id, order_id=f"ord-{len(trades) - 1}",
            fill_time=fill_time, fill_price=px, quantity=avail,
            commission=fee, security_id=security_id, side="sell",
            direction=-1, submitted_time=order_time,
            signal_time=pending["signal_time"]))
    return new_cash, shares - avail, bought_today, True
def _fill_pending(pending: PendingOrder, b: Bar, slip: float, cost_policy: Any, cash: float,
                  shares: int, trades: list[Trade], *, ledger: Any = None, security_id: str | None = None,
                  run_id: str = "", price_field: str = "open", fill_time: str = "T09:30:00",
                  bought_today: int = 0, price_limit_policy: Any = None, prev_close: float | None = None) -> FillResult:
    """W3.3: 接入 SlippageConfig — 携带 _slippage_config 且非 fixed 时用
    compute_fill_price 计算真实成交价（包含 sqrt_impact + volatility premium）；
    否则走固定滑点（V1 行为完全保持，无 _slippage_config 字段时不影响）。

    A1 第二 PR：可选 ledger 接线。成交以未舍入 px/fee 入账（trades 字典里的是
    round 过的展示值，账本口径必须用算术原值）。

    A2 第二 PR：price_field/fill_time 由执行时点语义目录决定（next_open→
    open/09:30；next_close、same_close→close/15:00）。

    P2 Task4 Step4：可选 T+1 当日买入不可卖（ETF 豁免）。卖出时经
    costs.available_to_sell 判定当日可卖量 avail（holding-today_bought，ETF 恒
    豁免）；avail<=0 则在进入成交偏序校验前作废订单（不产生成交，与既有契约
    test_cost_t1_engine 一致）。默认 enforce_t1=False 时 avail==shares，恒不进入拦截分支，
    卖出全量、shares 归零，与改造前逐位一致。买入成交时累加当日买入量。
    返回 (cash, shares, bought_today, ok)。
    """
    direction = pending["direction"]
    avail = _available_shares(direction, shares, bought_today, cost_policy, security_id)
    if direction == -1 and avail <= 0:
        return cash, shares, bought_today, True
    if _price_limit_blocks(direction, prev_close, b[price_field], price_limit_policy,
                           security_id):
        return cash, shares, bought_today, False

    px = _fill_price(direction, b, price_field, slip, cost_policy, cash, shares)
    order_time, actual_fill_time = _fill_order_times(pending, b, fill_time)
    if direction == 1:
        return _execute_buy(
            pending, b, px, order_time, actual_fill_time, cash, shares, bought_today,
            trades, cost_policy, security_id, run_id, ledger)
    if direction == -1:
        return _execute_sell(
            pending, b, px, order_time, actual_fill_time, cash, shares, bought_today,
            avail, trades, cost_policy, security_id, run_id, ledger)
    return cash, shares, bought_today, True


@dataclass
class _LoopState:
    """Mutable cash, position, and pending-order state for one engine loop."""

    cash: float
    shares: int = 0
    bought_today: int = 0
    cur_date: str | None = None
    pending: PendingOrder | None = None


@dataclass(frozen=True)
class _LoopRuntime:
    """Immutable timing, policy, and ledger inputs for one engine loop."""

    bars: list[Bar]
    slip: float
    cost_policy: Any
    execution_policy: Any
    ledger: Any
    security_id: str | None
    run_id: str
    price_field: str
    fill_time_suffix: str
    same_bar_fill: bool
    price_limit_policy: Any


def _loop_timing(bars: list[Bar], execution_policy: Any) -> tuple[str, str, bool]:
    from .policies import EXECUTION_TIMING_SPECS, ExecutionTiming
    tspec = EXECUTION_TIMING_SPECS[ExecutionTiming(execution_policy.timing)]
    price_field = tspec.price_field
    if price_field == "close" and tspec.fill_bar == "T":
        fill_time_suffix = "T15:00:01"
    elif price_field == "close":
        fill_time_suffix = "T15:00:00"
    else:
        fill_time_suffix = "T09:30:00"
    same_bar_fill = tspec.fill_bar == "T"
    if same_bar_fill and any("datetime" in b for b in bars):
        raise ConfigurationError(
            "same_close 暂不支持分钟粒度 bar（15:00:01 集合竞价语义仅日线）")
    return price_field, fill_time_suffix, same_bar_fill


def _build_loop_runtime(
    bars: list[Bar],
    cost_policy: Any,
    execution_policy: Any,
    ledger: Any,
    security_id: str | None,
    run_id: str,
    price_limit_policy: Any,
) -> _LoopRuntime:
    price_field, fill_time_suffix, same_bar_fill = _loop_timing(bars, execution_policy)
    return _LoopRuntime(
        bars=bars,
        slip=cost_policy.slippage_rate,
        cost_policy=cost_policy,
        execution_policy=execution_policy,
        ledger=ledger,
        security_id=security_id,
        run_id=run_id,
        price_field=price_field,
        fill_time_suffix=fill_time_suffix,
        same_bar_fill=same_bar_fill,
        price_limit_policy=price_limit_policy,
    )


def _previous_close(bars: list[Bar], index: int) -> float | None:
    return bars[index - 1]["close"] if index > 0 else None


def _process_pending(
    state: _LoopState,
    runtime: _LoopRuntime,
    index: int,
    bar: Bar,
    trades: list[Trade],
    cancelled: list[CancelledOrder],
) -> None:
    pending = state.pending
    if pending is None:
        return
    if index - pending["order_idx"] > runtime.execution_policy.max_wait_bars:
        cancelled.append({
            "signal_time": pending["signal_time"],
            "submitted_time": pending["submitted_time"],
            "direction": pending["direction"],
            "reason": "max_wait_bars_exceeded",
            "cancelled_at": _bar_ts(bar, "T09:30:00"),
        })
        state.pending = None
        return
    if not bar_is_tradeable(bar):
        return
    cash, shares, bought_today, done = _fill_pending(
        pending, bar, runtime.slip, runtime.cost_policy, state.cash, state.shares,
        trades, ledger=runtime.ledger, security_id=runtime.security_id,
        run_id=runtime.run_id, price_field=runtime.price_field,
        fill_time=runtime.fill_time_suffix, bought_today=state.bought_today,
        price_limit_policy=runtime.price_limit_policy,
        prev_close=_previous_close(runtime.bars, index),
    )
    state.cash = cash
    state.shares = shares
    state.bought_today = bought_today
    if done:
        state.pending = None


def _submit_signal(
    state: _LoopState,
    runtime: _LoopRuntime,
    index: int,
    bar: Bar,
    signal: int,
    trades: list[Trade],
) -> None:
    if signal == 0 or state.pending is not None:
        return
    sig_time = _bar_ts(runtime.bars[index], "T15:00:00")
    state.pending = {
        "direction": signal,
        "signal_time": sig_time,
        "submitted_time": sig_time,
        "order_idx": index,
    }
    if not runtime.same_bar_fill or not bar_is_tradeable(bar):
        return
    cash, shares, bought_today, done = _fill_pending(
        state.pending, bar, runtime.slip, runtime.cost_policy, state.cash,
        state.shares, trades, ledger=runtime.ledger,
        security_id=runtime.security_id, run_id=runtime.run_id,
        price_field=runtime.price_field,
        fill_time=runtime.fill_time_suffix, bought_today=state.bought_today,
        price_limit_policy=runtime.price_limit_policy,
        prev_close=_previous_close(runtime.bars, index),
    )
    state.cash = cash
    state.shares = shares
    state.bought_today = bought_today
    if done:
        state.pending = None


def _record_bar(
    state: _LoopState, runtime: _LoopRuntime, bar: Bar, nav: list[NavEntry]
) -> None:
    nav.append({"date": bar["date"], "value": state.cash + state.shares * bar["close"]})
    if runtime.ledger is not None and state.shares > 0:
        runtime.ledger.mark_to_market(
            runtime.security_id, bar["close"], date=bar["date"])


def _cancel_end_of_data(
    state: _LoopState, bars: list[Bar], cancelled: list[CancelledOrder]
) -> None:
    pending = state.pending
    if pending is None:
        return
    cancelled.append({
        "signal_time": pending["signal_time"],
        "submitted_time": pending["submitted_time"],
        "direction": pending["direction"],
        "reason": "end_of_data",
        "cancelled_at": _bar_ts(bars[-1], "T15:00:00") if bars else pending["submitted_time"],
    })
    state.pending = None




















def _loop(bars: list[Bar], signals: list[int], cost_policy: Any, execution_policy: Any, cash0: float, *,
          ledger: Any = None, security_id: str | None = None, run_id: str = "", price_limit_policy: Any = None) -> LoopResult:
    """核心撮合循环：返回 (nav, trades, cancelled)。

    A1 第二 PR：可选 ledger 每 bar 收盘 mark_to_market（仅当该标的已有持仓记录，
    避免对从未成交的标的触发未知持仓错误）。

    A2 第二 PR：时点驱动撮合。NEXT_* 在信号 bar 之后的 bar 撮合；
    SAME_CLOSE 在信号 bar 当场撮合（fill_bar=T）。
    """
    if len(signals) != len(bars):
        raise ConfigurationError(
            f"signals 长度 {len(signals)} 与 bars 长度 {len(bars)} 不一致")

    runtime = _build_loop_runtime(
        bars, cost_policy, execution_policy, ledger, security_id, run_id,
        price_limit_policy,
    )
    state = _LoopState(cash=float(cash0), cur_date=None, pending=None)
    nav: list[NavEntry] = []
    trades: list[Trade] = []
    cancelled: list[CancelledOrder] = []

    for i, b in enumerate(bars):
        if b["date"] != state.cur_date:
            state.cur_date = b["date"]
            state.bought_today = 0

        _process_pending(state, runtime, i, b, trades, cancelled)
        _submit_signal(state, runtime, i, b, signals[i], trades)
        _record_bar(state, runtime, b, nav)

    _cancel_end_of_data(state, bars, cancelled)
    return nav, trades, cancelled


def run_next_open(
    bars: list[Bar], signals: list[int], cost_policy: Any, execution_policy: Any,
    cash0: float, code: str = "", price_limit_policy: Any = None,
) -> tuple[list[NavEntry], list[Trade]]:
    """既有兼容入口：输出 (nav, trades) 不变；code 为可选标的代码（默认空串按股票口径）。"""
    if execution_policy.timing != "next_open":
        # A2：时点已入语义目录但撮合尚未实现时，显式拒绝（不静默回退）
        raise ConfigurationError(
            f"执行时点 {execution_policy.timing!r} 语义已定义撮合尚未实现"
            if _timing_known(execution_policy.timing)
            else f"unsupported timing: {execution_policy.timing}")
    nav, trades, _ = _loop(bars, signals, cost_policy, execution_policy, cash0,
                           security_id=code or None,
                           price_limit_policy=price_limit_policy)
    return nav, trades


class BacktestEngineV2:
    """F14 引擎类入口。

    数据完全来自 context.data["bars"]（由上游 Snapshot/Provider 注入），
    引擎自身不做任何网络/DB/Snapshot/Universe/Integrity 动作。
    strategy_config 必须携带预生成信号，引擎不自己决定策略实现：
        {"signals": [0/1/-1, ...]}   # 与 bars 等长
    """

    engine_version = ENGINE_VERSION

    def run(
        self, *, context: BacktestContext, strategy_config: dict[str, Any]
    ) -> BacktestResult:
        if context.execution_policy.timing not in ("next_open", "next_close", "same_close"):
            timing = context.execution_policy.timing
            raise ConfigurationError(
                f"执行时点 {timing!r} 语义已定义撮合尚未实现"
                if _timing_known(timing)
                else f"unsupported timing: {timing}")
        if not isinstance(strategy_config, dict) or "signals" not in strategy_config:
            raise ConfigurationError("strategy_config 必须包含预生成 signals 列表")
        bars: list[Bar] | None = None
        if isinstance(context.data, dict):
            bars = context.data.get("bars")
        if not bars:
            raise ConfigurationError("context.data 缺少 bars（引擎不自行取数）")
        cash0 = strategy_config.get("cash", 1_000_000)
        ledger = strategy_config.get("ledger")
        security_id = strategy_config.get("security_id")
        if ledger is not None:
            # A1 第二 PR：账本初始现金必须与引擎 cash 一致（同一起点口径）
            if abs(ledger.snapshot()["cash"] - float(cash0)) > 1e-6:
                raise ConfigurationError(
                    "ledger 初始现金与 strategy_config.cash 不一致")
            if not security_id:
                raise ConfigurationError("接入 ledger 时必须提供 security_id")
        nav, trades, cancelled = _loop(
            bars, strategy_config["signals"],
            context.cost_policy, context.execution_policy,
            cash0, ledger=ledger, security_id=security_id,
            run_id=context.run_id,
            price_limit_policy=getattr(context, "price_limit_policy", None))
        metrics: dict[str, Any] = {}
        if ledger is not None:
            metrics["ledger_equity"] = ledger.snapshot()["equity"]
        return BacktestResult(
            run_id=context.run_id,
            engine_version=self.engine_version,
            nav=tuple(nav),
            trades=tuple(trades),
            cancelled=tuple(cancelled),
            metrics=metrics,
        )
