"""把现有 ``SignalFn`` 策略适配成 :class:`StrategySpec`，并转成引擎入参。

职责边界：
  - ``make_entry`` / ``make_exit``：按注册名把老策略包装成装配部件
  - ``spec_to_targets``：把装配好的策略跑成组合引擎需要的 ``{sid: [qty,...]}``
  - ``spec_to_strategy_config``：再包一层成 ``PortfolioEngine.run`` 的 strategy_config

阶段 0 范围：单标的（多标的组合请走 ``selection`` 部件 / MultiFactor）。
多买入因子按 ``EntrySpec.weight`` 并行分配资金，持仓合并为同一标的的目标数量。
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from quant.exceptions import ConfigurationError

from .spec import EntrySpec, ExitSpec, OverlayFn, OverlaySpec, SizingSpec, StrategySpec

if TYPE_CHECKING:
    from .legacy import Bar, SignalFn
    from ._base import _DecoratedStrategy


from typing import Callable, Union

def _lookup(key: str) -> SignalFn | _DecoratedStrategy | Callable[[list[dict[str, float]], dict[str, Any] | None], list[int]]:
    # 延迟导入 registry，避免 spec/registry 循环依赖
    from .registry import STRATEGIES

    fn = STRATEGIES.get(key)
    if fn is None:
        known = ", ".join(sorted(STRATEGIES))
        raise ConfigurationError(f"未注册的策略: {key!r}；可用: {known}")
    return fn


def make_exit(key: str, params: Mapping[str, Any] | None = None,
              *, name: str | None = None) -> ExitSpec:
    """按注册名构造卖出因子。"""
    return ExitSpec(name=name or key, signals=_lookup(key), params=dict(params or {}))


def make_entry(key: str, params: Mapping[str, Any] | None = None, *,
               name: str | None = None,
               private_exits: tuple[ExitSpec, ...] = (),
               weight: float = 1.0,
               direction: float = 1.0,
               adaptive: Any = None,
               min_history: int = 60,
               sizing: SizingSpec | None = None) -> EntrySpec:
    """按注册名构造买入因子（可携带专属卖出因子、自适应钩子与仓位策略）。"""
    return EntrySpec(
        name=name or key,
        signals=_lookup(key),
        params=dict(params or {}),
        private_exits=tuple(private_exits),
        weight=weight,
        direction=direction,
        adaptive=adaptive,
        min_history=min_history,
        sizing=sizing,
    )


def make_overlay(apply_fn: OverlayFn, params: Mapping[str, Any] | None = None,
                 *, name: str) -> OverlaySpec:
    """构造信号叠加层，例如 ``make_overlay(apply_atr_stop, {"multiplier": 2}, name="atr")``。"""
    return OverlaySpec(name=name, apply=apply_fn, params=dict(params or {}))


def _run(fn: SignalFn, bars: list[Bar], params: Mapping[str, Any], n: int) -> list[int]:
    out = list(fn(bars, dict(params)))
    if len(out) != n:
        raise ConfigurationError(
            f"信号长度 {len(out)} 与 bar 数 {n} 不一致"
        )
    return out


from typing import Union, Callable
if TYPE_CHECKING:
    from ._base import _DecoratedStrategy
    SignalFnOrDecorated = Union[SignalFn, _DecoratedStrategy, Callable[[list[dict[str, float]], dict[str, Any] | None], list[int]]]


def _run_float(fn: SignalFnOrDecorated, bars: list[Bar], params: Mapping[str, Any], n: int) -> list[float]:
    out = list(fn(bars, dict(params)))
    if len(out) != n:
        raise ConfigurationError(
            f"信号长度 {len(out)} 与 bar 数 {n} 不一致"
        )
    return [float(x) for x in out]


def adaptive_signals(bars: list[Bar], signals: Union[SignalFn, _DecoratedStrategy, Callable[[list[dict[str, float]], dict[str, Any] | None], list[int]]],
                     base_params: Mapping[str, Any],
                     adapt: Any, *, min_history: int = 60) -> list[int]:
    """逐 bar 自适应参数后求信号。

    对第 ``i`` 根只用 ``bars[:i+1]`` 调用 ``adapt`` 与 ``signals``，因此
    **不可能读到未来数据**（代价是 O(n²)，适合中小规模回测）。
    """
    n = len(bars)
    out = [0] * n
    for i in range(min_history - 1, n):
        window = bars[:i + 1]
        params = dict(adapt(window, i, dict(base_params)))
        series = list(signals(window, params))
        if len(series) != i + 1:
            raise ConfigurationError(
                f"自适应信号长度 {len(series)} 与窗口 {i + 1} 不一致"
            )
        out[i] = int(series[-1])
    return out


def adaptive_signals_float(bars: list[Bar], signals: Union[SignalFn, _DecoratedStrategy, Callable[[list[dict[str, float]], dict[str, Any] | None], list[int]]],
                           base_params: Mapping[str, Any],
                           adapt: Any, *, min_history: int = 60) -> list[float]:
    """逐 bar 自适应参数后求信号（返回 float）。"""
    n = len(bars)
    out = [0.0] * n
    for i in range(min_history - 1, n):
        window = bars[:i + 1]
        params = dict(adapt(window, i, dict(base_params)))
        series = list(signals(window, params))
        if len(series) != i + 1:
            raise ConfigurationError(
                f"自适应信号长度 {len(series)} 与窗口 {i + 1} 不一致"
            )
        out[i] = float(series[-1])
    return out


def volatility_adaptive_params(*, lookback: int = 20, threshold: float = 0.02,
                               high_vol_ma: tuple[int, int] = (5, 20),
                               low_vol_ma: tuple[int, int] = (20, 60)) -> Any:
    """按近期已实现波动切换均线周期的自适应函数。

    波动高于 ``threshold``（高波动）用更快的 ``high_vol_ma``，否则用
    ``low_vol_ma``。只用 ``history`` 内部数据计算，无前视。

    Returns:
        ``adapt(history, index, base_params) -> {"short": s, "long": l}``
    """
    def adapt(history: list[Bar], index: int,
              base_params: Mapping[str, Any]) -> dict[str, int]:
        del index, base_params
        closes = [float(b["close"]) for b in history[-(lookback + 1):]]
        rets = [closes[i] / closes[i - 1] - 1.0 for i in range(1, len(closes))]
        if len(rets) < 2:
            short, long = low_vol_ma
            return {"short": short, "long": long}
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / len(rets)
        short, long = high_vol_ma if var ** 0.5 > threshold else low_vol_ma
        return {"short": short, "long": long}

    return adapt


def trend_strength_adaptive_params(
    *, lookback: int = 60, threshold: float = 0.05,
    strong_ma: tuple[int, int] = (5, 20),
    weak_ma: tuple[int, int] = (20, 60),
) -> Any:
    """按趋势强度切换均线周期。

    趋势强度 = |最新收盘 / 近 ``lookback`` 日均值 − 1|：偏离越大说明趋势越明确，
    用更快的 ``strong_ma`` 跟趋势；偏离小（震荡）用更慢的 ``weak_ma`` 减少假信号。
    只用 ``history`` 内部数据，无前视。
    """
    def adapt(history: list[Bar], index: int,
              base_params: Mapping[str, Any]) -> dict[str, int]:
        del index, base_params
        window = history[-(lookback + 1):]
        closes = [float(b["close"]) for b in window]
        if len(closes) < 2:
            short, long = weak_ma
            return {"short": short, "long": long}
        mean = sum(closes) / len(closes)
        if mean <= 0:
            short, long = weak_ma
            return {"short": short, "long": long}
        strength = abs(closes[-1] / mean - 1.0)
        short, long = strong_ma if strength >= threshold else weak_ma
        return {"short": short, "long": long}

    return adapt


def turnover_adaptive_params(
    *, lookback: int = 20, threshold: float = 1.5,
    active_ma: tuple[int, int] = (5, 20),
    calm_ma: tuple[int, int] = (20, 60),
) -> Any:
    """按成交活跃度切换均线周期（换手代理：相对成交量）。

    活跃度 = 近 ``lookback`` 日均量 / 更早同长度均量；放量（> ``threshold``）
    说明市场关注度上升，用更快的 ``active_ma``。缺 volume 字段时退化为 ``calm_ma``。
    只用 ``history`` 内部数据，无前视。
    """
    def adapt(history: list[Bar], index: int,
              base_params: Mapping[str, Any]) -> dict[str, int]:
        del index, base_params
        needed = lookback * 2
        window = history[-needed:]
        volumes = [b.get("volume") for b in window]
        if len(volumes) < needed or any(v is None for v in volumes):
            short, long = calm_ma
            return {"short": short, "long": long}
        recent = [float(v) for v in volumes[-lookback:] if v is not None]
        earlier = [float(v) for v in volumes[:lookback] if v is not None]
        base = sum(earlier) / len(earlier)
        if base <= 0:
            short, long = calm_ma
            return {"short": short, "long": long}
        activity = (sum(recent) / len(recent)) / base
        short, long = active_ma if activity >= threshold else calm_ma
        return {"short": short, "long": long}

    return adapt


def _exit_signal(exits: tuple[ExitSpec, ...], bars: list[Bar],
                 n: int) -> tuple[list[float], list[str | None]]:
    """多卖出因子取「任一触发即卖出」，同时记录**首先触发**的因子名。"""
    merged = [0.0] * n
    names: list[str | None] = [None] * n
    for spec in exits:
        sig = _run_float(spec.signals, bars, spec.params, n)
        for i, value in enumerate(sig):
            if value < 0 and merged[i] == 0:
                merged[i] = -1.0
                names[i] = spec.name
    return merged, names


def _apply_overlay(overlay: OverlaySpec, bars: list[Bar],
                   signals_in: list[float], n: int) -> list[float]:
    """把叠加层作用在买入信号上（如 ATR 止损把 1 改写成 -2）。"""
    out = list(overlay.apply(bars, list(signals_in), dict(overlay.params)))
    if len(out) != n:
        raise ConfigurationError(
            f"叠加层 {overlay.name} 返回长度 {len(out)} 与 bar 数 {n} 不一致"
        )
    return [float(x) for x in out]


def _price(bar: Bar) -> float:
    price = float(bar.get("close") or 0.0)
    if price <= 0:
        raise ConfigurationError("bar.close 必须为正，无法计算目标持仓")
    return price


def _qty(budget: float, price: float, lot_size: int) -> int:
    lots = int(budget // (price * lot_size))
    return max(lots, 0) * lot_size


def _vol_scale(bars: list[Bar], index: int, sizing: SizingSpec) -> float:
    """目标波动 / 近期已实现波动，裁剪到 ``[min_scale, max_scale]``。

    只用 ``bars[:index+1]``（含当根），结构上不可能前视。历史不足或收益样本
    少于两笔时返回 1.0（中性，不改变定量）。
    """
    window = bars[max(0, index - sizing.vol_lookback):index + 1]
    closes = [float(bar["close"]) for bar in window]
    rets = [closes[k] / closes[k - 1] - 1.0
            for k in range(1, len(closes)) if closes[k - 1] > 0]
    if len(rets) < 2:
        return 1.0
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    vol = var ** 0.5
    if vol <= 0:
        return float(sizing.max_scale)
    scale = sizing.target_vol / vol
    return float(min(max(scale, sizing.min_scale), sizing.max_scale))


def _add_weight(bucket: dict[str, Any], kind: str, name: str, qty: int) -> None:
    """累加某因子在该 bar 的贡献股数。

    同时写兼容用的单值键（``entry_factor`` / ``exit_factor``，取首个出现的因子）
    与数量加权的 ``entry`` / ``exit`` 字典，供报告做按数量拆分的归因。
    """
    weights = bucket.setdefault(kind, {})
    weights[name] = weights.get(name, 0) + qty
    bucket.setdefault(f"{kind}_factor", name)


def _entry_signal_series(
    spec: StrategySpec, entry: EntrySpec, bars: list[Bar], n: int
) -> list[float]:
    """Entry signal for one entry, with every spec overlay applied in order."""
    if entry.adaptive is not None:
        sig = adaptive_signals_float(
            bars, entry.signals, entry.params, entry.adaptive,
            min_history=entry.min_history,
        )
    else:
        sig = _run_float(entry.signals, bars, entry.params, n)
    for overlay in spec.overlays:
        sig = _apply_overlay(overlay, bars, sig, n)
    return sig


def _accumulate_positions(
    series: list[float],
    factor_map: list[dict[str, int]],
    bars: list[Bar],
    entry_sig: list[float],
    exit_sig: list[float],
    exit_names: list[str | None],
    *,
    entry_name: str,
    allocation: float,
    sizing: SizingSpec,
) -> None:
    """Walk one entry's signals, accumulating target quantity and attribution.

    ``allocation`` 是该买入因子分到的初始资金切片。

    - ``fixed_fraction``：每次开仓都用固定预算 ``allocation × fraction × buffer``
    - ``equity_fraction``：用该切片**当前现金**定量（赚了放大、亏了收缩），
      避免连续亏损后名义定量超过实际现金而被引擎以 ``insufficient_cash`` 拒单
    - ``vol_target``：在 equity 的基础上再乘「目标波动 / 近期已实现波动」
      （只用历史 K 线，无前视），高波动自动缩量
    """
    lot_size = sizing.lot_size
    scale = sizing.fraction * sizing.cash_buffer
    vol_mode = sizing.mode == "vol_target"
    compounds = sizing.mode in ("equity_fraction", "vol_target")
    cash = float(allocation)
    held = 0
    for i in range(len(series)):
        if held == 0 and entry_sig[i] > 0:
            price = _price(bars[i])
            scale_i = scale * (_vol_scale(bars, i, sizing) if vol_mode else 1.0)
            budget = (cash if compounds else allocation) * scale_i
            held = _qty(budget, price, lot_size)
            if compounds:
                cash -= held * price
            _add_weight(factor_map[i], "entry", entry_name, held)
        elif held > 0 and (entry_sig[i] < 0 or exit_sig[i] < 0):
            closed = held
            if compounds:
                cash += closed * _price(bars[i])
            held = 0
            # 因子自身发出 -1 → 归给买入因子；否则归给触发的卖出因子
            closer = entry_name if entry_sig[i] < 0 else exit_names[i]
            if closer:
                _add_weight(factor_map[i], "exit", closer, closed)
        series[i] += held


def _build_series(spec: StrategySpec, bars_map: Mapping[str, list[Bar]],
                  cash: float | None) -> tuple[dict[str, list[float]], dict[str, list[dict[str, int]]]]:
    """核心换算：返回 (targets, factor_map)。

    ``factor_map[sid][i]`` 记录该 bar 上「谁开的仓 / 谁平的仓」，供引擎做
    逐笔因子归属（对标 abu 的因子生效统计）。

    多标的：资金在标的间**等分**，每个标的自走一遍买卖逻辑；单标的时
    行为与之前完全一致。
    """
    if not bars_map:
        raise ConfigurationError("bars_map 不能为空")
    sizing = spec.sizing or SizingSpec()
    total_budget = float(cash if cash is not None else spec.cash)
    total_weight = sum(entry.weight for entry in spec.entries) or 1.0
    per_symbol_budget = total_budget / len(bars_map)

    targets: dict[str, list[float]] = {}
    factor_maps: dict[str, list[dict[str, int]]] = {}
    for sid in bars_map:
        bars = list(bars_map[sid])
        n = len(bars)
        if n == 0:
            targets[sid] = []
            factor_maps[sid] = []
            continue

        series = [0.0] * n
        factor_map: list[dict[str, int]] = [{} for _ in range(n)]
        for entry in spec.entries:
            entry_sig = _entry_signal_series(spec, entry, bars, n)
            exit_sig, exit_names = _exit_signal(
                spec.exits_for(entry.name), bars, n)
            allocation = per_symbol_budget * (entry.weight / total_weight)
            _accumulate_positions(
                series, factor_map, bars, entry_sig, exit_sig, exit_names,
                entry_name=entry.name, allocation=allocation,
                sizing=entry.sizing or sizing,
            )
        targets[sid] = series
        factor_maps[sid] = factor_map

    return targets, factor_maps


def spec_to_targets(spec: StrategySpec, bars_map: Mapping[str, list[Bar]], *,
                    cash: float | None = None) -> dict[str, list[float]]:
    """把装配好的策略转成组合引擎的目标持仓序列（支持多标的，资金等分）。

    Raises:
        ConfigurationError: bars_map 为空，或 bar/信号形状不合法。
    """
    targets, _ = _build_series(spec, bars_map, cash)
    return targets


def spec_to_targets_with_attribution(
        spec: StrategySpec, bars_map: Mapping[str, list[Bar]], *,
        cash: float | None = None) -> tuple[dict[str, list[float]], dict[str, list[dict[str, int]]]]:
    """同 :func:`spec_to_targets`，额外返回逐 bar 的买卖因子归属。"""
    return _build_series(spec, bars_map, cash)


def spec_to_strategy_config(spec: StrategySpec,
                            bars_map: Mapping[str, list[Bar]], *,
                            cash: float | None = None,
                            **extra: Any) -> dict[str, Any]:
    """转成 ``PortfolioEngine.run(strategy_config=...)`` 可直接消费的字典。"""
    targets, factor_map = spec_to_targets_with_attribution(
        spec, bars_map, cash=cash
    )
    config: dict[str, Any] = {
        "targets": targets,
        "factor_map": factor_map,
        "cash": float(cash if cash is not None else spec.cash),
        "strategy_type": spec.style,
        "strategy_name": spec.name,
        "exit_names": list(spec.exit_names),
    }
    if spec.selection is not None:
        config["selection"] = spec.selection
    if spec.slippage is not None:
        config["slippage"] = spec.slippage
    # 单一买入/卖出因子时可直接归属到因子；多因子需阶段 1 的逐笔归属。
    if len(spec.entries) == 1:
        config["entry_factor"] = spec.entries[0].name
    exit_names = spec.exit_names
    if len(exit_names) == 1:
        config["exit_factor"] = exit_names[0]
    config.update(extra)
    return config


def combine_strategy_targets(
        strategies: list[tuple[StrategySpec, float]],
        bars_map: Mapping[str, list[Bar]], *,
        cash: float | None = None,
) -> tuple[dict[str, list[float]], dict[str, list[dict[str, int]]]]:
    """多策略并行：按权重切分资金后合并目标持仓与因子归属。

    Args:
        strategies: ``[(StrategySpec, weight), ...]``，weight 为相对权重（>0）
        bars_map: 与单策略一致（多标的下每个策略内部再等分资金）
        cash: 资金池；None 时取各策略 cash 之和

    Returns:
        ``(targets, factor_map)``，形状与 :func:`spec_to_targets_with_attribution` 一致。
    """
    if not strategies:
        raise ConfigurationError("combine_strategy_targets 至少需要一个策略")
    weights = [float(w) for _, w in strategies]
    if any(w <= 0 for w in weights):
        raise ConfigurationError("策略权重必须为正")
    total_weight = sum(weights)
    pool = float(cash) if cash is not None else sum(
        spec.cash for spec, _ in strategies
    )

    merged: dict[str, list[float]] = {}
    merged_map: dict[str, list[dict[str, int]]] = {}
    for spec, weight in strategies:
        budget = pool * (float(weight) / total_weight)
        targets, factor_map = _build_series(spec, bars_map, budget)
        for sid, series in targets.items():
            if sid not in merged:
                merged[sid] = [0] * len(series)
                merged_map[sid] = [{} for _ in series]
            for i, qty in enumerate(series):
                merged[sid][i] += qty
                attribution = (factor_map.get(sid) or [{}] * len(series))[i] or {}
                for key in ("entry_factor", "exit_factor"):
                    if attribution.get(key):
                        merged_map[sid][i].setdefault(key, attribution[key])
    return merged, merged_map


def combine_strategy_config(
        strategies: list[tuple[StrategySpec, float]],
        bars_map: Mapping[str, list[Bar]], *,
        cash: float | None = None, **extra: Any) -> dict[str, Any]:
    """多策略并行的 strategy_config（引擎直接可用）。"""
    targets, factor_map = combine_strategy_targets(
        strategies, bars_map, cash=cash
    )
    pool = float(cash) if cash is not None else sum(
        spec.cash for spec, _ in strategies
    )
    config: dict[str, Any] = {
        "targets": targets,
        "factor_map": factor_map,
        "cash": pool,
        "strategy_name": " + ".join(spec.name for spec, _ in strategies),
        "strategy_types": [spec.style for spec, _ in strategies],
    }
    config.update(extra)
    return config
