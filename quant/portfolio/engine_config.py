"""Input validation and immutable setup construction for PortfolioEngine."""
from __future__ import annotations

from typing import Any, Final

from quant.exceptions import ConfigurationError
from quant.policies import EXECUTION_TIMING_SPECS, ExecutionTiming

from .engine_types import ExecutionSetup
from .target_position import normalize_targets

DEFAULT_MAX_POSITION_PCT: Final[float] = 0.2


def validate_targets(context: Any, strategy_config: dict[str, Any]) -> tuple[dict[str, list[int]], dict[str, list[dict[str, Any]]]]:
    """Validate configuration shape and normalize target-position inputs."""
    if not isinstance(strategy_config, dict):
        raise ConfigurationError("strategy_config 必须为 dict")

    targets = strategy_config.get("targets")
    data = context.data if isinstance(context.data, dict) else {}
    bars_map = data.get("bars")
    if not isinstance(bars_map, dict) or not isinstance(targets, dict):
        raise ConfigurationError("需要 data['bars'] 与 targets 均为 {sid: list}")

    normalized = normalize_targets(targets)
    if set(normalized) != set(bars_map):
        raise ConfigurationError("targets 与 bars 的标的集合不一致")
    return normalized, bars_map


def validate_factor_map(factor_map: Any, targets: dict[str, list[int]]) -> dict[str, list[dict[str, str | None]]] | None:
    """校验可选的逐 bar 因子归属表：{sid: [{entry_factor?, exit_factor?}, ...]}。

    形状必须与 targets 对齐；为 None 时返回 None（不使用归属）。
    """
    if factor_map is None:
        return None
    if not isinstance(factor_map, dict):
        raise ConfigurationError("factor_map 必须为 {sid: list} 字典")
    if set(factor_map) != set(targets):
        raise ConfigurationError("factor_map 与 targets 的标的集合不一致")
    for sid, entries in factor_map.items():
        if not isinstance(entries, (list, tuple)):
            raise ConfigurationError(f"factor_map[{sid}] 必须是序列")
        if len(entries) != len(targets[sid]):
            raise ConfigurationError(
                f"factor_map[{sid}] 长度 {len(entries)} 与 targets 不一致"
            )
    return {sid: list(entries) for sid, entries in factor_map.items()}


def validate_calendar(
    targets: dict[str, list[int]],
    bars_map: dict[str, list[dict[str, Any]]],
    sids: tuple[str, ...],
) -> tuple[tuple[str, ...], int]:
    """Validate aligned lengths and a shared date sequence."""
    ref_dates: tuple[str, ...] | None = None
    bar_count: int | None = None
    for sid in sids:
        bars = bars_map[sid]
        target = targets[sid]
        if len(target) != len(bars):
            raise ConfigurationError(
                f"targets[{sid}] 长度 {len(target)} 与 bars 长度 {len(bars)} 不一致"
            )
        dates = tuple(bar["date"] for bar in bars)
        if ref_dates is None:
            ref_dates, bar_count = dates, len(bars)
        elif dates != ref_dates:
            raise ConfigurationError(f"{sid} 日期序列与 {sids[0]} 不一致")
    if ref_dates is None or bar_count is None:
        raise ConfigurationError("至少需要一个标的")
    return ref_dates, bar_count


def _build_risk_chain(strategy_config: dict[str, Any]) -> Any:
    risk = strategy_config.get("risk_chain")
    if risk is None:
        return None
    from .risk import RiskPluginChain

    if isinstance(risk, RiskPluginChain):
        return risk
    return RiskPluginChain(risk)


def validate_cash_and_policies(context: Any, strategy_config: dict[str, Any]) -> dict[str, Any]:
    """Validate cash, ledger, timing, order, position, and risk policies."""
    cash0 = float(strategy_config.get("cash", 1_000_000))
    ledger = strategy_config.get("ledger")
    if ledger is not None and ledger.snapshot()["cash"] != cash0:
        raise ConfigurationError("ledger 初始现金与 strategy_config.cash 不一致")

    timing_spec = EXECUTION_TIMING_SPECS[
        ExecutionTiming(context.execution_policy.timing)
    ]
    cost_policy = context.cost_policy
    max_order_value_pct = float(
        getattr(cost_policy, "max_order_value_pct", 1.0)
    )
    max_position_pct = float(
        strategy_config.get("max_position_pct", DEFAULT_MAX_POSITION_PCT)
    )
    if not 0 < max_order_value_pct <= 1:
        raise ConfigurationError("max_order_value_pct must be in (0, 1]")
    if not 0 < max_position_pct <= 1:
        raise ConfigurationError("max_position_pct must be in (0, 1]")

    return {
        "cash0": cash0,
        "ledger": ledger,
        "timing_spec": timing_spec,
        "cost_policy": cost_policy,
        "slippage_rate": cost_policy.slippage_rate,
        "slippage_config": getattr(cost_policy, "_slippage_config", None),
        "max_wait_bars": context.execution_policy.max_wait_bars,
        "price_limit_policy": getattr(context, "price_limit_policy", None),
        "max_order_value_pct": max_order_value_pct,
        "max_position_pct": max_position_pct,
        "risk_chain": _build_risk_chain(strategy_config),
    }


def _fill_time_suffix(tspec: Any) -> str:
    """Return the fill-time suffix implied by the execution timing."""
    if tspec.price_field == "close" and tspec.fill_bar == "T":
        return "T15:00:01"
    return "T15:00:00" if tspec.price_field == "close" else "T09:30:00"


def build_execution_setup(context: Any, strategy_config: dict[str, Any]) -> ExecutionSetup:
    """Build the fully validated, immutable setup used by the executor."""
    targets, bars_map = validate_targets(context, strategy_config)
    factor_map = validate_factor_map(strategy_config.get("factor_map"), targets)
    sids = tuple(sorted(bars_map))
    dates, bar_count = validate_calendar(targets, bars_map, sids)
    policies = validate_cash_and_policies(context, strategy_config)
    timing_spec = policies["timing_spec"]

    return ExecutionSetup(
        context=context,
        strategy_config=strategy_config,
        bars_map=bars_map,
        targets=targets,
        sids=sids,
        dates=dates,
        bar_count=bar_count,
        cash0=policies["cash0"],
        ledger=policies["ledger"],
        timing_spec=timing_spec,
        price_field=timing_spec.price_field,
        fill_suffix=_fill_time_suffix(timing_spec),
        same_bar_fill=timing_spec.fill_bar == "T",
        cost_policy=policies["cost_policy"],
        slippage_rate=policies["slippage_rate"],
        slippage_config=policies["slippage_config"],
        max_wait_bars=policies["max_wait_bars"],
        price_limit_policy=policies["price_limit_policy"],
        max_order_value_pct=policies["max_order_value_pct"],
        max_position_pct=policies["max_position_pct"],
        risk_chain=policies["risk_chain"],
        entry_factor=strategy_config.get("entry_factor"),
        exit_factor=strategy_config.get("exit_factor"),
        factor_map=factor_map,
    )
