"""P2 目标生成器：bars_map + cash → {sid: [目标股数/期]}。

等权（equal_weight）：cash 均分各标的，按首 bar open 折算股数；
固定权重（fixed_weight）：cash 乘各标的名目权重折算，权重和允许 <1（余款持币）。
股数向下取整到 lot_size 整手，整个期间维持同一目标（静态一次性建仓）。
"""
from typing import Any

from quant.exceptions import ConfigurationError


def _validate_inputs(
    bars_map: dict[str, list[dict[str, Any]]],
    cash: float, lot_size: int, fee_rate: float
) -> tuple[float, float]:
    if not isinstance(bars_map, dict) or not bars_map:
        raise ConfigurationError("bars_map 必须为非空 {sid: [bar,...]}")
    if lot_size < 1:
        raise ConfigurationError("lot_size 必须 >= 1")
    fee_rate = float(fee_rate)
    if fee_rate < 0:
        raise ConfigurationError("fee_rate 不允许为负")
    cash = float(cash)
    if cash < 0:
        raise ConfigurationError("cash 不允许为负")
    lengths = {sid: len(bars) for sid, bars in bars_map.items()}
    if any(length == 0 for length in lengths.values()):
        raise ConfigurationError("存在空 bars 序列，无法生成目标")
    if len(set(lengths.values())) != 1:
        raise ConfigurationError(f"各标的 bars 长度不一致: {lengths}")
    return cash, fee_rate


def _build_allocation(
    bars_map: dict[str, list[dict[str, Any]]],
    cash: float, mode: str, weights: dict[str, float] | None
) -> dict[str, float]:
    if mode == "equal_weight":
        return {sid: cash / len(bars_map) for sid in bars_map}
    if mode != "fixed_weight":
        raise ConfigurationError(f"未知 mode: {mode!r}")
    if weights is None:
        raise ConfigurationError("fixed_weight 模式必须提供 weights")
    allocation = {}
    for sid in bars_map:
        weight = float(weights.get(sid, 0.0))
        if weight < 0:
            raise ConfigurationError(f"weights[{sid}] 不允许为负")
        allocation[sid] = cash * weight
    return allocation


def _validate_open_prices(bars_map: dict[str, list[dict[str, Any]]]) -> None:
    for sid, bars in bars_map.items():
        if bars[0]["open"] <= 0:
            raise ConfigurationError(f"{sid} 首 bar open 非法: {bars[0]['open']}")


def _target_quantity(allocation: float, open_price: float, lot_size: int, fee_rate: float) -> int:
    lots = int((allocation / (1 + fee_rate)) // (open_price * lot_size))
    return lots * lot_size


def build_targets(
    bars_map: dict[str, list[dict[str, Any]]],
    cash: float, mode: str = "equal_weight",
    weights: dict[str, float] | None = None,
    lot_size: int = 100, fee_rate: float = 0.0
) -> dict[str, list[int]]:
    cash, fee_rate = _validate_inputs(bars_map, cash, lot_size, fee_rate)
    allocation = _build_allocation(bars_map, cash, mode, weights)
    _validate_open_prices(bars_map)

    return {
        sid: [_target_quantity(allocation[sid], bars[0]["open"], lot_size,
                               fee_rate)
              for _ in bars]
        for sid, bars in bars_map.items()
    }
