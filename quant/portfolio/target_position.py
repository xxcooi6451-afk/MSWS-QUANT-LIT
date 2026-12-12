"""P0-C: TargetPosition 一等数据类 + 权重→股数换算（A 股 100 股整手）。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from quant.exceptions import ConfigurationError

_EPS = 1e-9


@dataclass(frozen=True)
class TargetPosition:
    """单标的的目标持仓（股数）。A 股口径：qty >= 0，无做空。"""
    security_id: str
    qty: int

    def __post_init__(self) -> None:
        if not self.security_id:
            raise ConfigurationError("security_id 不能为空")
        if int(self.qty) < 0:
            raise ConfigurationError(f"目标股数为负(无做空): {self.qty}")
        object.__setattr__(self, "qty", int(self.qty))


def build_targets(
    weights: dict[str, float], prices: dict[str, float], cash: float,
    lot_size: int = 100
) -> dict[str, int]:
    """权重 → 目标股数。weights/prices 键集合须一致；返回 {sid: qty}。"""
    if set(weights) != set(prices):
        raise ConfigurationError("weights 与 prices 标的集合不一致")
    if lot_size <= 0:
        raise ConfigurationError("lot_size 必须为正")
    total = sum(weights.values())
    if total > 1.0 + _EPS:
        raise ConfigurationError(f"权重和超过 1: {total}")
    out: dict[str, int] = {}
    for sid, w in weights.items():
        if w < -_EPS:
            raise ConfigurationError(f"负权重(无做空): {sid}={w}")
        px = float(prices[sid])
        if px <= 0:
            raise ConfigurationError(f"价格非正: {sid}={px}")
        raw = float(cash) * float(w) / px
        lots = int(raw // lot_size)
        out[sid] = lots * lot_size
    return out


def normalize_targets(targets: dict[str, list[Any]]) -> dict[str, list[int]]:
    """targets 归一为 {sid: [int, ...]}。

    元素可为 int/float 或 TargetPosition；TargetPosition 的 security_id
    必须与 dict key 一致。负数在此兜底（TargetPosition 构造期已拦截）。
    校验失败抛 ConfigurationError（与 portfolio engine 构造契约一致）。
    """
    out: dict[str, list[int]] = {}
    for sid, series in targets.items():
        if not isinstance(series, (list, tuple)):
            raise ConfigurationError(f"targets[{sid}] 必须是序列")
        norm: list[int] = []
        for x in series:
            if isinstance(x, TargetPosition):
                if x.security_id != sid:
                    raise ConfigurationError(
                        f"TargetPosition security_id={x.security_id} "
                        f"与 targets key {sid} 不一致")
                qty = x.qty
            elif isinstance(x, bool) or not isinstance(x, (int, float)):
                raise ConfigurationError(
                    f"targets[{sid}] 元素类型不支持: {type(x).__name__}")
            else:
                qty = int(x)
            if qty < 0:
                raise ConfigurationError(f"targets[{sid}] 含负值（A 股无做空）")
            norm.append(qty)
        out[sid] = norm
    return out
