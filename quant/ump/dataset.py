"""从已完成回测构建裁判训练集（特征 → 交易结果）。"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .features import FeatureConfig, extract_features


@dataclass(frozen=True)
class TradeSample:
    """一笔「开仓决策」的样本：决策点特征 + 最终结果。"""

    security_id: str
    entry_date: str
    exit_date: str
    features: Mapping[str, float]
    pnl: float
    label: int        # 1 = 好交易（pnl > bad_threshold），0 = 坏交易

    def as_row(self, names: Sequence[str]) -> list[float]:
        return [float(self.features.get(name, 0.0)) for name in names]


def build_feature_table(bars_map: Mapping[str, Sequence[Mapping[str, Any]]],
                        config: FeatureConfig | None = None
                        ) -> dict[tuple[str, str], dict[str, float]]:
    """为每个 (sid, date) 预算特征，避免回测中重复计算。"""
    table: dict[tuple[str, str], dict[str, float]] = {}
    for sid, bars in bars_map.items():
        for index, bar in enumerate(bars):
            try:
                table[(sid, bar["date"])] = extract_features(bars, index, config)
            except (IndexError, KeyError, TypeError):
                continue
    return table


def merge_feature_tables(
    base: Mapping[tuple[str, str], Mapping[str, float]],
    extra: Mapping[tuple[str, str], Mapping[str, float]],
) -> dict[tuple[str, str], dict[str, float]]:
    """按 (sid, date) 合并两张特征表（同键合并字典，extra 覆盖同名）。"""
    merged: dict[tuple[str, str], dict[str, float]] = {
        key: dict(value) for key, value in base.items()
    }
    for key, value in extra.items():
        merged.setdefault(key, {}).update(value)
    return merged


def round_trip_samples(
    trades: Sequence[Mapping[str, Any]],
    feature_table: Mapping[tuple[str, str], Mapping[str, float]],
    *,
    bad_threshold: float = 0.0,
) -> list[TradeSample]:
    """把撮合流水按 FIFO 配对成回合交易，并附上**开仓日**的特征。

    只有能取到开仓日特征的回合才会进入样本集。
    """
    open_lots: dict[str, deque] = {}
    samples: list[TradeSample] = []

    ordered = sorted(trades, key=lambda t: (t.get("date", ""), t.get("side", "")))
    for trade in ordered:
        sid = trade["security_id"]
        qty = int(trade["qty"])
        price = float(trade["price"])
        fee = float(trade.get("fee", 0.0))
        date = trade["date"]
        if qty <= 0:
            continue

        if trade.get("side") == "buy":
            open_lots.setdefault(sid, deque()).append(
                {"qty": qty, "price": price, "fee": fee, "date": date}
            )
            continue

        queue = open_lots.get(sid)
        if not queue:
            continue
        remaining = qty
        while remaining > 0 and queue:
            lot = queue[0]
            matched = min(remaining, lot["qty"])
            entry_fee = lot["fee"] * (matched / lot["qty"]) if lot["qty"] else 0.0
            exit_fee = fee * (matched / qty) if qty else 0.0
            pnl = (price - lot["price"]) * matched - entry_fee - exit_fee
            features = feature_table.get((sid, lot["date"]))
            if features is not None:
                samples.append(TradeSample(
                    security_id=sid,
                    entry_date=lot["date"],
                    exit_date=date,
                    features=dict(features),
                    pnl=pnl,
                    label=1 if pnl > bad_threshold else 0,
                ))
            lot["qty"] -= matched
            lot["fee"] -= entry_fee
            remaining -= matched
            if lot["qty"] <= 0:
                queue.popleft()
    return samples
