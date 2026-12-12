"""因子级盈亏归因（纯报告逻辑，不参与执行）。

输入是引擎成交流水，其中带 ``entry_factors`` / ``exit_factors`` 数量加权归属。
买入按因子拆股数，卖出按 FIFO 消耗因子批次，把已实现盈亏拆到每个买入因子。
输出同时给出每个卖出因子平掉了多少仓位、对应多少盈亏。
"""
from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from typing import Any


_UNATTRIBUTED = "__unattributed__"


def _weights(trade: Mapping[str, Any], kind: str) -> dict[str, float]:
    """取数量加权归属；缺失时回落到单一名字字段（按整笔数量计）。"""
    weighted = trade.get(f"{kind}_factors")
    if weighted:
        return {str(k): float(v) for k, v in weighted.items()}
    single = trade.get(f"{kind}_factor")
    if single:
        return {str(single): float(trade.get("qty", 0))}
    return {_UNATTRIBUTED: float(trade.get("qty", 0))}


def _process_buy(
    trade: Mapping[str, Any],
    sid: str,
    qty: float,
    price: float,
    fee: float,
    lots: dict[str, deque[dict[str, float | str]]],
    by_entry: dict[str, dict[str, float]],
) -> None:
    """处理买入交易，更新 lots 与 by_entry。"""
    weights = _weights(trade, "entry")
    total_w = sum(weights.values()) or qty
    for name, weight in weights.items():
        share = qty * (weight / total_w)
        lots[sid].append({
            "factor": name, "qty": share, "price": price,
            "fee": fee * (share / qty),
        })
        if name != _UNATTRIBUTED:
            by_entry[name]["trades"] += 1


def _match_lots(
    lot: dict[str, float | str],
    matched: float,
    price: float,
    fee: float,
    qty: float,
) -> tuple[float, float, float]:
    """计算单个 lot 的匹配费用与盈亏，返回 (entry_fee, exit_fee, pnl)。"""
    lot_qty = float(lot["qty"])
    lot_fee = float(lot["fee"])
    lot_price = float(lot["price"])
    entry_fee = (lot_fee * (matched / lot_qty) if lot_qty else 0.0)
    exit_fee = fee * (matched / qty) if qty else 0.0
    pnl = (price - lot_price) * matched - entry_fee - exit_fee
    return entry_fee, exit_fee, pnl


def _update_entry_exit(
    factor_name: str,
    exit_name: str,
    matched: float,
    pnl: float,
    by_entry: dict[str, dict[str, float]],
    by_exit: dict[str, dict[str, float]],
    unattributed_total: float,
) -> float:
    """更新 by_entry/by_exit 统计，返回更新后的 unattributed_total。"""
    if factor_name != _UNATTRIBUTED:
        by_entry[factor_name]["qty"] += matched
        by_entry[factor_name]["pnl"] += pnl
    else:
        unattributed_total += matched
    if exit_name != _UNATTRIBUTED:
        by_exit[exit_name]["trades"] += 1
        by_exit[exit_name]["qty"] += matched
        by_exit[exit_name]["pnl"] += pnl
    return unattributed_total


def _process_sell(
    trade: Mapping[str, Any],
    sid: str,
    qty: float,
    price: float,
    fee: float,
    lots: dict[str, deque[dict[str, float | str]]],
    by_entry: dict[str, dict[str, float]],
    by_exit: dict[str, dict[str, float]],
) -> tuple[float, float, float]:
    """处理卖出交易，返回 (total_pnl, unmatched, unattributed_total)。"""
    weights = _weights(trade, "exit")
    total_w = sum(weights.values()) or qty
    total_pnl = 0.0
    unmatched = 0.0
    unattributed_total = 0.0

    for exit_name, weight in weights.items():
        portion = qty * (weight / total_w)
        consumed = 0.0
        while portion > 1e-9 and lots[sid]:
            lot = lots[sid][0]
            lot_qty = float(lot["qty"])
            matched = min(portion, lot_qty)
            entry_fee, exit_fee, pnl = _match_lots(lot, matched, price, fee, qty)
            factor_name = str(lot["factor"])
            unattributed_total = _update_entry_exit(
                factor_name, exit_name, matched, pnl,
                by_entry, by_exit, unattributed_total
            )
            total_pnl += pnl
            lot["qty"] = lot_qty - matched
            lot["fee"] = float(lot["fee"]) - entry_fee
            portion -= matched
            consumed += matched
            if float(lot["qty"]) <= 1e-9:
                lots[sid].popleft()
        unmatched += qty * (weight / total_w) - consumed

    return total_pnl, unmatched, unattributed_total


def _round_stats(stats: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """格式化统计结果。"""
    return {
        name: {"trades": int(v["trades"]),
               "qty": round(v["qty"], 2),
               "pnl": round(v["pnl"], 2)}
        for name, v in sorted(stats.items())
    }


def factor_pnl_attribution(trades: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """按买卖因子拆解已实现盈亏。"""
    lots: dict[str, deque[dict[str, float | str]]] = defaultdict(deque)
    by_entry: dict[str, dict[str, float]] = defaultdict(
        lambda: {"trades": 0, "qty": 0.0, "pnl": 0.0})
    by_exit: dict[str, dict[str, float]] = defaultdict(
        lambda: {"trades": 0, "qty": 0.0, "pnl": 0.0})
    total_pnl = 0.0
    unmatched = 0.0
    unattributed_total = 0.0

    ordered = sorted(trades, key=lambda t: (t.get("date", ""), t.get("side", "")))
    for trade in ordered:
        sid = trade["security_id"]
        qty = float(trade["qty"])
        price = float(trade["price"])
        fee = float(trade.get("fee", 0.0))
        if qty <= 0:
            continue

        if trade.get("side") == "buy":
            _process_buy(trade, sid, qty, price, fee, lots, by_entry)
            continue

        sell_pnl, sell_unmatched, sell_unattributed = _process_sell(
            trade, sid, qty, price, fee, lots, by_entry, by_exit
        )
        total_pnl += sell_pnl
        unmatched += sell_unmatched
        unattributed_total += sell_unattributed

    return {
        "by_entry_factor": _round_stats(by_entry),
        "by_exit_factor": _round_stats(by_exit),
        "total_pnl": round(total_pnl, 2),
        "unmatched_qty": round(unmatched, 2),
        "unattributed_qty": round(unattributed_total, 2),
    }
