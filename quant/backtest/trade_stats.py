"""Comprehensive trade statistics for backtest analysis.

Reference: Backtrader's analyzer system.
Computes 12 key metrics from round-trip trades.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TradeStats:
    """Summary statistics for a set of round-trip trades."""

    total_trades: int
    win_rate: float
    profit_factor: float
    avg_profit: float
    avg_loss: float
    profit_loss_ratio: float
    max_consecutive_wins: int
    max_consecutive_losses: int
    avg_holding_days: float
    best_trade_pnl: float
    worst_trade_pnl: float
    expectancy: float
    total_pnl: float


def _parse_date(date_str: str) -> Any | None:
    """Safely parse a date string."""
    from datetime import datetime

    try:
        if not date_str or not isinstance(date_str, str):
            return None
        return datetime.fromisoformat(date_str[:10])
    except (ValueError, TypeError):
        return None


def pair_round_trips(trades: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pair buy/sell trades into round-trip positions.

    Args:
        trades: Chronological list of trade dicts with side, price, shares, date.

    Returns:
        List of round-trip dicts with entry/exit info and P&L.
    """
    round_trips: list[dict[str, Any]] = []
    open_buy: dict[str, Any] | None = None

    for trade in trades:
        side = trade.get("side", "").lower()

        if side == "buy":
            open_buy = {
                "entry_date": trade.get("date", ""),
                "entry_price": float(trade.get("price", 0)),
                "shares": int(trade.get("shares", 0)),
                "entry_fee": float(trade.get("fee", 0)),
            }

        elif side == "sell" and open_buy is not None:
            exit_price = float(trade.get("price", 0))
            shares = min(open_buy["shares"], int(trade.get("shares", 0)))
            if shares <= 0:
                open_buy = None
                continue

            exit_fee = float(trade.get("fee", 0))
            gross_pnl = (exit_price - open_buy["entry_price"]) * shares
            total_fees = open_buy["entry_fee"] + exit_fee
            net_pnl = gross_pnl - total_fees

            entry_dt = _parse_date(open_buy["entry_date"])
            exit_dt = _parse_date(trade.get("date", ""))
            holding_days = (exit_dt - entry_dt).days if entry_dt and exit_dt else 0

            round_trips.append(
                {
                    "entry_date": open_buy["entry_date"],
                    "exit_date": trade.get("date", ""),
                    "entry_price": open_buy["entry_price"],
                    "exit_price": exit_price,
                    "shares": shares,
                    "gross_pnl": round(gross_pnl, 2),
                    "fees": round(total_fees, 2),
                    "net_pnl": round(net_pnl, 2),
                    "holding_days": max(holding_days, 0),
                }
            )
            open_buy = None

    return round_trips


def compute_trade_stats(trades: list[dict[str, Any]]) -> TradeStats:
    """Compute comprehensive statistics from a list of trades.

    Args:
        trades: Chronological list of trade dicts (buy/sell pairs).

    Returns:
        TradeStats with 12 key metrics.
    """
    round_trips = pair_round_trips(trades)
    if not round_trips:
        return _empty_stats()

    pnls = [rt["net_pnl"] for rt in round_trips]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    total_trades = len(round_trips)

    return TradeStats(
        total_trades=total_trades,
        win_rate=round(len(wins) / total_trades, 4),
        profit_factor=_safe_ratio(sum(wins), abs(sum(losses))),
        avg_profit=round(sum(wins) / len(wins), 2) if wins else 0.0,
        avg_loss=round(sum(losses) / len(losses), 2) if losses else 0.0,
        profit_loss_ratio=_safe_avg_ratio(wins, losses),
        max_consecutive_wins=_max_streak(pnls, True),
        max_consecutive_losses=_max_streak(pnls, False),
        avg_holding_days=round(
            sum(rt["holding_days"] for rt in round_trips) / total_trades, 1
        ),
        best_trade_pnl=round(max(pnls), 2),
        worst_trade_pnl=round(min(pnls), 2),
        expectancy=round(sum(pnls) / total_trades, 2),
        total_pnl=round(sum(pnls), 2),
    )


def _empty_stats() -> TradeStats:
    return TradeStats(
        total_trades=0,
        win_rate=0.0,
        profit_factor=0.0,
        avg_profit=0.0,
        avg_loss=0.0,
        profit_loss_ratio=0.0,
        max_consecutive_wins=0,
        max_consecutive_losses=0,
        avg_holding_days=0.0,
        best_trade_pnl=0.0,
        worst_trade_pnl=0.0,
        expectancy=0.0,
        total_pnl=0.0,
    )


def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator > 0:
        return round(numerator / denominator, 4)
    return 999.0 if numerator > 0 else 0.0


def _safe_avg_ratio(wins: list[float], losses: list[float]) -> float:
    if not wins or not losses:
        return 999.0 if wins else 0.0
    avg_w = sum(wins) / len(wins)
    avg_l = abs(sum(losses) / len(losses))
    if avg_l == 0:
        return 999.0 if avg_w > 0 else 0.0
    return round(abs(avg_w / avg_l), 4)


def _max_streak(pnls: list[float], positive: bool) -> int:
    """Find maximum consecutive positive or negative streak."""
    max_streak = 0
    current = 0

    for pnl in pnls:
        if (positive and pnl > 0) or (not positive and pnl < 0):
            current += 1
            max_streak = max(max_streak, current)
        else:
            current = 0

    return max_streak
