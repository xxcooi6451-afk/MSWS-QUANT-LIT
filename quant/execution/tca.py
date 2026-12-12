"""Transaction Cost Analysis (plan 6.2).

Evaluates an execution against the three industry-standard benchmarks:

* **IS**（implementation shortfall）：相对决策时点价格的成交成本 +
  未成交部分的机会成本 + 佣金，全部按目标名义金额归一；
* **VWAP**：成交量加权均价（无 volume 时退化为 TWAP）；
* **TWAP**：区间内价格等权平均。

同时输出参与率（成交 / 区间市场成交量）、成交率与费用，供回测-实盘对齐
（"回测成交与实盘撮合对齐误差"）与日报使用。

多资产：``asset_type`` / ``multiplier`` 让同一套口径覆盖 A股 / ETF / 期货——
期货按合约乘数计名义金额，``fee_schedule`` 可用
:mod:`quant.execution.fee_model` 里的费率（股票印花税、ETF 免印花税、期货按手）。
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant.execution.fee_model import FeeSchedule, estimate_commission


@dataclass(frozen=True)
class TCAResult:
    """Cost analysis for one execution."""

    symbol: str
    side: str
    target_quantity: float
    filled_quantity: float
    fill_rate: float
    avg_exec_price: float
    arrival_price: float
    vwap_benchmark: float | None
    twap_benchmark: float | None
    last_market_price: float | None
    participation_rate: float | None
    implementation_shortfall_bps: float
    vwap_slippage_bps: float | None
    twap_slippage_bps: float | None
    spread_cost_bps: float | None
    commission: float
    market_volume: float | None
    is_complete: bool
    notes: list[str] = field(default_factory=list)
    # Multi-asset metadata (defaults keep single-asset behaviour unchanged).
    notional: float = 0.0
    asset_type: str = "stock"
    multiplier: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        def _round(value: float | None) -> float | None:
            return None if value is None else round(float(value), 6)

        return {
            "symbol": self.symbol,
            "side": self.side,
            "target_quantity": _round(self.target_quantity),
            "filled_quantity": _round(self.filled_quantity),
            "fill_rate": _round(self.fill_rate),
            "avg_exec_price": _round(self.avg_exec_price),
            "arrival_price": _round(self.arrival_price),
            "vwap_benchmark": _round(self.vwap_benchmark),
            "twap_benchmark": _round(self.twap_benchmark),
            "last_market_price": _round(self.last_market_price),
            "participation_rate": _round(self.participation_rate),
            "implementation_shortfall_bps": _round(self.implementation_shortfall_bps),
            "vwap_slippage_bps": _round(self.vwap_slippage_bps),
            "twap_slippage_bps": _round(self.twap_slippage_bps),
            "spread_cost_bps": _round(self.spread_cost_bps),
            "commission": _round(self.commission),
            "market_volume": _round(self.market_volume),
            "is_complete": self.is_complete,
            "notional": _round(self.notional),
            "asset_type": self.asset_type,
            "multiplier": _round(self.multiplier),
            "notes": list(self.notes),
        }

    def to_markdown(self, title: str = "交易成本分析（TCA）") -> str:
        payload = self.to_dict()
        lines = [
            f"# {title}",
            "",
            f"- 标的：`{self.symbol}`　方向：{self.side}",
            f"- 目标 / 成交：{payload['target_quantity']} / {payload['filled_quantity']}"
            f"（成交率 {payload['fill_rate']:.2%}）",
            f"- 到达价：{payload['arrival_price']}　成交均价：{payload['avg_exec_price']}",
            f"- VWAP / TWAP：{payload['vwap_benchmark']} / {payload['twap_benchmark']}",
            f"- 实现落差 IS：**{payload['implementation_shortfall_bps']:.2f} bps**",
            f"- VWAP 滑点：{payload['vwap_slippage_bps']} bps　"
            f"TWAP 滑点：{payload['twap_slippage_bps']} bps",
            f"- 参与率：{payload['participation_rate']}　佣金：{payload['commission']}",
            f"- 是否全部成交：{'是' if self.is_complete else '否'}",
        ]
        if payload["notes"]:
            lines += ["", "## 备注", ""] + [f"- {note}" for note in payload["notes"]]
        return "\n".join(lines) + "\n"


def _side_sign(side: str) -> int:
    lowered = str(side).lower()
    if lowered in {"buy", "b", "long"}:
        return 1
    if lowered in {"sell", "s", "short"}:
        return -1
    raise ValueError(f"unknown side: {side!r}")


def _bars_frame(
    market_bars: Sequence[Mapping[str, Any]] | pd.DataFrame | None,
) -> pd.DataFrame:
    if market_bars is None:
        return pd.DataFrame()
    if isinstance(market_bars, pd.DataFrame):
        return market_bars.copy()
    return pd.DataFrame(list(market_bars))


def benchmark_prices(
    market_bars: Sequence[Mapping[str, Any]] | pd.DataFrame | None,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Return ``(vwap, twap, last_price, market_volume)`` for a bar window."""
    frame = _bars_frame(market_bars)
    if frame.empty:
        return None, None, None, None

    price_col = "close" if "close" in frame.columns else None
    if price_col is None:
        raise ValueError("market bars must contain a 'close' column")
    prices = pd.to_numeric(frame[price_col], errors="coerce").dropna()
    if prices.empty:
        return None, None, None, None

    twap = float(prices.mean())
    volume = None
    vwap = twap
    if "volume" in frame.columns:
        volumes = pd.to_numeric(frame["volume"], errors="coerce").fillna(0.0)
        total_volume = float(volumes.sum())
        if total_volume > 0:
            vwap = float((prices * volumes.loc[prices.index]).sum() / total_volume)
        volume = total_volume
    return vwap, twap, float(prices.iloc[-1]), volume


def _parse_fills(
    fills: Sequence[Mapping[str, Any]] | pd.DataFrame,
) -> tuple[float, float]:
    """Return ``(filled_quantity, avg_exec_price)`` from a fills table."""
    frame = (
        fills.copy() if isinstance(fills, pd.DataFrame) else pd.DataFrame(list(fills))
    )
    if frame.empty:
        raise ValueError("fills must contain at least one execution")
    for column in ("price", "quantity"):
        if column not in frame.columns:
            raise ValueError(f"fills must contain a {column!r} column")

    prices = pd.to_numeric(frame["price"], errors="coerce")
    quantities = pd.to_numeric(frame["quantity"], errors="coerce")
    if prices.isna().any() or quantities.isna().any():
        raise ValueError("fills contain non-numeric price/quantity")
    filled = float(quantities.sum())
    if filled <= 0:
        raise ValueError("filled quantity must be positive")
    return filled, float((prices * quantities).sum() / filled)


def _execution_notes(
    *,
    unfilled: float,
    decision_price: float,
    market_volume: float | None,
    arrival_price: float | None,
    multiplier: float = 1.0,
) -> list[str]:
    notes: list[str] = []
    if unfilled > 0:
        notes.append(
            f"未成交 {unfilled:g}（机会成本已计入 IS，决策价 {decision_price:g}）"
        )
    if market_volume is None:
        notes.append("缺少市场成交量：VWAP 退化为 TWAP，参与率不可用")
    if arrival_price is None:
        notes.append("未提供 arrival_price：以区间价格均值作为到达价")
    if abs(float(multiplier) - 1.0) > 1e-12:
        notes.append(f"合约乘数 {float(multiplier):g}：名义金额按乘数计")
    return notes


def _resolve_arrival(
    arrival_price: float | None, twap: float | None, avg_exec: float
) -> float:
    arrival = (
        float(arrival_price)
        if arrival_price is not None
        else (twap if twap is not None else avg_exec)
    )
    if arrival <= 0:
        raise ValueError("arrival_price must be positive")
    return float(arrival)


def _resolve_commission(
    *,
    commission: float,
    fee_schedule: FeeSchedule | None,
    side: str,
    avg_exec: float,
    filled: float,
    asset_type: str,
    multiplier: float,
) -> float:
    if fee_schedule is None:
        return float(commission)
    return estimate_commission(
        side=side,
        price=avg_exec,
        quantity=filled,
        asset_type=asset_type,
        schedule=fee_schedule,
        multiplier=multiplier,
    )


def _cost_metrics(
    *,
    sign: int,
    avg_exec: float,
    arrival: float,
    filled: float,
    decision_price: float,
    unfilled: float,
    commission: float,
    target: float,
    multiplier: float,
) -> tuple[float, float]:
    """Return ``(implementation_shortfall_bps, notional)`` in money terms.

    The contract multiplier scales the money amounts and the notional but
    cancels in the bps ratio, so single-asset numbers are unchanged when it is 1.
    """
    scale = max(float(multiplier), 1e-12)
    notional = arrival * target * scale
    executed_impact = sign * (avg_exec - arrival) * filled * scale
    opportunity = sign * (decision_price - arrival) * unfilled * scale
    is_bps = (executed_impact + opportunity + float(commission)) / notional * 10_000.0
    return is_bps, notional


def _slippage_bps(sign: int, avg_exec: float, benchmark: float | None) -> float | None:
    if benchmark is None or benchmark <= 0:
        return None
    return sign * (avg_exec - benchmark) / benchmark * 10_000.0


def _spread_cost_bps(bid: float | None, ask: float | None) -> float | None:
    """Half the quoted spread relative to mid, in bps (sign-free cost)."""
    if bid is None or ask is None:
        return None
    bid, ask = float(bid), float(ask)
    if bid <= 0 or ask <= 0 or ask < bid:
        return None
    mid = (bid + ask) / 2.0
    return (ask - bid) / 2.0 / mid * 10_000.0


def _quote_from_bars(
    market_bars: Sequence[Mapping[str, Any]] | pd.DataFrame | None,
) -> tuple[float | None, float | None]:
    """Read the last ``bid`` / ``ask`` from a bar frame, if both are present."""
    frame = _bars_frame(market_bars)
    if frame.empty or "bid" not in frame.columns or "ask" not in frame.columns:
        return None, None
    bid = pd.to_numeric(frame["bid"], errors="coerce").dropna()
    ask = pd.to_numeric(frame["ask"], errors="coerce").dropna()
    if bid.empty or ask.empty:
        return None, None
    return float(bid.iloc[-1]), float(ask.iloc[-1])


def _resolve_quote(
    bid: float | None,
    ask: float | None,
    market_bars: Sequence[Mapping[str, Any]] | pd.DataFrame | None,
) -> tuple[float | None, float | None]:
    if bid is not None and ask is not None:
        return bid, ask
    return _quote_from_bars(market_bars)


def _validate_inputs(target: float, multiplier: float) -> None:
    if target <= 0:
        raise ValueError("target_quantity must be positive")
    if float(multiplier) <= 0:
        raise ValueError("multiplier must be positive")


def analyze_execution(
    fills: Sequence[Mapping[str, Any]] | pd.DataFrame,
    *,
    side: str,
    target_quantity: float,
    arrival_price: float | None = None,
    market_bars: Sequence[Mapping[str, Any]] | pd.DataFrame | None = None,
    commission: float = 0.0,
    symbol: str = "",
    asset_type: str = "stock",
    multiplier: float = 1.0,
    fee_schedule: FeeSchedule | None = None,
    bid: float | None = None,
    ask: float | None = None,
) -> TCAResult:
    """Analyse one execution against IS / VWAP / TWAP benchmarks."""
    sign = _side_sign(side)
    target = float(target_quantity)
    _validate_inputs(target, multiplier)
    filled, avg_exec = _parse_fills(fills)
    vwap, twap, last_price, market_volume = benchmark_prices(market_bars)
    arrival = _resolve_arrival(arrival_price, twap, avg_exec)
    fill_rate = min(filled / target, 1.0)
    unfilled = max(target - filled, 0.0)
    decision_price = last_price if last_price is not None else arrival

    used_commission = _resolve_commission(
        commission=commission,
        fee_schedule=fee_schedule,
        side=side,
        avg_exec=avg_exec,
        filled=filled,
        asset_type=asset_type,
        multiplier=multiplier,
    )
    is_bps, notional = _cost_metrics(
        sign=sign,
        avg_exec=avg_exec,
        arrival=arrival,
        filled=filled,
        decision_price=decision_price,
        unfilled=unfilled,
        commission=used_commission,
        target=target,
        multiplier=multiplier,
    )
    notes = _execution_notes(
        unfilled=unfilled,
        decision_price=decision_price,
        market_volume=market_volume,
        arrival_price=arrival_price,
        multiplier=multiplier,
    )

    return TCAResult(
        symbol=symbol,
        side=str(side).lower(),
        target_quantity=target,
        filled_quantity=filled,
        fill_rate=fill_rate,
        avg_exec_price=avg_exec,
        arrival_price=arrival,
        vwap_benchmark=vwap,
        twap_benchmark=twap,
        last_market_price=last_price,
        participation_rate=(filled / market_volume if market_volume else None),
        implementation_shortfall_bps=is_bps,
        vwap_slippage_bps=_slippage_bps(sign, avg_exec, vwap),
        twap_slippage_bps=_slippage_bps(sign, avg_exec, twap),
        spread_cost_bps=_spread_cost_bps(*_resolve_quote(bid, ask, market_bars)),
        commission=used_commission,
        market_volume=market_volume,
        is_complete=unfilled <= 1e-9,
        notes=notes,
        notional=notional,
        asset_type=asset_type,
        multiplier=float(multiplier),
    )


def aggregate_tca(results: Iterable[TCAResult]) -> dict[str, Any]:
    """Aggregate several executions (notional-weighted IS/slippage)."""
    items = list(results)
    if not items:
        return {"count": 0, "implementation_shortfall_bps": 0.0}

    weights = np.array(
        [
            item.arrival_price
            * item.target_quantity
            * float(getattr(item, "multiplier", 1.0))
            for item in items
        ],
        dtype=float,
    )
    total_weight = float(weights.sum()) or 1.0
    is_bps = float(
        np.sum(
            [
                item.implementation_shortfall_bps * w
                for item, w in zip(items, weights, strict=False)
            ]
        )
        / total_weight
    )
    fill_rate = float(
        np.sum([item.fill_rate * w for item, w in zip(items, weights, strict=False)])
        / total_weight
    )
    return {
        "count": len(items),
        "implementation_shortfall_bps": is_bps,
        "fill_rate": fill_rate,
        "total_commission": float(sum(item.commission for item in items)),
        "incomplete": [item.symbol for item in items if not item.is_complete],
    }


def analyze_algorithm_result(
    result: Any,
    *,
    arrival_price: float | None = None,
    market_bars: Sequence[Mapping[str, Any]] | pd.DataFrame | None = None,
    commission: float = 0.0,
    asset_type: str = "stock",
    multiplier: float = 1.0,
    fee_schedule: FeeSchedule | None = None,
    bid: float | None = None,
    ask: float | None = None,
) -> TCAResult:
    """Adapt an execution-algorithm result into a TCA analysis.

    Algorithm results expose only the aggregate fill (``avg_price`` /
    ``filled_quantity``), not per-slice detail, so the TCA is computed on a
    single synthetic fill and the limitation is recorded in ``notes``.
    """
    filled = float(getattr(result, "filled_quantity", 0.0) or 0.0)
    avg_price = getattr(result, "avg_price", None)
    target = float(getattr(result, "target_quantity", 0.0) or 0.0)
    if filled <= 0 or avg_price is None:
        raise ValueError("algorithm result has no fills to analyse")
    if target <= 0:
        target = filled

    analysis = analyze_execution(
        [{"price": float(avg_price), "quantity": filled}],
        side=str(getattr(result, "side", "buy")),
        target_quantity=target,
        arrival_price=arrival_price,
        market_bars=market_bars,
        commission=float(commission),
        symbol=str(getattr(result, "symbol", "")),
        asset_type=asset_type,
        multiplier=multiplier,
        fee_schedule=fee_schedule,
        bid=bid,
        ask=ask,
    )
    notes = list(analysis.notes)
    notes.append("算法仅暴露聚合成交（无逐笔明细），TCA 基于单笔合成成交计算")
    return TCAResult(**{**analysis.__dict__, "notes": notes})


def write_tca_report(
    result: TCAResult,
    path: Path | str,
    *,
    also_markdown: bool = True,
) -> list[Path]:
    """Export the analysis as JSON (+ Markdown)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = result.to_dict()
    payload["generated_at"] = datetime.now().isoformat(timespec="seconds")
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    written = [target]
    if also_markdown:
        markdown_path = target.with_suffix(".md")
        markdown_path.write_text(result.to_markdown(), encoding="utf-8")
        written.append(markdown_path)
    return written


__all__ = [
    "TCAResult",
    "aggregate_tca",
    "analyze_algorithm_result",
    "analyze_execution",
    "benchmark_prices",
    "write_tca_report",
]
