"""Multi-Factor Cross-Sectional Selection Strategy.

Bridges :class:`quant.selection.StockSelector` to the portfolio engine by
turning cross-sectional factor scores into per-bar target positions.

Pipeline per rebalance date ``d``:
  1. Slice the factor panel PIT-safe (all data ``<= d``).
  2. Run ``StockSelector.select(universe, sub_panel, as_of=d)`` -> weights.
  3. Size weights with the decision-date prices -> share quantities.
  4. Hold those quantities until the next rebalance.

The single output consumed by :class:`quant.portfolio.engine.PortfolioEngine`
is ``targets = {sid: [qty_0, qty_1, ...]}`` aligned to ``context.data["bars"]``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from quant.exceptions import ConfigurationError
from quant.portfolio.target_position import build_targets
from quant.selection import (
    OrthogonalMethod,
    SelectorConfig,
    StockSelector,
    SymbolSnapshot,
    TradabilityRules,
    WeightMethod,
)


@dataclass
class MultiFactorConfig:
    """Configuration for the multi-factor selection strategy."""

    factor_ids: list[str] = field(default_factory=list)
    weight_method: str = "equal"
    orthogonal_method: str = "none"
    top_n: int = 30
    max_weight: float = 0.10
    min_weight: float = 0.0
    long_only: bool = True

    # Rebalancing
    rebalance_freq: str = "M"          # "W" (weekly) / "M" (monthly) / "Q" (quarterly) / "D" (daily)
    rebalance_offset: int = 0          # extra bars after period start

    # Sizing
    cash: float = 1_000_000.0
    lot_size: int = 100

    # Optional constraints
    sector_map: dict[str, str] | None = None
    sector_neutral: bool = False
    ic_values: dict[str, float] | None = None
    factor_prep: dict[str, Any] | None = None
    # Selection-stage tradability screen (ST / limit-up / liquidity / age).
    # None keeps the legacy behaviour of scoring the raw universe.
    tradability: TradabilityRules | None = None


@dataclass
class RebalanceRecord:
    """Diagnostics for a single rebalance event."""

    date: str
    weights: dict[str, float]
    targets: dict[str, int]
    scores: dict[str, float]
    n_factors: int
    n_selected: int


@dataclass
class SelectionDiagnostics:
    """Aggregate diagnostics for a single backtest window."""

    rebalances: list[RebalanceRecord] = field(default_factory=list)
    n_rebalances: int = 0
    avg_turnover: float = 0.0
    avg_positions: float = 0.0
    factor_usage: dict[str, int] = field(default_factory=dict)

    def add(self, record: RebalanceRecord, prev_weights: dict[str, float] | None) -> None:
        self.rebalances.append(record)
        self.n_rebalances += 1
        if prev_weights is not None:
            universe = set(record.weights) | set(prev_weights)
            turnover = sum(
                abs(record.weights.get(s, 0.0) - prev_weights.get(s, 0.0))
                for s in universe
            )
            # EMA of turnover for a stable average.
            k = 0.2
            self.avg_turnover = turnover if self.n_rebalances == 1 else (
                (1 - k) * self.avg_turnover + k * turnover
            )
        self.avg_positions = (
            record.n_selected if self.n_rebalances == 1
            else 0.8 * self.avg_positions + 0.2 * record.n_selected
        )
        self.factor_usage[record.date] = record.n_factors


class MultiFactorSelectionStrategy:
    """Cross-sectional multi-factor selection strategy."""

    def __init__(self, config: MultiFactorConfig):
        self.config = config
        self.selector = StockSelector(
            SelectorConfig(
                factor_ids=list(config.factor_ids),
                weight_method=WeightMethod(config.weight_method),
                orthogonal_method=OrthogonalMethod(config.orthogonal_method),
                top_n=config.top_n,
                max_weight=config.max_weight,
                min_weight=config.min_weight,
                long_only=config.long_only,
                sector_neutral=config.sector_neutral,
                tradability=config.tradability,
            )
        )
        if config.ic_values and config.weight_method == "ic_weighted":
            from quant.selection.scorer import ICWeightedScorer
            self.selector.scorer = ICWeightedScorer(config.ic_values)
        self.diagnostics: SelectionDiagnostics = SelectionDiagnostics()

    # -- rebalance date selection -------------------------------------------

    def _rebalance_dates(self, dates: pd.DatetimeIndex) -> list[pd.Timestamp]:
        freq = self.config.rebalance_freq.upper()
        if freq == "D":
            return list(dates)
        if freq == "W":
            periods = dates.to_period("W")
        elif freq == "M":
            periods = dates.to_period("M")
        elif freq == "Q":
            periods = dates.to_period("Q")
        else:
            raise ConfigurationError(
                f"unsupported rebalance_freq: {self.config.rebalance_freq!r}"
            )

        out: list[pd.Timestamp] = []
        seen: set[pd.Period] = set()
        for d, period in zip(dates, periods, strict=False):
            if period in seen:
                continue
            seen.add(period)
            out.append(d)
        # Apply optional offset (shift decision to N bars after period start).
        if self.config.rebalance_offset:
            idx = {d: i for i, d in enumerate(dates)}
            offset = self.config.rebalance_offset
            out = [dates[min(idx[d] + offset, len(dates) - 1)] for d in out]
        return out

    # -- sizing --------------------------------------------------------------

    def _snapshots_for(
        self,
        panel: dict[str, pd.DataFrame],
        decision_date: pd.Timestamp,
        universe: list[str],
    ) -> dict[str, SymbolSnapshot]:
        """Derive per-symbol tradability facts from the panel at ``decision_date``.

        Names and listing ages are not carried by the factor panel, so those
        checks stay off unless a caller enriches the panel. Close/prev_close come
        from the price panel; amount is used for the liquidity screen when the
        panel supplies it.
        """
        close = panel.get("close")
        if close is None or decision_date not in close.index:
            return {}
        row = close.loc[decision_date]
        pos = close.index.get_loc(decision_date)
        prev_row = close.iloc[pos - 1] if isinstance(pos, int) and pos > 0 else None

        amount = panel.get("amount")
        amount_row = amount.loc[decision_date] if amount is not None else None

        snapshots: dict[str, SymbolSnapshot] = {}
        for sid in universe:
            if sid not in row.index:
                continue
            close_px = row.get(sid)
            prev_px = prev_row.get(sid) if prev_row is not None else None
            amt = amount_row.get(sid) if amount_row is not None else None
            prev_close = (
                float(prev_px)
                if prev_px is not None and pd.notna(prev_px)
                else None
            )
            snapshots[sid] = SymbolSnapshot(
                close=float(close_px) if pd.notna(close_px) else None,
                prev_close=prev_close,
                amount=float(amt) if amt is not None and pd.notna(amt) else None,
            )
        return snapshots

    def _size_weights(
        self,
        weights: dict[str, float],
        universe: list[str],
        price_row: pd.Series,
        cash: float,
    ) -> dict[str, int]:
        full_weights = dict.fromkeys(universe, 0.0)
        for sid, w in weights.items():
            if sid in full_weights:
                full_weights[sid] = float(w)

        prices: dict[str, float] = {}
        for sid in universe:
            px = price_row.get(sid)
            if px is None or (isinstance(px, float) and (np.isnan(px) or px <= 0)):
                raise ConfigurationError(f"missing/invalid price for {sid} at rebalance")
            prices[sid] = float(px)

        result: dict[str, int] = build_targets(full_weights, prices, cash, lot_size=self.config.lot_size)
        return result

    # -- main entry ----------------------------------------------------------

    def generate_targets(
        self,
        universe: list[str],
        panel: dict[str, pd.DataFrame],
        prices: pd.DataFrame,
        *,
        as_of: str | None = None,
    ) -> dict[str, list[int]]:
        """Generate per-bar target quantities for every symbol in ``universe``.

        Args:
            universe: tradable symbol list.
            panel: factor panel ``{column: DataFrame(index=date, columns=symbol)}``.
            prices: close-price wide table ``DataFrame(index=date, columns=symbol)``.
            as_of: optional upper bound date (PIT cut) shared by prices/panel.

        Returns:
            ``{sid: [qty_per_bar, ...]}`` aligned to ``prices.index``.
        """
        if not universe:
            raise ConfigurationError("universe must be non-empty")
        missing_px = [s for s in universe if s not in prices.columns]
        if missing_px:
            raise ConfigurationError(f"prices missing symbols: {missing_px}")

        px = prices.loc[:, universe]
        if as_of is not None:
            px = px[px.index <= pd.Timestamp(as_of)]
        if px.empty:
            raise ConfigurationError("prices empty after as_of filter")

        dates = px.index
        rebalance_dates = set(self._rebalance_dates(dates))

        # Current holding quantities, carried forward between rebalances.
        current: dict[str, int] = dict.fromkeys(universe, 0)
        per_bar: dict[str, list[int]] = {sid: [] for sid in universe}

        prev_weights: dict[str, float] | None = None

        for d in dates:
            if d in rebalance_dates:
                sub_panel = {
                    k: v[v.index <= d] for k, v in panel.items()
                }
                snapshots = (
                    self._snapshots_for(panel, d, universe)
                    if self.config.tradability is not None
                    else None
                )
                result = self.selector.select(
                    universe, sub_panel, as_of=str(d.date()), snapshots=snapshots
                )
                price_row = px.loc[d]
                targets_qty = self._size_weights(
                    result.targets, universe, price_row, self.config.cash
                )
                current = {sid: int(targets_qty.get(sid, 0)) for sid in universe}

                record = RebalanceRecord(
                    date=str(d.date()),
                    weights=dict(result.targets),
                    targets=dict(current),
                    scores=dict(result.scores.get("composite", {})),
                    n_factors=int(result.metadata.get("n_factors", 0)),
                    n_selected=len(result.targets),
                )
                self.diagnostics.add(record, prev_weights)
                prev_weights = dict(result.targets)

            for sid in universe:
                per_bar[sid].append(current[sid])

        return per_bar

    def build_strategy_config(
        self,
        universe: list[str],
        panel: dict[str, pd.DataFrame],
        prices: pd.DataFrame,
        *,
        as_of: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Convenience wrapper returning ``strategy_config`` for PortfolioEngine."""
        targets = self.generate_targets(universe, panel, prices, as_of=as_of)
        cfg: dict[str, Any] = {
            "targets": targets,
            "cash": self.config.cash,
        }
        cfg.update(extra)
        return cfg


def create_multi_factor_strategy(
    factor_ids: list[str],
    *,
    weight_method: str = "equal",
    orthogonal_method: str = "none",
    top_n: int = 30,
    max_weight: float = 0.10,
    rebalance_freq: str = "M",
    cash: float = 1_000_000.0,
    lot_size: int = 100,
    sector_map: dict[str, str] | None = None,
    ic_values: dict[str, float] | None = None,
    **kwargs: Any,
) -> MultiFactorSelectionStrategy:
    """Factory for :class:`MultiFactorSelectionStrategy`."""
    config = MultiFactorConfig(
        factor_ids=factor_ids,
        weight_method=weight_method,
        orthogonal_method=orthogonal_method,
        top_n=top_n,
        max_weight=max_weight,
        rebalance_freq=rebalance_freq,
        cash=cash,
        lot_size=lot_size,
        sector_map=sector_map,
        ic_values=ic_values,
        **kwargs,
    )
    return MultiFactorSelectionStrategy(config)
