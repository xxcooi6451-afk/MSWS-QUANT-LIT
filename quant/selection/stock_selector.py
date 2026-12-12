"""Stock Selector Module.

Complete selection pipeline: Factor computation -> Orthogonalization ->
Scoring -> Portfolio Construction -> Validation
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import pandas as pd

from quant.factors.basic_library import compute_library_factor, list_library_factors
from quant.selection.constructor import (
    create_constructor,
)
from quant.selection.orthogonalizer import (
    create_orthogonalizer,
)
from quant.selection.scorer import (
    create_scorer,
)
from quant.selection.tradability import (
    SymbolSnapshot,
    TradabilityResult,
    TradabilityRules,
    filter_tradable,
)

if TYPE_CHECKING:
    from quant.factors.preprocess import FactorPrep


class WeightMethod(StrEnum):
    """Factor weighting methods."""
    EQUAL = "equal"
    IC_WEIGHTED = "ic_weighted"
    RISK_PARITY = "risk_parity"
    REGRESSION = "regression"


class OrthogonalMethod(StrEnum):
    """Factor orthogonalization methods."""
    NONE = "none"
    PCA = "pca"
    GRAM_SCHMIDT = "gram_schmidt"
    IC_DECORRELATE = "ic_decorrelate"


@dataclass
class SelectorConfig:
    """Configuration for stock selector."""
    factor_ids: list[str] = field(default_factory=list)
    weight_method: WeightMethod = WeightMethod.EQUAL
    orthogonal_method: OrthogonalMethod = OrthogonalMethod.NONE
    top_n: int = 20
    max_weight: float = 0.10
    min_weight: float = 0.0
    sector_neutral: bool = False
    market_neutral: bool = False
    long_only: bool = True
    # Portfolio-construction method; see
    # ``quant.selection.constructor.create_constructor`` (e.g. "top_n",
    # "weighted", "risk_budget", "sector_neutral", "optimizer").
    constructor_method: str = "top_n"
    constructor_kwargs: dict[str, Any] = field(default_factory=dict)
    factor_prep: dict[str, FactorPrep] | None = None
    custom_weights: dict[str, float] | None = None
    # Optional selection-stage tradability screen (ST / limit / liquidity /
    # listing age). Disabled by default so existing callers are unaffected.
    tradability: TradabilityRules | None = None


@dataclass
class SelectionResult:
    """Result of stock selection."""
    targets: dict[str, float]
    scores: dict[str, dict[str, float]]
    factors: dict[str, dict[str, float]]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_series(self) -> pd.Series:
        return pd.Series(self.targets)


class StockSelector:
    """Main stock selector class."""

    def __init__(self, config: SelectorConfig):
        self.config = config

        self.orthogonalizer = create_orthogonalizer(config.orthogonal_method)

        self.scorer = create_scorer(config.weight_method)

        self.constructor = create_constructor(
            config.constructor_method,
            top_n=config.top_n,
            max_weight=config.max_weight,
            min_weight=config.min_weight,
            long_only=config.long_only,
            **config.constructor_kwargs,
        )

    def select(
        self,
        universe: list[str],
        panel: dict[str, pd.DataFrame],
        as_of: str | None = None,
        snapshots: Mapping[str, SymbolSnapshot] | None = None,
        covariance: pd.DataFrame | None = None,
        expected_returns: dict[str, float] | None = None,
        current_weights: dict[str, float] | None = None,
        sector_map: dict[str, str] | None = None,
    ) -> SelectionResult:
        tradability: TradabilityResult | None = None
        if self.config.tradability is not None and snapshots is not None:
            tradability = filter_tradable(universe, snapshots, self.config.tradability)
            universe = tradability.kept

        factor_ids = self.config.factor_ids or list_library_factors()
        factor_values = {}

        for fid in factor_ids:
            try:
                frame = compute_library_factor(fid, panel)
                if as_of is not None:
                    cutoff = pd.Timestamp(as_of)
                    frame = frame[frame.index <= cutoff]
                if not frame.empty:
                    for col in frame.columns:
                        vals = frame[col].dropna()
                        if not vals.empty:
                            if fid not in factor_values:
                                factor_values[fid] = {}
                            factor_values[fid][col] = float(vals.iloc[-1])
            except Exception:
                continue

        for fid in factor_values:
            factor_values[fid] = {k: v for k, v in factor_values[fid].items() if k in universe}

        factor_values = self.orthogonalizer.transform(factor_values)

        scores = self.scorer.score(factor_values)
        composite_scores = scores.get("composite", {})

        targets = self.constructor.build(
            composite_scores,
            covariance=covariance,
            expected_returns=expected_returns,
            current_weights=current_weights,
            sector_map=sector_map,
        )

        return SelectionResult(
            targets=targets,
            scores=scores,
            factors=factor_values,
            metadata={
                "n_factors": len(factor_values),
                "n_selected": len(targets),
                "universe_size": len(universe),
                "as_of": as_of,
                "constructor": self.config.constructor_method,
                "tradability": tradability.summary() if tradability is not None else None,
            }
        )


def create_selector(
    factor_ids: list[str] | None = None,
    weight_method: str = "equal",
    orthogonal_method: str = "none",
    top_n: int = 20,
    max_weight: float = 0.10,
    **kwargs
) -> StockSelector:
    config = SelectorConfig(
        factor_ids=factor_ids or [],
        weight_method=WeightMethod(weight_method),
        orthogonal_method=OrthogonalMethod(orthogonal_method),
        top_n=top_n,
        max_weight=max_weight,
        **kwargs
    )
    return StockSelector(config)
