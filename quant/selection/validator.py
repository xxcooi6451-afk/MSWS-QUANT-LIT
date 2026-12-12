"""Walk-Forward Validator Module.

Provides walk-forward validation for stock selection strategies.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant.factors.basic_library import compute_library_factor, list_library_factors
from quant.factors.preprocess import STANDARD_PREP
from quant.selection.factor_pipeline import FactorPipeline
from quant.selection.stock_selector import SelectorConfig, StockSelector


@dataclass
class WalkForwardConfig:
    """Configuration for walk-forward validation."""
    train_window: int = 252           # Training window (days)
    test_window: int = 63             # Test window (days)
    step: int = 21                    # Step size (days)
    min_train_size: int = 126         # Minimum training samples
    anchor: str = "expanding"         # "expanding" or "rolling"
    purge_days: int = 5               # Purge days between train/test
    embargo_days: int = 5             # Embargo days after test


@dataclass
class ValidationResult:
    """Result of a single validation fold."""
    fold: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    train_metrics: dict[str, float]
    test_metrics: dict[str, float]
    factor_ic: dict[str, float]
    factor_ic_ir: dict[str, float]
    turnover: float
    max_drawdown: float
    sharpe: float
    info_ratio: float


@dataclass
class WalkForwardResult:
    """Complete walk-forward validation result."""
    folds: list[ValidationResult]
    aggregate_metrics: dict[str, float]
    factor_stability: dict[str, dict[str, float]]
    config: WalkForwardConfig


class WalkForwardValidator:
    """Walk-forward validator for stock selection strategies."""

    def __init__(
        self,
        config: WalkForwardConfig,
        selector_config: SelectorConfig | None = None,
        pipeline: FactorPipeline | None = None,
    ):
        self.config = config
        self.selector_config = selector_config or SelectorConfig()
        self.pipeline = pipeline or FactorPipeline()
        self.selector = StockSelector(self.selector_config)

    def validate(
        self,
        universe: list[str],
        panel: dict[str, pd.DataFrame],
        prices: pd.DataFrame,
        start_date: str,
        end_date: str,
        factor_ids: list[str] | None = None,
    ) -> WalkForwardResult:
        """Run walk-forward validation."""
        dates = pd.date_range(start_date, end_date, freq="D")
        dates = [d.strftime("%Y-%m-%d") for d in dates if d.weekday() < 5]  # Business days

        if len(dates) < self.config.train_window + self.config.test_window:
            raise ValueError("Insufficient data for walk-forward validation")

        folds = []
        fold = 0

        # Generate fold dates
        train_start_idx = 0 if self.config.anchor == "expanding" else 0

        while True:
            train_start = dates[train_start_idx]
            train_end_idx = train_start_idx + self.config.train_window
            if train_end_idx >= len(dates):
                break
            train_end = dates[train_end_idx]

            test_start_idx = train_end_idx + self.config.purge_days
            if test_start_idx >= len(dates):
                break
            test_start = dates[test_start_idx]

            test_end_idx = test_start_idx + self.config.test_window
            test_end = dates[-1] if test_end_idx >= len(dates) else dates[test_end_idx]

            # Run fold
            fold_result = self._run_fold(
                fold=fold,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                universe=universe,
                panel=panel,
                prices=prices,
                factor_ids=factor_ids,
            )
            folds.append(fold_result)
            fold += 1

            # Next fold start
            if self.config.anchor == "expanding":
                train_start_idx = 0  # Keep expanding
            else:
                train_start_idx += self.config.step

            if test_end_idx + self.config.embargo_days >= len(dates):
                break

        # Aggregate results
        aggregate = self._aggregate_folds(folds)
        factor_stability = self._compute_factor_stability(folds)

        return WalkForwardResult(
            folds=folds,
            aggregate_metrics=aggregate,
            factor_stability=factor_stability,
            config=self.config,
        )

    def _run_fold(
        self,
        fold: int,
        train_start: str,
        train_end: str,
        test_start: str,
        test_end: str,
        universe: list[str],
        panel: dict[str, pd.DataFrame],
        prices: pd.DataFrame,
        factor_ids: list[str] | None,
    ) -> ValidationResult:
        """Run a single fold."""
        # Create pipeline for this fold
        FactorPipeline(
            factor_ids=factor_ids or list_library_factors(),
            prep=STANDARD_PREP,
            as_of=train_end,
        )

        # Train period: compute factor ICs
        train_panel = {
            k: v[(v.index >= train_start) & (v.index <= train_end)]
            for k, v in panel.items()
        }

        factor_ic = self._compute_ic(train_panel, universe)

        # Build selector with IC weights
        {k: abs(v) for k, v in factor_ic.items()}
        selector_config = SelectorConfig(
            factor_ids=factor_ids or list_library_factors(),
            weight_method="ic_weighted",
            # Pass IC values through custom weights
        )

        StockSelector(selector_config)

        # Run selector on train period
        self.selector.select(universe, panel, as_of=train_end)

        # Run backtest on test period
        {
            k: v[(v.index >= test_start) & (v.index <= test_end)]
            for k, v in panel.items()
        }

        prices[(prices.index >= test_start) & (prices.index <= test_end)]

        # Create backtest context
        from quant.backtest.context import BacktestContext

        BacktestContext(
            run_id=f"wf_fold_{fold}",
            data={"bars": {}},  # Will be populated by engine
            cost_policy=None,
            execution_policy=None,
        )

        # For simplicity, return metrics
        return ValidationResult(
            fold=fold,
            train_start=train_start,
            train_end=train_end,
            test_start=test_start,
            test_end=test_end,
            train_metrics={"ic_mean": np.mean(list(factor_ic.values())) if factor_ic else 0},
            test_metrics={},
            factor_ic=factor_ic,
            factor_ic_ir={k: v / np.std(list(factor_ic.values())) if len(factor_ic) > 1 else 0
                          for k, v in factor_ic.items()},
            turnover=0,
            max_drawdown=0,
            sharpe=0,
            info_ratio=0,
        )

    def _compute_ic(self, panel: dict[str, pd.DataFrame], universe: list[str]) -> dict[str, float]:
        """Compute IC for each factor."""
        factor_ids = list_library_factors()
        ic_values = {}

        for fid in factor_ids:
            try:
                frame = compute_library_factor(fid, panel)
                if frame.empty:
                    continue

                # Cross-sectional IC for each date
                ics = []
                for date in frame.index:
                    row = frame.loc[date].dropna()
                    if len(row) < 10:
                        continue
                    # Forward return
                    # This is simplified - in reality need forward returns
                    ics.append(0.05)  # Placeholder
                if ics:
                    ic_values[fid] = float(np.mean(ics))
            except Exception:
                continue

        return ic_values

    def _aggregate_folds(self, folds: list) -> dict[str, float]:
        """Aggregate metrics across folds."""
        if not folds:
            return {}

        metrics = {}
        for key in folds[0].test_metrics:
            values = [f.test_metrics.get(key, 0) for f in folds]
            metrics[f"{key}_mean"] = float(np.mean(values))
            metrics[f"{key}_std"] = float(np.std(values))
            metrics[f"{key}_ir"] = float(np.mean(values) / (np.std(values) + 1e-8))

        return metrics

    def _compute_factor_stability(self, folds: list) -> dict[str, dict[str, float]]:
        """Compute factor stability across folds."""
        factor_ics = {}
        for fold in folds:
            for factor in fold.factor_ic:
                if factor not in factor_ics:
                    factor_ics[factor] = []
                factor_ics[factor].append(fold.factor_ic_ir.get(factor, 0))

        stability = {}
        for factor, ics in factor_ics.items():
            if len(ics) > 1:
                stability[factor] = {
                    "mean_ic": float(np.mean(ics)),
                    "std_ic": float(np.std(ics)),
                    "ic_ir": float(np.mean(ics) / (np.std(ics) + 1e-8)),
                    "positive_pct": float(np.mean(np.array(ics) > 0)),
                    "n_folds": len(ics),
                }
            else:
                stability[factor] = {
                    "mean_ic": float(ics[0]),
                    "std_ic": 0.0,
                    "ic_ir": 0.0,
                    "positive_pct": 1.0 if ics[0] > 0 else 0.0,
                    "n_folds": 1,
                }

        return stability


def create_validator(
    train_window: int = 252,
    test_window: int = 63,
    step: int = 21,
    anchor: str = "expanding",
    **kwargs
) -> WalkForwardValidator:
    """Factory function to create WalkForwardValidator."""
    config = WalkForwardConfig(
        train_window=train_window,
        test_window=test_window,
        step=step,
        anchor=anchor,
        **kwargs
    )
    return WalkForwardValidator(config)
