"""Bayesian Optimization Search for factor discovery - 与原文件一致。"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from quant.common.reproducibility import TrialLedger
from quant.factors.mining.diagnostics import (
    evaluate_factor_diagnostics,
)
from quant.factors.mining.operators import OPERATORS
from quant.services.factor_mining import _preprocess_factor_panel

if TYPE_CHECKING:
    import pandas as pd

_BAYES_EXPRESSIONS = {
    "momentum": "ts_returns(close, {window})",
    "mean_reversion": "ts_zscore(close, {window})",
    "volatility": "ts_std(ts_returns(close, 1), {window})",
    "vp_corr": "ts_corr(close, volume, {window})",
    "ts_score": (
        "(close - ts_min(close, {window})) / "
        "(ts_max(close, {window}) - ts_min(close, {window}))"
    ),
    "reversal": "0 - ts_returns(close, {window})",
}


def bayes_candidate(
    operator_name: str,
    window: int,
    parameters: dict[str, Any] | None = None,
) -> Any:
    """Translate a Bayesian operator proposal into the shared AST contract."""
    from quant.factors.mining.canonical import CanonicalizationError, build_candidate

    template = _BAYES_EXPRESSIONS.get(operator_name)
    if template is None:
        raise CanonicalizationError(f"unknown Bayesian operator: {operator_name}")
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise CanonicalizationError("Bayesian window must be a positive integer")
    metadata = dict(parameters or {})
    metadata.update({"operator": operator_name, "window": window})
    return build_candidate(
        template.format(window=window),
        source="bayes",
        hypothesis=f"Bayesian {operator_name} hypothesis at window {window}",
        operator="bayes_operator",
        parameters=metadata,
    )


def _evaluate_bayes_panel(panel: dict[str, pd.DataFrame], expression: str) -> Any:
    from .unified_evaluator import UnifiedEvaluator

    return UnifiedEvaluator(
        panel, panel["close"].pct_change().shift(-1),
    ).evaluate_expression(expression)


try:
    import optuna
except ImportError:  # pragma: no cover - depends on optional installation
    optuna = None
    OPTUNA_AVAILABLE = False
else:
    OPTUNA_AVAILABLE = True


class BayesianFactorMiner:
    """Bayesian Optimization for factor discovery using Optuna."""

    def __init__(
        self,
        panel: dict[str, pd.DataFrame],
        forward_returns: pd.DataFrame,
        study_name: str = "factor_mining",
        storage: str | None = None,
        seed: int = 42,
    ):
        if not OPTUNA_AVAILABLE:
            raise RuntimeError("Optuna not installed. Install with: pip install optuna")
        self.panel = panel
        self.forward_returns = forward_returns
        from .unified_evaluator import UnifiedEvaluator

        self.evaluator = UnifiedEvaluator(panel, forward_returns)
        self.trial_ledger = TrialLedger("advanced_mining_bayes")
        self.study = optuna.create_study(
            study_name=study_name,
            storage=storage,
            direction="maximize",
            load_if_exists=True,
            sampler=optuna.samplers.TPESampler(seed=seed),
        )
        for past_trial in self.study.trials:
            params = dict(past_trial.params)
            self.trial_ledger.record(
                str(params.get("operator", "unknown")),
                params,
                source="bayes_storage",
                status=past_trial.state.name.lower(),
            )

    def _objective(self, trial: optuna.Trial) -> float:
        # Sample hyperparameters
        operator_name = trial.suggest_categorical(
            "operator", [op.name for op in OPERATORS]
        )
        operator = next(op for op in OPERATORS if op.name == operator_name)

        window = trial.suggest_int("window", operator.n_range[0], operator.n_range[1])
        preprocessing = trial.suggest_categorical(
            "preprocessing", ["none", "winsorize", "standardize", "winsorize+standardize"]
        )
        validation_ratio = trial.suggest_float("validation_ratio", 0.1, 0.4)

        candidate = bayes_candidate(operator_name, window, dict(trial.params))

        # Evaluate the same canonical AST used by every other search method.
        factor = self.evaluator.evaluate_expression(candidate.canonical)
        factor = _preprocess_factor_panel(factor, preprocessing)

        diagnostics = evaluate_factor_diagnostics(
            factor, self.forward_returns, validation_ratio=validation_ratio
        )
        self.trial_ledger.record(
            operator_name,
            {
                **dict(trial.params),
                "ast_expression": candidate.canonical,
                "ast_hash": candidate.ast_hash,
            },
            source="bayes",
            p_value=diagnostics.p_value,
            status=diagnostics.validation_status,
        )

        if diagnostics.validation_status != "ok":
            return 0.0
        if abs(diagnostics.validation_icir) < 0.1:
            return 0.0

        return float(diagnostics.composite_score)

    def optimize(self, n_trials: int = 100, timeout: int | None = None) -> dict[str, Any]:
        """Run Bayesian optimization."""
        self.study.optimize(self._objective, n_trials=n_trials, timeout=timeout)

        best_params = self.study.best_params
        best_value = self.study.best_value

        # Build best operator
        operator_name = best_params["operator"]
        operator = next(op for op in OPERATORS if op.name == operator_name)
        from dataclasses import replace
        best_op = replace(operator, default_n=best_params["window"])

        # Final evaluation with best params
        best_candidate = bayes_candidate(
            operator_name, best_params["window"], dict(best_params),
        )
        factor = self.evaluator.evaluate_expression(best_candidate.canonical)
        factor = _preprocess_factor_panel(factor, best_params["preprocessing"])
        factor.name = f"bayes_{operator_name}_{best_params['window']}"

        diagnostics = evaluate_factor_diagnostics(
            factor, self.forward_returns, validation_ratio=best_params["validation_ratio"]
        )
        self.trial_ledger.record(
            operator_name,
            {
                **dict(best_params),
                "ast_expression": best_candidate.canonical,
                "ast_hash": best_candidate.ast_hash,
            },
            source="bayes_final",
            p_value=diagnostics.p_value,
            status=diagnostics.validation_status,
        )

        return {
            "best_expression": factor.name,
            "formula": factor.name,
            "best_params": best_params,
            "best_score": best_value,
            "best_operator": best_op,
            "diagnostics": diagnostics,
            "factor": factor,
            "factor_builder": lambda panel: _preprocess_factor_panel(
                _evaluate_bayes_panel(panel, best_candidate.canonical),
                best_params["preprocessing"],
            ),
            "canonical": best_candidate.canonical,
            "ast_hash": best_candidate.ast_hash,
            "parent_ids": list(best_candidate.parent_ids),
            "hypothesis": best_candidate.hypothesis,
            "complexity": best_candidate.complexity.to_dict(),
            "n_trials": len(self.study.trials),
            "trial_ledger": self.trial_ledger.to_dict(),
        }

    def run(
        self, n_trials: int = 100, timeout: int | None = None
    ) -> dict[str, Any]:
        """Compatibility entry point used by the ensemble miner."""
        return self.optimize(n_trials=n_trials, timeout=timeout)
