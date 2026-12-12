"""Ensemble Factor Mining (Combine Multiple Search Methods)."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from quant.services.factor_mining import mine_generated_factors

from .bayes_search import BayesianFactorMiner
from .distributed import DistributedFactorEvaluator
from .gp_search import GPConfig, GPFactorMiner
from .mcts_search import MCTSFactorMiner

if TYPE_CHECKING:
    import pandas as pd

log = logging.getLogger(__name__)


class EnsembleFactorMiner:
    """Ensemble miner combining multiple search strategies."""

    def __init__(
        self,
        panel: dict[str, pd.DataFrame],
        forward_returns: pd.DataFrame,
        methods: list[str] | None = None,
        n_workers: int = 4,
        distributed_backend: str | None = None,
    ) -> None:
        if methods is None:
            methods = ["gp", "bayes", "mcts", "greedy"]
        self.panel = panel
        self.forward_returns = forward_returns
        self.methods: list[str] = methods
        self.n_workers = n_workers
        self.distributed_backend = distributed_backend
        self.results: dict[str, Any] = {}
        self.distributed: Any | None = None

        if distributed_backend:
            self.distributed = DistributedFactorEvaluator(
                backend=distributed_backend, n_workers=n_workers
            )

    def run_gp(
        self,
        config: GPConfig | None = None,
        seed_expressions: list[str] | None = None,
    ) -> Any:
        cfg = config or GPConfig()
        if seed_expressions:
            from dataclasses import replace

            cfg = replace(cfg, seed_expressions=list(seed_expressions))
        miner = GPFactorMiner(self.panel, self.forward_returns, cfg)
        return miner.run()

    def run_bayes(self, n_trials: int = 100, *, seed: int = 42) -> Any:
        miner = BayesianFactorMiner(self.panel, self.forward_returns, seed=seed)
        return miner.run(n_trials=n_trials)

    def run_mcts(
        self,
        max_iterations: int = 500,
        *,
        seed: int | None = None,
        max_depth: int = 4,
        exploration: float = 1.414,
        with_ledger: bool = False,
    ) -> Any:
        miner = MCTSFactorMiner(
            self.panel,
            self.forward_returns,
            max_iterations=max_iterations,
            seed=seed,
            max_depth=max_depth,
            exploration=exploration,
        )
        expression, value = miner.search()
        if with_ledger:
            return expression, value, miner.trial_ledger.to_dict()
        return expression, value

    def run_greedy(self, **kwargs: Any) -> Any:
        return mine_generated_factors(self.panel, self.forward_returns, **kwargs)

    def run_all(self, **kwargs: Any) -> dict[str, Any]:
        """Run all selected methods and combine results."""
        for method in self.methods:
            try:
                if method == "gp":
                    config = GPConfig(**kwargs.get("gp", {}))
                    self.results["gp"] = self.run_gp(config)
                elif method == "bayes":
                    config = kwargs.get("bayes", {})
                    self.results["bayes"] = self.run_bayes(
                        config.get("n_trials", 50), seed=config.get("seed", 42),
                    )
                elif method == "mcts":
                    config = kwargs.get("mcts", {})
                    expr, val, ledger = self.run_mcts(
                        config.get("max_iterations", 200),
                        seed=config.get("seed"),
                        max_depth=config.get("max_depth", 4),
                        exploration=config.get("exploration", 1.414),
                        with_ledger=True,
                    )
                    self.results["mcts"] = {
                        "expression": expr,
                        "value": val,
                        "trial_ledger": ledger,
                    }
                elif method == "greedy":
                    self.results["greedy"] = self.run_greedy(**kwargs.get("greedy", {}))
            except Exception as e:
                log.warning("Method %s failed: %s", method, e)
                self.results[method] = {"error": str(e)}

        return self.results

    def get_best_factors(self, top_k: int = 10) -> list[dict[str, Any]]:
        """Get best factors from all methods combined."""
        all_factors: list[dict[str, Any]] = []

        if "gp" in self.results and self.results["gp"]:
            ind = self.results["gp"]
            if ind.metrics:
                diagnostics = ind.metrics.to_dict()
                diagnostics.update({
                    "p_value": ind.p_value,
                    "validation_icir": ind.validation_icir,
                    "validation_status": ind.validation_status,
                })
                all_factors.append({
                    "method": "gp",
                    "expression": str(ind.expression),
                    "formula": ind.expression.to_latex(),
                    "score": ind.fitness,
                    "diagnostics": diagnostics,
                    "factor_panel": ind.factor_panel,
                })

        if "bayes" in self.results and self.results["bayes"]:
            res = self.results["bayes"]
            if "best_expression" in res:
                all_factors.append({
                    "method": "bayes",
                    "expression": res["best_expression"],
                    "formula": res.get("formula", ""),
                    "score": res["best_score"],
                    "diagnostics": res["diagnostics"].to_dict(),
                    "factor_panel": res.get("factor"),
                    "factor_builder": res.get("factor_builder"),
                    "parameters": res.get("best_params", {}),
                })

        if "mcts" in self.results and self.results["mcts"]:
            res = self.results["mcts"]
            all_factors.append({
                "method": "mcts",
                "expression": str(res["expression"]),
                "formula": res["expression"].to_latex(),
                "score": res["value"],
                "diagnostics": {},
                "factor_panel": None,
            })

        if "greedy" in self.results and self.results["greedy"]:
            res = self.results["greedy"]
            all_factors.extend(
                {
                    "method": "greedy",
                    "expression": saved["name"],
                    "formula": saved["formula"],
                    "score": saved["score"],
                    "diagnostics": saved["metrics"],
                    "factor_panel": saved.get("factor_panel"),
                    "factor_builder": saved.get("factor_builder"),
                    "parameters": saved.get("parameters", {}),
                }
                for saved in res.get("candidates", res.get("saved", []))
            )

        all_factors.sort(key=lambda x: x["score"], reverse=True)
        return all_factors[:top_k]
