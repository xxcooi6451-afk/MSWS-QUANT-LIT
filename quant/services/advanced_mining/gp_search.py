"""Genetic Programming Search for factor discovery.

Integrates UnifiedEvaluator for parallel batch evaluation + statistical corrections.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from quant.common.reproducibility import TrialLedger
from quant.factors.mining.gp_v2.statistics.multiple_testing import p_value_from_icir

from .expression_tree import (
    ExpressionGenerator,
    ExprNode,
    validate_and_detect,
)
from .unified_evaluator import FactorMetrics, UnifiedEvaluator, VectorizedConfig


@dataclass
class GPConfig:
    """GP search configuration."""
    population_size: int = 100
    generations: int = 20
    tournament_size: int = 5
    crossover_rate: float = 0.7
    mutation_rate: float = 0.3
    elitism: int = 2
    max_depth: int = 4
    max_nodes: int = 15
    min_icir: float = 0.1
    max_pair_corr: float = 0.7
    validation_ratio: float = 0.2
    preprocessing: str = "winsorize+standardize"

    # Statistical correction configuration
    correction_method: str = "fdr_bh"  # "fdr_bh", "bonferroni", "holm", "none"
    alpha: float = 0.05
    apply_correction: bool = True

    # Fitness weights
    fitness_weight_icir: float = 0.4
    fitness_weight_stability: float = 0.3
    fitness_weight_decay: float = 0.2
    fitness_weight_turnover: float = 0.1

    # Caller-supplied seeds (rich grammar, e.g. screened LLM proposals)
    seed_expressions: list[str] | None = None
    random_seed: int | None = None


@dataclass
class GPIndividual:
    """GP individual."""
    expression: ExprNode
    fitness: float = 0.0
    metrics: FactorMetrics | None = None
    validation_icir: float = 0.0
    validation_status: str = "unknown"
    factor_panel: pd.DataFrame | None = None
    p_value: float = 1.0
    correction_rejected: bool = False
    correction_threshold: float = 0.0
    trial_ledger: dict[str, Any] | None = None


class GPFactorMiner:
    """Genetic Programming factor miner with UnifiedEvaluator integration."""

    def __init__(
        self,
        panel: dict[str, pd.DataFrame],
        forward_returns: pd.DataFrame,
        config: GPConfig | None = None,
        vectorized_config: VectorizedConfig | None = None,
    ):
        self.panel = panel
        self.forward_returns = forward_returns
        self.config = config or GPConfig()
        self.vectorized_config = vectorized_config or VectorizedConfig()

        # Initialize unified evaluator
        self.evaluator = UnifiedEvaluator(
            panel=panel,
            returns_panel=forward_returns,
            config=self.vectorized_config
        )

        self.generator = ExpressionGenerator(
            max_depth=self.config.max_depth,
            max_nodes=self.config.max_nodes,
            features=list(panel),
            seed=self.config.random_seed,
        )
        self.population: list[GPIndividual] = []
        self.best_individual: GPIndividual | None = None
        self.generation = 0
        self.history: list[dict[str, Any]] = []
        self.trial_ledger = TrialLedger("advanced_mining_gp")

    def initialize_population(self) -> None:
        """Create initial population, prioritising caller-supplied seeds.

        Seeds are validated (structure + look-ahead) and placed at the front;
        the population size is preserved by filling the rest randomly.
        """
        self.population = []
        for expression in self.config.seed_expressions or []:
            if len(self.population) >= self.config.population_size:
                break
            try:
                node, issues = validate_and_detect(str(expression))
            except Exception:
                continue
            if issues:
                continue
            self.population.append(GPIndividual(expression=node))

        while len(self.population) < self.config.population_size:
            self.population.append(GPIndividual(expression=self.generator.generate()))

    def evaluate_population(self, n_jobs: int = -1) -> None:
        """Evaluate all individuals in population using parallel batch evaluation with train/val split."""
        expressions = [str(ind.expression) for ind in self.population]

        # Split data into train/validation
        val_ratio = self.config.validation_ratio
        n_dates = len(self.forward_returns)
        split_idx = int(n_dates * (1 - val_ratio))

        train_panel = {k: v.iloc[:split_idx] for k, v in self.panel.items()}
        train_returns = self.forward_returns.iloc[:split_idx]
        val_panel = {k: v.iloc[split_idx:] for k, v in self.panel.items()}
        val_returns = self.forward_returns.iloc[split_idx:]

        # Create evaluators for train and validation
        train_evaluator = UnifiedEvaluator(
            panel=train_panel,
            returns_panel=train_returns,
            config=self.vectorized_config
        )
        val_evaluator = UnifiedEvaluator(
            panel=val_panel,
            returns_panel=val_returns,
            config=self.vectorized_config
        )

        # Evaluate on training data with statistical correction
        metrics_dict = train_evaluator.evaluate_batch(
            expressions,
            n_jobs=n_jobs,
            apply_correction=self.config.apply_correction,
            correction_method=self.config.correction_method,
            alpha=self.config.alpha,
        )

        # Evaluate on validation data (without correction)
        val_metrics_dict = val_evaluator.evaluate_batch(
            expressions,
            n_jobs=n_jobs,
            apply_correction=False,
        )

        # Apply p-value penalty for non-rejected hypotheses
        for ind, expr in zip(self.population, expressions, strict=False):
            metrics = metrics_dict.get(expr)
            val_metrics = val_metrics_dict.get(expr)
            ind.metrics = metrics
            ind.fitness = 0.0

            if metrics and not metrics.error:
                ind.p_value = p_value_from_icir(
                    metrics.icir, int(getattr(self.forward_returns, "shape", (0,))[0] or 0)
                )

                if val_metrics and not val_metrics.error:
                    ind.validation_icir = val_metrics.icir
                    ind.validation_status = 'ok' if val_metrics.icir > self.config.min_icir else 'fail'
                else:
                    ind.validation_icir = 0.0
                    ind.validation_status = 'error'
            else:
                ind.p_value = 1.0
                ind.validation_icir = 0.0
                ind.validation_status = 'error'

            self.trial_ledger.record(
                expr,
                {"validation_ratio": float(val_ratio)},
                source="gp",
                p_value=ind.p_value,
                status=(
                    "ok" if metrics and not metrics.error else "error"
                ),
            )

            if metrics and hasattr(metrics, 'correction_rejected') and not metrics.correction_rejected:
                ind.fitness *= 0.5

        for ind in self.population:
            if ind.metrics and not ind.metrics.error:
                ind.fitness = self._compute_fitness(ind.metrics, ind.validation_icir)

        self.population.sort(key=lambda x: x.fitness, reverse=True)
        if self.best_individual is None or self.population[0].fitness > self.best_individual.fitness:
            src = self.population[0]
            self.best_individual = GPIndividual(
                expression=src.expression,
                fitness=src.fitness,
                metrics=src.metrics,
                validation_icir=src.validation_icir,
                validation_status=src.validation_status,
                factor_panel=src.factor_panel,
                p_value=src.p_value,
                correction_rejected=src.correction_rejected,
                correction_threshold=src.correction_threshold,
            )
    def _compute_fitness(self, metrics: FactorMetrics, validation_icir: float = 0.0) -> float:
        """Compute weighted fitness from metrics."""
        c = self.config
        fitness = (
            c.fitness_weight_icir * max(0.0, float(metrics.icir)) +
            c.fitness_weight_stability * float(metrics.stability) +
            c.fitness_weight_decay * float(metrics.decay) +
            c.fitness_weight_turnover * (1.0 - float(metrics.turnover))
        )
        # Add validation ICIR bonus
        if validation_icir > 0:
            fitness += 0.1 * validation_icir
        return max(0.0, float(fitness))

    def tournament_selection(self) -> GPIndividual:
        """Select individual via tournament selection."""
        tournament: list[GPIndividual] = self.generator.rng.choice(
            self.population,
            size=self.config.tournament_size,
            replace=False
        ).tolist()
        return max(tournament, key=lambda x: x.fitness)

    def evolve_generation(self) -> None:
        """Evolve one generation."""
        new_population = []

        # Elitism
        for i in range(min(self.config.elitism, len(self.population))):
            best_ind = self.population[i]
            new_population.append(GPIndividual(
                expression=best_ind.expression,
                fitness=best_ind.fitness,
                metrics=best_ind.metrics,
                validation_icir=best_ind.validation_icir,
                validation_status=best_ind.validation_status,
                factor_panel=best_ind.factor_panel,
            ))

        # Generate offspring
        while len(new_population) < self.config.population_size:
            if self.generator.rng.random() < self.config.crossover_rate and len(self.population) >= 2:
                parent1 = self.tournament_selection()
                parent2 = self.tournament_selection()
                child_expr = self.generator.crossover(parent1.expression, parent2.expression)
            else:
                parent = self.tournament_selection()
                child_expr = self.generator.mutate(parent.expression, self.config.mutation_rate)

            new_population.append(GPIndividual(expression=child_expr))

        self.population = new_population
        self.generation += 1

    def run(
        self,
        callback: Callable[[int, GPIndividual], None] | None = None,
        n_jobs: int = -1
    ) -> GPIndividual:
        """Run GP evolution."""
        self.initialize_population()

        for gen in range(self.config.generations):
            self.evaluate_population(n_jobs=n_jobs)
            assert self.best_individual is not None
            self.history.append({
                "generation": gen,
                "best_fitness": self.best_individual.fitness,
                "avg_fitness": np.mean([ind.fitness for ind in self.population]),
                "best_expression": str(self.best_individual.expression),
                "best_icir": self.best_individual.metrics.icir if self.best_individual.metrics else 0.0,
            })

            if callback:
                callback(gen, self.best_individual)

            self.evolve_generation()

        # Final evaluation
        self.evaluate_population(n_jobs=n_jobs)
        assert self.best_individual is not None
        self.best_individual.trial_ledger = self.trial_ledger.to_dict()
        return self.best_individual

    def get_best_factors(self, top_k: int = 10) -> list[dict[str, Any]]:
        """Get top-k factors from final population."""
        sorted_pop = sorted(self.population, key=lambda x: x.fitness, reverse=True)
        results = []
        for ind in sorted_pop[:top_k]:
            results.append({
                "expression": str(ind.expression),
                "fitness": ind.fitness,
                "icir": ind.metrics.icir if ind.metrics else 0.0,
                "stability": ind.metrics.stability if ind.metrics else 0.0,
                "decay": ind.metrics.decay if ind.metrics else 0.0,
                "turnover": ind.metrics.turnover if ind.metrics else 1.0,
                "validation_icir": ind.validation_icir,
                "validation_status": ind.validation_status,
                "p_value": ind.p_value,
                "correction_rejected": ind.correction_rejected,
            })
        return results

    def export_history(self) -> pd.DataFrame:
        """Export evolution history as DataFrame."""
        return pd.DataFrame(self.history)


# Backward compatibility - legacy imports
try:
    from .gp_adapter import GPConfig as _LegacyGPConfig
    from .gp_adapter import GPFactorMiner as _LegacyGPFactorMiner
    from .gp_adapter import GPIndividual as _LegacyGPIndividual
except ImportError:
    from .gp_adapter import GPConfig as _LegacyGPConfig
    from .gp_adapter import GPFactorMiner as _LegacyGPFactorMiner
    from .gp_adapter import GPIndividual as _LegacyGPIndividual

__all__: list[str] = [
    "GPConfig",
    "GPIndividual",
    "GPFactorMiner",
    # Legacy
    "_LegacyGPConfig",
    "_LegacyGPFactorMiner",
    "_LegacyGPIndividual",
]
