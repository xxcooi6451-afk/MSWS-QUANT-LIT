# GP Search Adapter - Integrates GPFactorMiner with UnifiedEvaluator
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from quant.factors.mining.diagnostics import (
    FactorDiagnostics,
    evaluate_factor_diagnostics,
)
from quant.services.factor_mining import _preprocess_factor_panel

from .expression_tree import ExpressionGenerator, ExprNode
from .unified_evaluator import FactorMetrics, UnifiedEvaluator, VectorizedConfig


@dataclass
class GPConfig:
    """Configuration for Genetic Programming search."""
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
    # Fitness weights
    fitness_weight_icir: float = 0.4
    fitness_weight_stability: float = 0.3
    fitness_weight_decay: float = 0.2
    fitness_weight_turnover: float = 0.1
    # Reproducibility: ``None`` keeps entropy-based initialisation.
    seed: int | None = None


@dataclass
class GPIndividual:
    """Individual in GP population."""
    expression: ExprNode
    fitness: float = 0.0
    metrics: FactorMetrics | None = None
    diagnostics: FactorDiagnostics | None = None
    factor_panel: pd.DataFrame | None = None


class GPFactorMiner:
    """
    Genetic Programming for factor discovery with UnifiedEvaluator integration.

    Uses UnifiedEvaluator for comprehensive fitness evaluation including:
    - ICIR (Information Coefficient Information Ratio)
    - Stability (IC consistency)
    - Decay (IC decay over time)
    - Turnover (rank correlation between periods)
    """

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
            seed=self.config.seed,
            features=list(panel),
        )
        self.population: list[GPIndividual] = []
        self.best_individual: GPIndividual | None = None
        self.generation = 0
        self.history: list[dict[str, Any]] = []

    def initialize_population(self) -> None:
        """Create initial random population."""
        self.population = []
        for _ in range(self.config.population_size):
            expr = self.generator.generate()
            self.population.append(GPIndividual(expression=expr))

    def evaluate_individual(self, individual: GPIndividual) -> float:
        """Evaluate fitness of an individual using UnifiedEvaluator."""
        try:
            expr_str = str(individual.expression)

            # Use UnifiedEvaluator for comprehensive metrics
            metrics = self.evaluator.compute_metrics(expr_str)

            if metrics.error:
                individual.fitness = 0.0
                individual.metrics = metrics
                return 0.0

            # Also compute traditional diagnostics for compatibility
            factor = self.evaluator.evaluate_expression(expr_str)
            factor = _preprocess_factor_panel(factor, self.config.preprocessing)
            factor.name = expr_str

            diagnostics = evaluate_factor_diagnostics(
                factor,
                self.forward_returns,
                validation_ratio=self.config.validation_ratio,
            )
            diagnostics = diagnostics.__class__(
                **{**diagnostics.__dict__, "factor_name": expr_str}
            )

            individual.metrics = metrics
            individual.diagnostics = diagnostics
            individual.factor_panel = factor

            # Compute weighted fitness
            fitness = self._compute_fitness(metrics, diagnostics)

            # Apply penalties
            if diagnostics.validation_status != "ok":
                fitness *= 0.5
            if abs(diagnostics.validation_icir) < self.config.min_icir:
                fitness *= 0.7

            return fitness
        except Exception as e:
            individual.fitness = 0.0
            individual.metrics = FactorMetrics(factor_expr=str(individual.expression), error=str(e))
            return 0.0
        else:
            individual.fitness = fitness
            return fitness

    def _compute_fitness(self, metrics: FactorMetrics, diagnostics: FactorDiagnostics) -> float:
        """Compute weighted fitness from metrics and diagnostics."""
        c = self.config
        fitness = (
            c.fitness_weight_icir * max(0.0, float(metrics.icir)) +
            c.fitness_weight_stability * float(metrics.stability) +
            c.fitness_weight_decay * float(metrics.decay) +
            c.fitness_weight_turnover * (1.0 - float(metrics.turnover))  # Lower turnover is better
        )

        # Bonus for good validation ICIR
        if diagnostics.validation_icir > c.min_icir:
            fitness *= 1.1

        return max(0.0, float(fitness))

    def evaluate_population(self) -> None:
        """Evaluate all individuals in population."""
        for ind in self.population:
            self.evaluate_individual(ind)
        self.population.sort(key=lambda x: x.fitness, reverse=True)

        if self.best_individual is None or self.population[0].fitness > self.best_individual.fitness:
            src = self.population[0]
            self.best_individual = GPIndividual(
                expression=src.expression,
                fitness=src.fitness,
                metrics=src.metrics,
                diagnostics=src.diagnostics,
                factor_panel=src.factor_panel,
            )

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

        # Elitism: keep best individuals (copy to avoid reference issues)
        for i in range(min(self.config.elitism, len(self.population))):
            best_ind = self.population[i]
            new_population.append(GPIndividual(
                expression=best_ind.expression,
                fitness=best_ind.fitness,
                metrics=best_ind.metrics,
                diagnostics=best_ind.diagnostics,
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

    def run(self, callback: Callable[[int, GPIndividual], None] | None = None) -> GPIndividual:
        """Run GP evolution."""
        self.initialize_population()

        for gen in range(self.config.generations):
            self.evaluate_population()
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
        self.evaluate_population()
        assert self.best_individual is not None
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
                "validation_icir": ind.diagnostics.validation_icir if ind.diagnostics else 0.0,
                "validation_status": ind.diagnostics.validation_status if ind.diagnostics else "unknown",
            })
        return results

    def export_history(self) -> pd.DataFrame:
        """Export evolution history as DataFrame."""
        return pd.DataFrame(self.history)


__all__ = [
    "GPConfig",
    "GPIndividual",
    "GPFactorMiner",
]
