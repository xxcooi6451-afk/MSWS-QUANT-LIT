"""GP v2.0 Adaptive Operator Selection"""

import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class OperatorCredit:
    name: str
    credit: float = 1.0
    success_count: int = 0
    usage_count: int = 0
    reward_history: deque[float] = field(default_factory=lambda: deque[float](maxlen=50))

    def update(self, reward: float) -> None:
        self.reward_history.append(reward)
        self.credit = np.mean(self.reward_history) if self.reward_history else 1.0
        self.success_count += 1 if reward > 0 else 0
        self.usage_count += 1

    def get_probability(self, total_credit: float) -> float:
        return self.credit / total_credit if total_credit > 0 else 1.0


class AdaptiveOperatorSelector:
    def __init__(
        self,
        operators: list[str],
        learning_rate: float = 0.1,
        min_prob: float = 0.05,
        reward_window: int = 50,
        strategy: str = 'sab'
    ) -> None:
        self.operators = operators
        self.learning_rate = learning_rate
        self.min_prob = min_prob
        self.strategy = strategy
        del reward_window

        self.credits: dict[str, OperatorCredit] = {op: OperatorCredit(op) for op in operators}
        self.probabilities: dict[str, float] = {op: 1.0 / len(operators) for op in operators}
        self.last_selected: str | None = None
        self.last_reward = 0.0

        self.total_selections = 0
        self.ucb_c = 1.0

    def select(self) -> str:
        if self.strategy == 'ucb':
            return self._select_ucb()
        if self.strategy == 'ap':
            return self._select_ap()
        return self._select_sab()

    def _select_sab(self) -> str:
        total = sum(c.credit for c in self.credits.values())
        probs = {op: c.get_probability(total) for op, c in self.credits.items()}

        for op in self.probabilities:
            self.probabilities[op] = max(probs.get(op, 0), self.min_prob)

        total_p = sum(self.probabilities.values())
        for op in self.probabilities:
            self.probabilities[op] /= total_p

        r = random.random()
        cumsum = 0.0
        for op in self.operators:
            cumsum += self.probabilities[op]
            if r <= cumsum:
                self.last_selected = op
                return op
        return self.operators[-1]

    def _select_ap(self) -> str:
        best_op = max(self.credits.keys(), key=lambda op: self.credits[op].credit)

        for op in self.operators:
            if op == best_op:
                self.probabilities[op] = (1 - self.learning_rate) * self.probabilities[op] + self.learning_rate
            else:
                self.probabilities[op] = (1 - self.learning_rate) * self.probabilities[op]

        for op in self.probabilities:
            self.probabilities[op] = max(self.probabilities[op], self.min_prob)

        total = sum(self.probabilities.values())
        for op in self.probabilities:
            self.probabilities[op] /= total

        r = random.random()
        cumsum = 0.0
        for op in self.operators:
            cumsum += self.probabilities[op]
            if r <= cumsum:
                self.last_selected = op
                return op
        return self.operators[-1]

    def _select_ucb(self) -> str:
        self.total_selections += 1

        ucb_values: dict[str, float] = {}
        for op in self.operators:
            c = self.credits[op]
            if c.usage_count == 0:
                ucb_values[op] = float('inf')
            else:
                exploit = c.credit
                explore = self.ucb_c * math.sqrt(math.log(self.total_selections) / c.usage_count)
                ucb_values[op] = exploit + explore

        best_op = max(ucb_values, key=lambda k: ucb_values[k])
        self.last_selected = best_op
        return best_op

    def update(self, reward: float) -> None:
        if self.last_selected and self.last_selected in self.credits:
            self.credits[self.last_selected].update(reward)
            self.last_reward = reward

    def get_statistics(self) -> dict[str, Any]:
        return {
            'probabilities': self.probabilities.copy(),
            'credits': {op: c.credit for op, c in self.credits.items()},
            'usage_counts': {op: c.usage_count for op, c in self.credits.items()},
            'success_rates': {op: c.success_count / max(c.usage_count, 1) for op, c in self.credits.items()},
        }


class GeneticOperatorManager:
    def __init__(self, config: Any = None) -> None:
        del config
        self.operators = ['mutation', 'crossover', 'reproduction']
        self.selector = AdaptiveOperatorSelector(self.operators, strategy='sab')
        self.last_operation: str | None = None

    def select_operation(self) -> str:
        op = self.selector.select()
        self.last_operation = op
        return op

    def execute_mutation(self, individual: Any, rate: float = 0.3) -> Any:
        del rate
        return individual

    def execute_crossover(self, parent1: Any, parent2: Any, rate: float = 0.7) -> tuple[Any, Any]:
        del rate
        return parent1, parent2

    def execute_reproduction(self, individual: Any) -> Any:
        return individual

    def reward(self, fitness_improvement: float) -> None:
        self.selector.update(fitness_improvement)

    def reward_operation(self, operation: str, fitness_improvement: float) -> None:
        """Credit a specific operation.

        ``AdaptiveOperatorSelector.update`` only credits ``last_selected``,
        so rewarding every operator used in one generation requires setting
        the target explicitly.
        """
        if operation not in self.selector.credits:
            return
        self.selector.last_selected = operation
        self.selector.update(fitness_improvement)

    def get_statistics(self) -> dict[str, Any]:
        return self.selector.get_statistics()


__all__ = [
    'OperatorCredit',
    'AdaptiveOperatorSelector',
    'GeneticOperatorManager',
]
