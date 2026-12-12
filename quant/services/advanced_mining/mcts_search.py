"""Monte Carlo Tree Search for factor discovery - 与原文件一致。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from quant.common.reproducibility import TrialLedger
from quant.factors.mining.diagnostics import (
    evaluate_factor_diagnostics,
)
from quant.services.factor_mining import _preprocess_factor_panel

from .expression_tree import ExpressionGenerator, ExprNode
from .unified_evaluator import UnifiedEvaluator

if TYPE_CHECKING:
    import pandas as pd


@dataclass
class MCTSNode:
    """Node in MCTS tree."""
    expression: ExprNode
    parent: MCTSNode | None = None
    children: list[MCTSNode] = field(default_factory=list)
    visits: int = 0
    total_reward: float = 0.0
    is_terminal: bool = False
    depth: int = 0

    def ucb1(self, exploration: float = 1.414) -> float:
        if self.visits == 0:
            return float("inf")
        if self.parent is None:
            return self.total_reward / self.visits
        return (self.total_reward / self.visits) + exploration * math.sqrt(
            math.log(self.parent.visits) / self.visits
        )

    def best_child(self, exploration: float = 1.414) -> MCTSNode:
        return max(self.children, key=lambda c: c.ucb1(exploration))

    def add_child(self, child: MCTSNode) -> None:
        child.parent = self
        self.children.append(child)


class MCTSFactorMiner:
    """Monte Carlo Tree Search for factor discovery."""

    def __init__(
        self,
        panel: dict[str, pd.DataFrame],
        forward_returns: pd.DataFrame,
        max_iterations: int = 1000,
        exploration: float = 1.414,
        max_depth: int = 4,
        seed: int | None = None,
    ):
        self.panel = panel
        self.forward_returns = forward_returns
        self.max_iterations = max_iterations
        self.exploration = exploration
        self.max_depth = max_depth
        self.generator = ExpressionGenerator(
            max_depth=max_depth, features=list(panel), seed=seed,
        )
        self.evaluator = UnifiedEvaluator(panel, forward_returns)
        self.root: MCTSNode | None = None
        self.best_node: MCTSNode | None = None
        self.best_expression: ExprNode | None = None
        self.best_value: float = 0.0
        self.trial_ledger = TrialLedger("advanced_mining_mcts")
        self._last_simulated_expression: ExprNode | None = None

    def _evaluate_expression(self, expr: ExprNode) -> float:
        """Evaluate expression and return composite score."""
        try:
            factor = self.evaluator.evaluate_expression(str(expr))
            factor = _preprocess_factor_panel(factor, "winsorize+standardize")
            diagnostics = evaluate_factor_diagnostics(factor, self.forward_returns)
            self.trial_ledger.record(
                str(expr),
                {"preprocessing": "winsorize+standardize"},
                source="mcts",
                p_value=diagnostics.p_value,
                status=diagnostics.validation_status,
            )
            if diagnostics.validation_status != "ok":
                return 0.0
            return float(diagnostics.composite_score)
        except Exception:
            self.trial_ledger.record(
                str(expr),
                {"preprocessing": "winsorize+standardize"},
                source="mcts",
                status="error",
            )
            return 0.0

    def _expand(self, node: MCTSNode) -> MCTSNode:
        """Expand node by adding a child with mutated expression."""
        mutated = self.generator.mutate(node.expression)
        child = MCTSNode(expression=mutated, depth=node.depth + 1)
        node.add_child(child)
        return child

    def _simulate(self, node: MCTSNode) -> float:
        """Simulate from node to terminal state."""
        # Random mutations until terminal or max depth
        current = node.expression
        for _ in range(self.max_depth - node.depth):
            if self.generator.rng.random() < 0.3:
                current = self.generator.mutate(current)
        self._last_simulated_expression = current
        return self._evaluate_expression(current)

    def _backpropagate(self, node: MCTSNode, value: float) -> None:
        """Backpropagate value up the tree."""
        current: MCTSNode | None = node
        while current is not None:
            current.visits += 1
            current.total_reward += value
            current = current.parent

    def search(self) -> tuple[ExprNode, float]:
        """Run MCTS search."""
        # Initialize with simple expression
        initial_expr = self.generator.generate()
        self.root = MCTSNode(expression=initial_expr)
        self.root.visits = 1
        self.root.total_reward = self._evaluate_expression(initial_expr)
        self.best_node = self.root
        self.best_expression = initial_expr
        self.best_value = self.root.total_reward

        for _iteration in range(self.max_iterations):
            # Selection
            node = self.root
            while node.children and not node.is_terminal:
                node = node.best_child(self.exploration)

            # Expansion
            if not node.is_terminal and node.depth < self.max_depth:
                node = self._expand(node)

            # Simulation
            value = self._simulate(node)

            # Backpropagation
            self._backpropagate(node, value)

            # Update best
            if value > self.best_value:
                self.best_value = value
                self.best_node = node
                self.best_expression = self._last_simulated_expression

        assert self.best_expression is not None
        return self.best_expression, self.best_value
