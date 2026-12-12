"""Deterministic, constrained mutations over the shared canonical AST."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from quant.services.advanced_mining.expression_tree import (
    ExprNode,
    NodeType,
    parse_expression,
)

from .canonical import (
    CanonicalConfig,
    CanonicalizationError,
    FactorCandidate,
    build_candidate,
)


@dataclass(frozen=True)
class VariantConfig:
    windows: tuple[int, ...] = (5, 10, 20, 30, 60)
    max_depth: int = 8
    max_nodes: int = 63

    def __post_init__(self) -> None:
        if not self.windows or any(window < 1 for window in self.windows):
            raise ValueError("variant windows must be non-empty and positive")
        if len(set(self.windows)) != len(self.windows):
            raise ValueError("variant windows must be unique")


class FactorMutator:
    """Create research candidates; promotion remains outside this module."""

    def __init__(
        self,
        config: VariantConfig | None = None,
        *,
        allowed_features: Iterable[str] | Mapping[str, Any] | None = None,
    ) -> None:
        self.config = config or VariantConfig()
        self.allowed_features = allowed_features
        self.canonical_config = CanonicalConfig(
            max_depth=self.config.max_depth,
            max_nodes=self.config.max_nodes,
        )

    def _parent(self, parent: str | FactorCandidate) -> FactorCandidate:
        if isinstance(parent, FactorCandidate):
            return build_candidate(
                parent.canonical,
                source=parent.source,
                parent_ids=parent.parent_ids,
                hypothesis=parent.hypothesis,
                operator=parent.operator,
                parameters=parent.parameters,
                hypothesis_spec=parent.hypothesis_spec,
                config=self.canonical_config,
                allowed_features=self.allowed_features,
            )
        return build_candidate(
            parent,
            source="manual",
            config=self.canonical_config,
            allowed_features=self.allowed_features,
        )

    def _window(self, window: int) -> int:
        if isinstance(window, bool) or not isinstance(window, int):
            raise CanonicalizationError("variant window must be an integer")
        if window not in self.config.windows:
            raise CanonicalizationError(
                f"variant window {window} is outside {self.config.windows}",
            )
        return window

    def _emit(
        self,
        node: ExprNode,
        parents: tuple[FactorCandidate, ...],
        operator: str,
        hypothesis: str,
        parameters: Mapping[str, Any] | None = None,
    ) -> FactorCandidate:
        hypothesis_specs = {
            parent.hypothesis_spec.content_hash: parent.hypothesis_spec
            for parent in parents
            if parent.hypothesis_spec is not None
        }
        return build_candidate(
            str(node),
            source="mutation",
            parent_ids=tuple(parent.ast_hash for parent in parents),
            hypothesis=hypothesis,
            operator=operator,
            parameters=parameters,
            hypothesis_spec=(
                next(iter(hypothesis_specs.values()))
                if len(hypothesis_specs) == 1 else None
            ),
            config=self.canonical_config,
            allowed_features=self.allowed_features,
        )

    def mutate_window(
        self,
        parent: str | FactorCandidate,
        new_window: int,
    ) -> FactorCandidate:
        parent_candidate = self._parent(parent)
        window = self._window(new_window)
        node = parse_expression(parent_candidate.canonical)
        if node.window is None:
            raise CanonicalizationError("window mutation requires a windowed parent")
        if node.window == window:
            raise CanonicalizationError("window mutation must change the window")
        child = ExprNode(node.node_type, node.value, node.children, window)
        return self._emit(
            child,
            (parent_candidate,),
            "window",
            f"Change {node.value} lookback from {node.window} to {window}",
            {"from": node.window, "to": window},
        )

    def mutate_time_series(
        self,
        parent: str | FactorCandidate,
        function: str,
        window: int,
    ) -> FactorCandidate:
        parent_candidate = self._parent(parent)
        allowed = {
            "ts_mean",
            "ts_std",
            "ts_delta",
            "ts_delay",
            "ts_rank",
            "ts_sum",
            "ts_min",
            "ts_max",
        }
        if function not in allowed:
            raise CanonicalizationError(f"unsupported time-series mutation: {function}")
        lookback = self._window(window)
        child = ExprNode(
            NodeType.FUNCTION,
            function,
            (parse_expression(parent_candidate.canonical),),
            lookback,
        )
        return self._emit(
            child,
            (parent_candidate,),
            "time_series",
            f"Apply {function} with a {lookback}-period lookback",
            {"function": function, "window": lookback},
        )

    def mutate_cross_section(
        self,
        parent: str | FactorCandidate,
        function: str,
    ) -> FactorCandidate:
        parent_candidate = self._parent(parent)
        if function not in {"cs_rank", "cs_zscore"}:
            raise CanonicalizationError(
                f"unsupported cross-section mutation: {function}",
            )
        child = ExprNode(
            NodeType.FUNCTION,
            function,
            (parse_expression(parent_candidate.canonical),),
        )
        return self._emit(
            child,
            (parent_candidate,),
            "cross_section",
            f"Compare the parent cross-sectionally with {function}",
            {"function": function},
        )

    def mutate_nonlinear(
        self,
        parent: str | FactorCandidate,
        function: str,
    ) -> FactorCandidate:
        parent_candidate = self._parent(parent)
        if function not in {"ts_abs", "ts_sign", "ts_log", "ts_sqrt"}:
            raise CanonicalizationError(f"unsupported nonlinear mutation: {function}")
        parent_node = parse_expression(parent_candidate.canonical)
        if function in {"ts_log", "ts_sqrt"}:
            parent_node = ExprNode(NodeType.FUNCTION, "ts_abs", (parent_node,))
            if function == "ts_log":
                parent_node = ExprNode(
                    NodeType.OPERATOR,
                    "+",
                    (parent_node, ExprNode(NodeType.CONSTANT, "1")),
                )
        child = ExprNode(NodeType.FUNCTION, function, (parent_node,))
        return self._emit(
            child,
            (parent_candidate,),
            "nonlinear",
            f"Apply a domain-safe {function} transform",
            {"function": function},
        )

    def mutate_conditional(
        self,
        parent: str | FactorCandidate,
        condition: str | FactorCandidate,
    ) -> FactorCandidate:
        parent_candidate = self._parent(parent)
        condition_candidate = self._parent(condition)
        condition_node = parse_expression(condition_candidate.canonical)
        if condition_node.node_type == NodeType.CONSTANT:
            raise CanonicalizationError(
                "conditional mutation requires a varying condition",
            )
        child = ExprNode(
            NodeType.FUNCTION,
            "where",
            (
                condition_node,
                parse_expression(parent_candidate.canonical),
                ExprNode(NodeType.CONSTANT, "0"),
            ),
        )
        return self._emit(
            child,
            (parent_candidate, condition_candidate),
            "conditional",
            "Retain the parent only when the condition is positive",
            {"condition": condition_candidate.canonical},
        )

    def combine(
        self,
        left: str | FactorCandidate,
        right: str | FactorCandidate,
        operator: str,
    ) -> FactorCandidate:
        left_candidate = self._parent(left)
        right_candidate = self._parent(right)
        if operator not in {"+", "-", "*", "/"}:
            raise CanonicalizationError(f"unsupported combination operator: {operator}")
        child = ExprNode(
            NodeType.OPERATOR,
            operator,
            (
                parse_expression(left_candidate.canonical),
                parse_expression(right_candidate.canonical),
            ),
        )
        return self._emit(
            child,
            (left_candidate, right_candidate),
            "combination",
            f"Combine two parents with {operator}",
            {"operator": operator},
        )

    def generate(self, parent: str | FactorCandidate) -> list[FactorCandidate]:
        """Return one deterministic candidate for each applicable category."""
        parent_candidate = self._parent(parent)
        node = parse_expression(parent_candidate.canonical)
        candidates: list[FactorCandidate] = []
        if node.window is not None:
            for window in self.config.windows:
                if window != node.window:
                    candidates.append(self.mutate_window(parent_candidate, window))
                    break
        window = self.config.windows[0]
        candidates.extend(
            [
                self.mutate_time_series(parent_candidate, "ts_delta", window),
                self.mutate_cross_section(parent_candidate, "cs_rank"),
                self.mutate_nonlinear(parent_candidate, "ts_abs"),
                self.mutate_conditional(
                    parent_candidate,
                    f"ts_delta(close, {window})",
                ),
                self.combine(
                    parent_candidate,
                    f"ts_rank(volume, {window})",
                    "+",
                ),
            ],
        )
        unique: dict[str, FactorCandidate] = {}
        for candidate in candidates:
            unique.setdefault(candidate.ast_hash, candidate)
        return list(unique.values())


__all__ = ["FactorMutator", "VariantConfig"]
