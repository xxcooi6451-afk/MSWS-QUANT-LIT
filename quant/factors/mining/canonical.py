"""Strict canonical identities for the shared advanced-mining AST.

The canonical form is an identity and cache key, not a second expression
dialect. Parsing and evaluation remain owned by ``advanced_mining``'s
``ExprNode`` implementation.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from quant.research.hypothesis import HypothesisSpec
from quant.services.advanced_mining.expression_tree import (
    GRAMMAR,
    ExpressionValidationError,
    ExprNode,
    NodeType,
    detect_lookahead,
    parse_expression,
    validate_expression,
)

_DEFAULT_FEATURES = frozenset({*GRAMMAR["features"], "vwap", "turnover"})
_GP_V2_BINARY_OPS = {"+": "add", "-": "sub", "*": "mul", "/": "div"}
_GP_V2_ROLLING_OPS = {
    "ts_mean",
    "ts_std",
    "ts_max",
    "ts_min",
    "ts_sum",
    "ts_rank",
    "ts_delta",
    "ts_delay",
}
_GP_V2_UNARY_OPS = {"ts_abs": "abs", "ts_log": "log", "ts_sqrt": "sqrt"}
_GP_V2_CROSS_SECTION_OPS = {"cs_rank", "cs_zscore"}
_LISP_TOKEN_RE = re.compile(r"\(|\)|[^\s()]+")
_LISP_ROLLING_RE = re.compile(
    r"(ts_(?:mean|std|max|min|sum|rank|delta|delay))_([1-9]\d*)",
)
_GP_V2_LEGACY_ONLY_OPS = {
    "pow", "max", "min", "exp", "sin", "cos", "tan", "sigmoid",
}
_GP_V2_LEGACY_ONLY_ROLLING = {
    "ts_zscore", "ts_return", "ts_returns", "ts_corr", "ts_cov", "ts_beta",
    "ts_ema", "ts_rsi", "ts_macd", "ts_bb_upper", "ts_bb_lower",
    "ts_kdj_k", "ts_kdj_d", "ts_atr", "ts_obv", "ts_momentum",
    "ts_williams_r", "ts_cci",
}


class CanonicalizationError(ValueError):
    """An expression cannot enter the shared candidate contract."""


class UnsupportedOperatorError(CanonicalizationError):
    """The canonical AST is valid but the requested backend cannot run it."""


@dataclass(frozen=True)
class CanonicalConfig:
    max_depth: int = 8
    max_nodes: int = 63
    min_window: int = 1
    max_window: int = 120
    allowed_features: frozenset[str] = _DEFAULT_FEATURES

    def __post_init__(self) -> None:
        if self.max_depth < 1 or self.max_nodes < 1:
            raise ValueError("max_depth and max_nodes must be positive")
        if self.min_window < 1 or self.max_window < self.min_window:
            raise ValueError("invalid canonical window bounds")


@dataclass(frozen=True)
class ExpressionComplexity:
    depth: int
    nodes: int

    def to_dict(self) -> dict[str, int]:
        return {"depth": self.depth, "nodes": self.nodes}


@dataclass(frozen=True)
class CanonicalExpression:
    node: ExprNode
    canonical: str
    key: str
    ast_hash: str
    complexity: ExpressionComplexity


@dataclass(frozen=True)
class FactorCandidate:
    expression: str
    canonical: str
    ast_hash: str
    parent_ids: tuple[str, ...]
    hypothesis: str
    complexity: ExpressionComplexity
    source: str
    operator: str
    parameters: dict[str, Any] = field(default_factory=dict)
    hypothesis_spec: HypothesisSpec | None = None

    @property
    def hypothesis_id(self) -> str | None:
        return (
            self.hypothesis_spec.hypothesis_id
            if self.hypothesis_spec is not None else None
        )

    @property
    def hypothesis_version(self) -> str | None:
        return (
            self.hypothesis_spec.hypothesis_version
            if self.hypothesis_spec is not None else None
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "expression": self.expression,
            "canonical": self.canonical,
            "ast_hash": self.ast_hash,
            "parent_ids": list(self.parent_ids),
            "hypothesis": self.hypothesis,
            "complexity": self.complexity.to_dict(),
            "source": self.source,
            "operator": self.operator,
            "parameters": dict(self.parameters),
            "hypothesis_id": self.hypothesis_id,
            "hypothesis_version": self.hypothesis_version,
            "hypothesis_spec": (
                self.hypothesis_spec.to_dict()
                if self.hypothesis_spec is not None else None
            ),
        }


class _ExpressionEvaluator(Protocol):
    def evaluate_expression(self, expression: str) -> Any: ...


@dataclass
class CandidateQueue:
    """Deduplicate canonical candidates before invoking an evaluator."""

    evaluator: _ExpressionEvaluator | None = None
    config: CanonicalConfig = CanonicalConfig()
    allowed_features: Iterable[str] | Mapping[str, Any] | None = None
    _candidates: dict[str, FactorCandidate] = field(
        default_factory=dict,
        init=False,
    )

    @property
    def candidates(self) -> tuple[FactorCandidate, ...]:
        return tuple(self._candidates.values())

    def add(
        self,
        expression: str | FactorCandidate,
        *,
        source: str = "manual",
        parent_ids: Iterable[str] = (),
        hypothesis: str = "",
        operator: str = "proposal",
        parameters: Mapping[str, Any] | None = None,
        hypothesis_spec: HypothesisSpec | Mapping[str, Any] | None = None,
    ) -> FactorCandidate | None:
        if isinstance(expression, FactorCandidate):
            source = expression.source
            parent_ids = expression.parent_ids
            hypothesis = expression.hypothesis
            operator = expression.operator
            parameters = expression.parameters
            hypothesis_spec = expression.hypothesis_spec
            expression = expression.canonical
        candidate = build_candidate(
            expression,
            source=source,
            parent_ids=parent_ids,
            hypothesis=hypothesis,
            operator=operator,
            parameters=parameters,
            hypothesis_spec=hypothesis_spec,
            config=self.config,
            allowed_features=self.allowed_features,
        )
        if candidate.ast_hash in self._candidates:
            existing = self._candidates[candidate.ast_hash]
            if (
                existing.hypothesis_id != candidate.hypothesis_id
                or existing.hypothesis_version != candidate.hypothesis_version
                or (
                    existing.hypothesis_spec is not None
                    and candidate.hypothesis_spec is not None
                    and existing.hypothesis_spec.content_hash
                    != candidate.hypothesis_spec.content_hash
                )
            ):
                raise ValueError("candidate hypothesis identity conflict")
            return None
        self._candidates[candidate.ast_hash] = candidate
        return candidate

    def evaluate(self) -> dict[str, Any]:
        if self.evaluator is None:
            raise ValueError("CandidateQueue.evaluate requires an evaluator")
        for candidate in self._candidates.values():
            if (
                candidate.hypothesis_spec is not None
                and candidate.hypothesis_spec.status != "ready"
            ):
                raise ValueError("draft hypotheses are not ready for evaluation")
        return {
            candidate.ast_hash: self.evaluator.evaluate_expression(
                candidate.canonical,
            )
            for candidate in self._candidates.values()
        }


def _constant(value: float) -> ExprNode:
    if not math.isfinite(value):
        raise CanonicalizationError("constant folding produced a non-finite value")
    if value == 0:
        value = 0.0
    return ExprNode(NodeType.CONSTANT, format(value, ".17g"))


def _number(node: ExprNode) -> float | None:
    if node.node_type != NodeType.CONSTANT:
        return None
    return float(node.value)


def _structural_key(node: ExprNode) -> str:
    payload = [
        "advanced-ast-v1",
        node.node_type.value,
        node.value,
        node.window,
        [_structural_key_payload(child) for child in node.children],
    ]
    return json.dumps(payload, ensure_ascii=True, separators=(",", ":"))


def _structural_key_payload(node: ExprNode) -> list[Any]:
    return [
        node.node_type.value,
        node.value,
        node.window,
        [_structural_key_payload(child) for child in node.children],
    ]


def _normalize_operator(node: ExprNode, children: tuple[ExprNode, ...]) -> ExprNode:
    operator = node.value
    left, right = children
    left_number = _number(left)
    right_number = _number(right)

    if operator == "/" and right_number == 0:
        raise CanonicalizationError("division by a zero constant is outside the domain")
    if (
        left_number is not None
        and right_number is not None
        and operator in {"+", "-", "*"}
    ):
        folded = {
            "+": left_number + right_number,
            "-": left_number - right_number,
            "*": left_number * right_number,
        }[operator]
        return _constant(folded)
    if operator == "+":
        if left_number == 0:
            return right
        if right_number == 0:
            return left
    elif operator == "-":
        if right_number == 0:
            return left
    elif operator == "*":
        if left_number == 1:
            return right
        if right_number == 1:
            return left
    if operator in {"+", "*"}:
        children = tuple(sorted(children, key=_structural_key))
    return ExprNode(NodeType.OPERATOR, operator, children)


def _normalize_node(node: ExprNode) -> ExprNode:
    if node.node_type in {NodeType.FEATURE, NodeType.CONSTANT}:
        if node.node_type == NodeType.CONSTANT:
            return _constant(float(node.value))
        return node

    children = tuple(_normalize_node(child) for child in node.children)
    if node.node_type == NodeType.OPERATOR:
        return _normalize_operator(node, children)

    if node.node_type == NodeType.FUNCTION:
        name = node.value
        child_number = _number(children[0])
        if name == "ts_log" and child_number is not None and child_number <= 0:
            raise CanonicalizationError("ts_log requires a positive constant argument")
        if name == "ts_sqrt" and child_number is not None and child_number < 0:
            raise CanonicalizationError(
                "ts_sqrt requires a non-negative constant argument",
            )
        if name == "ts_abs" and child_number is not None:
            return _constant(abs(child_number))
        if name == "ts_sign" and child_number is not None:
            return _constant((child_number > 0) - (child_number < 0))
        if name == "where" and child_number is not None:
            return children[1] if child_number > 0 else children[2]
        return ExprNode(node.node_type, name, children, node.window)

    raise CanonicalizationError(f"unsupported AST node type: {node.node_type!r}")


def _complexity(node: ExprNode) -> ExpressionComplexity:
    depth = 0
    nodes = 0
    stack = [(node, 1)]
    while stack:
        current, current_depth = stack.pop()
        nodes += 1
        depth = max(depth, current_depth)
        stack.extend((child, current_depth + 1) for child in current.children)
    return ExpressionComplexity(depth=depth, nodes=nodes)


def _check_limits(node: ExprNode, config: CanonicalConfig) -> ExpressionComplexity:
    complexity = _complexity(node)
    if complexity.depth > config.max_depth:
        raise CanonicalizationError(
            f"expression depth {complexity.depth} exceeds {config.max_depth}",
        )
    if complexity.nodes > config.max_nodes:
        raise CanonicalizationError(
            f"expression nodes {complexity.nodes} exceeds {config.max_nodes}",
        )
    return complexity


def _validate_features(node: ExprNode, allowed_features: frozenset[str]) -> None:
    if node.node_type == NodeType.FEATURE and node.value not in allowed_features:
        raise CanonicalizationError(f"unknown or disallowed feature: {node.value}")
    for child in node.children:
        _validate_features(child, allowed_features)


def _validate_windows(node: ExprNode, config: CanonicalConfig) -> None:
    if node.node_type == NodeType.FUNCTION and node.window is not None:
        if not config.min_window <= node.window <= config.max_window:
            raise CanonicalizationError(
                f"window {node.window} is outside "
                f"[{config.min_window}, {config.max_window}]",
            )
        if (
            node.value in {"ts_std", "ts_zscore", "ts_corr", "ts_cov"}
            and node.window < 2
        ):
            raise CanonicalizationError(f"{node.value} requires window >= 2")
    for child in node.children:
        _validate_windows(child, config)


def normalize_expression(
    expression: str | ExprNode,
    *,
    config: CanonicalConfig | None = None,
    allowed_features: Iterable[str] | Mapping[str, Any] | None = None,
) -> CanonicalExpression:
    """Validate and normalize one expression without changing its dialect."""
    cfg = config or CanonicalConfig()
    allowed = (
        cfg.allowed_features
        if allowed_features is None
        else frozenset(str(name) for name in allowed_features)
    )
    try:
        original = (
            parse_expression(expression) if isinstance(expression, str) else expression
        )
        validate_expression(original)
    except (ExpressionValidationError, ValueError, SyntaxError, RecursionError) as exc:
        raise CanonicalizationError(f"invalid expression: {exc}") from exc

    _check_limits(original, cfg)
    _validate_features(original, allowed)
    _validate_windows(original, cfg)
    issues = detect_lookahead(original)
    if issues:
        raise CanonicalizationError("look-ahead risk: " + "; ".join(issues))

    try:
        normalized = _normalize_node(original)
        validate_expression(normalized)
    except (ExpressionValidationError, ValueError, SyntaxError, RecursionError) as exc:
        if isinstance(exc, CanonicalizationError):
            raise
        raise CanonicalizationError(f"invalid normalized expression: {exc}") from exc
    _validate_features(normalized, allowed)
    _validate_windows(normalized, cfg)
    complexity = _check_limits(normalized, cfg)
    canonical = str(normalized)
    key = _structural_key(normalized)
    return CanonicalExpression(
        node=normalized,
        canonical=canonical,
        key=key,
        ast_hash=hashlib.sha256(key.encode("ascii")).hexdigest(),
        complexity=complexity,
    )


def canonicalize_expression(
    expression: str | ExprNode,
    *,
    config: CanonicalConfig | None = None,
    allowed_features: Iterable[str] | Mapping[str, Any] | None = None,
) -> str:
    return normalize_expression(
        expression,
        config=config,
        allowed_features=allowed_features,
    ).canonical


def build_candidate(
    expression: str | ExprNode,
    *,
    source: str = "manual",
    parent_ids: Iterable[str] = (),
    hypothesis: str = "",
    operator: str = "proposal",
    parameters: Mapping[str, Any] | None = None,
    hypothesis_spec: HypothesisSpec | Mapping[str, Any] | None = None,
    config: CanonicalConfig | None = None,
    allowed_features: Iterable[str] | Mapping[str, Any] | None = None,
) -> FactorCandidate:
    if not source:
        raise ValueError("candidate source must be non-empty")
    normalized = normalize_expression(
        expression,
        config=config,
        allowed_features=allowed_features,
    )
    structured_hypothesis = (
        HypothesisSpec.from_dict(hypothesis_spec)
        if isinstance(hypothesis_spec, Mapping) else hypothesis_spec
    )
    return FactorCandidate(
        expression=str(expression),
        canonical=normalized.canonical,
        ast_hash=normalized.ast_hash,
        parent_ids=tuple(str(parent) for parent in parent_ids),
        hypothesis=(
            str(hypothesis)
            or (structured_hypothesis.mechanism if structured_hypothesis else "")
        ),
        complexity=normalized.complexity,
        source=source,
        operator=operator,
        parameters=dict(parameters or {}),
        hypothesis_spec=structured_hypothesis,
    )


def _is_commutative_reordering_only(
    original: ExprNode,
    normalized: ExprNode,
) -> bool:
    if (
        original.node_type != normalized.node_type
        or original.value != normalized.value
        or original.window != normalized.window
        or len(original.children) != len(normalized.children)
    ):
        return False
    original_children = original.children
    normalized_children = normalized.children
    if original.node_type == NodeType.OPERATOR and original.value in {"+", "*"}:
        direct = all(
            _is_commutative_reordering_only(left, right)
            for left, right in zip(original_children, normalized_children, strict=True)
        )
        swapped = all(
            _is_commutative_reordering_only(left, right)
            for left, right in zip(
                original_children,
                reversed(normalized_children),
                strict=True,
            )
        )
        return direct or swapped
    return all(
        _is_commutative_reordering_only(left, right)
        for left, right in zip(original_children, normalized_children, strict=True)
    )


def to_gp_v2_lisp(
    expression: str | FactorCandidate,
    *,
    preserve_operand_order: bool = False,
) -> str:
    """Adapt the shared AST to gp_v2, rejecting every unsupported operator."""
    source = (
        expression.canonical
        if isinstance(expression, FactorCandidate)
        else expression
    )
    normalized = normalize_expression(source)
    original = parse_expression(source) if preserve_operand_order else None
    output = normalized.node
    if (
        original is not None
        and _is_commutative_reordering_only(original, normalized.node)
    ):
        output = original

    def convert(node: ExprNode) -> str:
        if node.node_type in {NodeType.FEATURE, NodeType.CONSTANT}:
            return str(node.value)
        if node.node_type == NodeType.OPERATOR:
            operator = _GP_V2_BINARY_OPS.get(node.value)
            if operator is None or len(node.children) != 2:
                raise UnsupportedOperatorError(f"gp_v2 does not support {node.value}")
            return (
                f"({operator} {convert(node.children[0])} {convert(node.children[1])})"
            )
        if node.node_type == NodeType.FUNCTION:
            name = node.value
            if (
                name in _GP_V2_ROLLING_OPS
                and node.window is not None
                and len(node.children) == 1
            ):
                return f"({name}_{node.window} {convert(node.children[0])})"
            if (
                name in _GP_V2_UNARY_OPS
                and node.window is None
                and len(node.children) == 1
            ):
                return f"({_GP_V2_UNARY_OPS[name]} {convert(node.children[0])})"
            if (
                name in _GP_V2_CROSS_SECTION_OPS
                and node.window is None
                and len(node.children) == 1
            ):
                return f"({name} {convert(node.children[0])})"
            if name == "where" and node.window is None and len(node.children) == 3:
                args = " ".join(convert(child) for child in node.children)
                return f"(where {args})"
            raise UnsupportedOperatorError(
                f"gp_v2 does not implement canonical operator {name}",
            )
        raise UnsupportedOperatorError(f"gp_v2 does not support {node.node_type}")

    return convert(output)


def _parse_lisp(expression: str) -> Any:
    tokens = _LISP_TOKEN_RE.findall(expression)
    if not tokens:
        raise CanonicalizationError("empty gp_v2 expression")
    position = 0

    def parse_one() -> Any:
        nonlocal position
        if position >= len(tokens):
            raise CanonicalizationError("unbalanced gp_v2 expression")
        token = tokens[position]
        position += 1
        if token == "(":
            items = []
            while position < len(tokens) and tokens[position] != ")":
                items.append(parse_one())
            if position >= len(tokens):
                raise CanonicalizationError("unbalanced gp_v2 expression")
            position += 1
            if not items:
                raise CanonicalizationError("empty gp_v2 operator")
            return items
        if token == ")":
            raise CanonicalizationError("unexpected gp_v2 closing parenthesis")
        return token

    result = parse_one()
    if position != len(tokens):
        raise CanonicalizationError("trailing tokens in gp_v2 expression")
    return result


def _gp_v2_to_node(value: Any) -> ExprNode:
    if isinstance(value, str):
        try:
            number = float(value)
        except ValueError:
            return ExprNode(NodeType.FEATURE, value)
        if not math.isfinite(number):
            raise CanonicalizationError("gp_v2 constants must be finite")
        return _constant(number)
    if not isinstance(value, list) or not value or not isinstance(value[0], str):
        raise CanonicalizationError("invalid gp_v2 AST")

    name = value[0]
    args = value[1:]

    def require_arity(expected: int) -> None:
        if len(args) != expected:
            raise CanonicalizationError(
                f"gp_v2 operator {name} expects {expected} arguments, got {len(args)}",
            )

    if name in _GP_V2_BINARY_OPS.values():
        require_arity(2)
        operator = next(
            key for key, mapped in _GP_V2_BINARY_OPS.items() if mapped == name
        )
        return ExprNode(
            NodeType.OPERATOR,
            operator,
            (_gp_v2_to_node(args[0]), _gp_v2_to_node(args[1])),
        )
    if name == "neg":
        require_arity(1)
        return ExprNode(
            NodeType.OPERATOR,
            "-",
            (_constant(0), _gp_v2_to_node(args[0])),
        )
    reverse_unary = {mapped: key for key, mapped in _GP_V2_UNARY_OPS.items()}
    if name in reverse_unary:
        require_arity(1)
        return ExprNode(
            NodeType.FUNCTION,
            reverse_unary[name],
            (_gp_v2_to_node(args[0]),),
        )
    if name in _GP_V2_CROSS_SECTION_OPS:
        require_arity(1)
        return ExprNode(
            NodeType.FUNCTION,
            name,
            (_gp_v2_to_node(args[0]),),
        )
    if name in {"where", "if"}:
        require_arity(3)
        return ExprNode(
            NodeType.FUNCTION,
            "where",
            tuple(_gp_v2_to_node(arg) for arg in args),
        )
    rolling = _LISP_ROLLING_RE.fullmatch(name)
    if rolling is not None:
        require_arity(1)
        return ExprNode(
            NodeType.FUNCTION,
            rolling.group(1),
            (_gp_v2_to_node(args[0]),),
            int(rolling.group(2)),
        )
    if name in _GP_V2_ROLLING_OPS:
        # ExpressionTree._rolling_op uses window 10 when no suffix is present.
        require_arity(1)
        return ExprNode(
            NodeType.FUNCTION,
            name,
            (_gp_v2_to_node(args[0]),),
            10,
        )
    rolling_base = re.sub(r"_\d+$", "", name)
    if rolling_base in _GP_V2_ROLLING_OPS:
        raise CanonicalizationError(f"invalid gp_v2 rolling window: {name}")
    if name in _GP_V2_LEGACY_ONLY_OPS or rolling_base in _GP_V2_LEGACY_ONLY_ROLLING:
        raise UnsupportedOperatorError(
            f"gp_v2 legacy operator has no shared-AST equivalent: {name}",
        )
    raise CanonicalizationError(f"unknown or unsupported gp_v2 operator: {name}")


def canonicalize_gp_v2_lisp(expression: str) -> str:
    """Parse gp_v2 Lisp strictly and return its shared rich-AST identity."""
    return normalize_expression(_gp_v2_to_node(_parse_lisp(expression))).canonical


__all__ = [
    "CandidateQueue",
    "CanonicalConfig",
    "CanonicalExpression",
    "CanonicalizationError",
    "ExpressionComplexity",
    "FactorCandidate",
    "UnsupportedOperatorError",
    "build_candidate",
    "canonicalize_gp_v2_lisp",
    "canonicalize_expression",
    "normalize_expression",
    "to_gp_v2_lisp",
]
