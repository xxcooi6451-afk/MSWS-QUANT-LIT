# Advanced Factor Mining 2.0: Expression Tree GP
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, cast

import numpy as np


class NodeType(Enum):
    OPERATOR = "operator"
    FUNCTION = "function"
    FEATURE = "feature"
    CONSTANT = "constant"
    WINDOW = "window"


@dataclass(frozen=True)
class ExprNode:
    node_type: NodeType
    value: str
    children: tuple[ExprNode, ...] = ()
    window: int | None = None

    def __str__(self) -> str:
        if self.node_type == NodeType.FEATURE:
            return self.value
        if self.node_type == NodeType.CONSTANT:
            return str(self.value)
        if self.node_type == NodeType.FUNCTION:
            if self.children:
                args = ", ".join(str(c) for c in self.children)
                if self.window is not None:
                    return f"{self.value}({args}, n={self.window})"
                return f"{self.value}({args})"
            return self.value
        if self.node_type == NodeType.OPERATOR:
            if len(self.children) == 2:
                return f"({self.children[0]} {self.value} {self.children[1]})"
            if len(self.children) == 1:
                return f"{self.value}{self.children[0]}"
            return self.value
        return self.value

    def to_latex(self) -> str:
        if self.node_type == NodeType.FEATURE:
            mapping = {"close": "C", "volume": "V", "open": "O", "high": "H", "low": "L"}
            return mapping.get(self.value, self.value)
        if self.node_type == NodeType.CONSTANT:
            return str(self.value)
        if self.node_type == NodeType.FUNCTION:
            if self.children:
                args = ", ".join(c.to_latex() for c in self.children)
                if self.window is not None:
                    return f"\text{{{self.value}}}({args}, n={self.window})"
                return f"\text{{{self.value}}}({args})"
            return self.value
        if self.node_type == NodeType.OPERATOR:
            if len(self.children) == 2:
                op_map = {"+": "+", "-": "-", "*": r"\times", "/": r"\div"}
                op = op_map.get(self.value, self.value)
                return f"({self.children[0].to_latex()} {op} {self.children[1].to_latex()})"
            if len(self.children) == 1:
                return f"{self.value}{self.children[0].to_latex()}"
        return self.value

    def depth(self) -> int:
        if not self.children:
            return 1
        return 1 + max(c.depth() for c in self.children)

    def node_count(self) -> int:
        return 1 + sum(c.node_count() for c in self.children)

GRAMMAR: dict[str, Any] = {
    "features": [
        "close", "volume", "open", "high", "low", "amount", "vwap", "turnover",
    ],
    "unary_functions": [
        ("ts_rank", True), ("ts_mean", True), ("ts_std", True),
        ("ts_min", True), ("ts_max", True), ("ts_prod", True),
        ("ts_argmax", True), ("ts_argmin", True),
        ("ts_zscore", True), ("ts_delta", True), ("ts_returns", True), ("ts_sum", True),
        ("ts_delay", True),
    ],
    "binary_functions": [
        ("ts_corr", True), ("ts_cov", True),
    ],
    "unary_no_window": [
        ("ts_log", False), ("ts_sqrt", False), ("ts_abs", False), ("ts_sign", False),
    ],
    "cross_section_functions": [("cs_rank", False), ("cs_zscore", False)],
    "conditional_functions": [("where", False)],
    "operators": ["+", "-", "*", "/"],
    "constants": [-1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0],
    "windows": [5, 10, 20, 30, 60, 120],
}

class ExpressionGenerator:
    def __init__(self, max_depth: int = 4, max_nodes: int = 15, seed: int | None = None, features: list[str] | None = None):
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.features = tuple(features or GRAMMAR["features"])
        if not self.features:
            raise ValueError("ExpressionGenerator requires at least one feature")
        # seed=None keeps the legacy entropy-based behaviour; passing an int
        # makes a GP search reproducible.
        self.rng: np.random.Generator = np.random.default_rng(seed)

    def generate(self, depth: int = 0) -> ExprNode:
        # Stop at max_depth - 1 to ensure resulting tree depth <= max_depth
        if depth >= self.max_depth - 1 or self.rng.random() < 0.1:
            if self.rng.random() < 0.7:
                return ExprNode(NodeType.FEATURE, str(self.rng.choice(self.features)))
            const_val = float(self.rng.choice(GRAMMAR["constants"]))
            return ExprNode(NodeType.CONSTANT, str(const_val))

        choice = self.rng.random()
        if choice < 0.25:
            op = self.rng.choice(GRAMMAR["operators"])
            left = self.generate(depth + 1)
            right = self.generate(depth + 1)
            return ExprNode(NodeType.OPERATOR, op, (left, right))
        if choice < 0.6:
            func_name, needs_window = self.rng.choice(GRAMMAR["unary_functions"])
            child = self.generate(depth + 1)
            window: int | None = self.rng.choice(GRAMMAR["windows"]) if needs_window else None
            return ExprNode(NodeType.FUNCTION, func_name, (child,), window=window)
        if choice < 0.8:
            func_name, needs_window = self.rng.choice(GRAMMAR["unary_no_window"])
            child = self.generate(depth + 1)
            return ExprNode(NodeType.FUNCTION, func_name, (child,), window=None)
        func_name, needs_window = self.rng.choice(GRAMMAR["binary_functions"])
        left = self.generate(depth + 1)
        right = self.generate(depth + 1)
        window = self.rng.choice(GRAMMAR["windows"]) if needs_window else None
        return ExprNode(NodeType.FUNCTION, func_name, (left, right), window=window)

    def mutate(self, node: ExprNode, mutation_rate: float = 0.3) -> ExprNode:
        if self.rng.random() < mutation_rate:
            return self.generate()
        if node.node_type in (NodeType.FEATURE, NodeType.CONSTANT) or not node.children:
            return node
        new_children = tuple(self.mutate(c, mutation_rate) for c in node.children)
        new_window = node.window
        if node.window is not None and self.rng.random() < 0.1:
            new_window = self.rng.choice(GRAMMAR["windows"])
        return ExprNode(node.node_type, node.value, new_children, window=new_window)

    def crossover(self, parent1: ExprNode, parent2: ExprNode) -> ExprNode:
        nodes1 = self._collect_nodes(parent1)
        nodes2 = self._collect_nodes(parent2)
        if not nodes1 or not nodes2:
            return parent1
        node1 = cast("ExprNode", self.rng.choice(nodes1))
        node2 = cast("ExprNode", self.rng.choice(nodes2))
        return self._replace_subtree(parent1, node1, node2)

    def _collect_nodes(self, node: ExprNode) -> list[ExprNode]:
        nodes: list[ExprNode] = [node]
        for child in node.children:
            nodes.extend(self._collect_nodes(child))
        return nodes

    def _replace_subtree(self, root: ExprNode, target: ExprNode, replacement: ExprNode) -> ExprNode:
        if root is target:
            return replacement
        if not root.children:
            return root
        new_children = tuple(self._replace_subtree(child, target, replacement) for child in root.children)
        return ExprNode(root.node_type, root.value, new_children, window=root.window)


# ============================================================================
# EXPRESSION PARSER
# ============================================================================

class TokenType(Enum):
    EOF = "eof"
    NUMBER = "number"
    IDENTIFIER = "identifier"
    LPAREN = "lparen"
    RPAREN = "rparen"
    COMMA = "comma"
    PLUS = "plus"
    MINUS = "minus"
    MUL = "mul"
    DIV = "div"
    WINDOW_KW = "window_kw"


@dataclass(frozen=True)
class Token:
    type: TokenType
    value: str
    position: int


class Lexer:
    KEYWORDS = {"n": TokenType.WINDOW_KW}
    FEATURES: set[str] = set(GRAMMAR["features"])
    UNARY_FUNCTIONS: set[str] = {"ts_rank", "ts_mean", "ts_std", "ts_min", "ts_max", "ts_prod", "ts_argmax", "ts_argmin", "ts_zscore", "ts_delta", "ts_returns", "ts_sum", "ts_delay"}
    UNARY_NO_WINDOW: set[str] = {"ts_log", "ts_sqrt", "ts_abs", "ts_sign"}
    CROSS_SECTION_FUNCTIONS: set[str] = {"cs_rank", "cs_zscore"}
    TERNARY_FUNCTIONS: set[str] = {"where"}
    BINARY_FUNCTIONS: set[str] = {"ts_corr", "ts_cov"}
    ALL_FUNCTIONS: set[str] = (
        UNARY_FUNCTIONS | UNARY_NO_WINDOW | BINARY_FUNCTIONS
        | CROSS_SECTION_FUNCTIONS | TERNARY_FUNCTIONS
    )
    OPERATORS: set[str] = {"+", "-", "*", "/"}

    def __init__(self, text: str):
        self.text = text
        self.pos = 0
        self.current_char = text[0] if text else None

    def advance(self) -> None:
        self.pos += 1
        if self.pos < len(self.text):
            self.current_char = self.text[self.pos]
        else:
            self.current_char = None

    def skip_whitespace(self) -> None:
        while self.current_char is not None and self.current_char.isspace():
            self.advance()

    def number(self) -> Token:
        start = self.pos
        while self.current_char is not None and (self.current_char.isdigit() or self.current_char == "."):
            self.advance()
        value = self.text[start:self.pos]
        return Token(TokenType.NUMBER, value, start)

    def identifier(self) -> Token:
        start = self.pos
        while self.current_char is not None and (self.current_char.isalnum() or self.current_char == "_"):
            self.advance()
        value = self.text[start:self.pos]
        if value in self.KEYWORDS:
            return Token(self.KEYWORDS[value], value, start)
        if value in self.FEATURES:
            return Token(TokenType.IDENTIFIER, value, start)
        if value in self.ALL_FUNCTIONS:
            return Token(TokenType.IDENTIFIER, value, start)
        return Token(TokenType.IDENTIFIER, value, start)

    def get_next_token(self) -> Token:
        while self.current_char is not None:
            if self.current_char.isspace():
                self.skip_whitespace()
                continue
            if self.current_char.isdigit():
                return self.number()
            # Check for n= keyword BEFORE identifier check
            if (self.current_char == "n" and
                self.pos + 1 < len(self.text) and
                self.text[self.pos + 1] == "="):
                start = self.pos
                self.advance()
                self.advance()
                return Token(TokenType.WINDOW_KW, "n=", start)
            if self.current_char.isalpha() or self.current_char == "_":
                return self.identifier()
            if self.current_char == "(":
                self.advance()
                return Token(TokenType.LPAREN, "(", self.pos - 1)
            if self.current_char == ")":
                self.advance()
                return Token(TokenType.RPAREN, ")", self.pos - 1)
            if self.current_char == ",":
                self.advance()
                return Token(TokenType.COMMA, ",", self.pos - 1)
            if self.current_char == "+":
                self.advance()
                return Token(TokenType.PLUS, "+", self.pos - 1)
            if self.current_char == "-":
                self.advance()
                return Token(TokenType.MINUS, "-", self.pos - 1)
            if self.current_char == "*":
                self.advance()
                return Token(TokenType.MUL, "*", self.pos - 1)
            if self.current_char == "/":
                self.advance()
                return Token(TokenType.DIV, "/", self.pos - 1)
            raise ValueError(f"Unexpected character: {self.current_char} at position {self.pos}")
        return Token(TokenType.EOF, "", self.pos)


class Parser:
    def __init__(self, lexer: Lexer):
        self.lexer = lexer
        self.current_token = lexer.get_next_token()

    def eat(self, token_type: TokenType) -> Token:
        if self.current_token.type == token_type:
            token = self.current_token
            self.current_token = self.lexer.get_next_token()
            return token
        raise ValueError(f"Expected {token_type}, got {self.current_token.type} at position {self.current_token.position}")

    def parse(self) -> ExprNode:
        node = self.expr()
        if self.current_token.type != TokenType.EOF:
            raise ValueError(f"Unexpected token after expression: {self.current_token}")
        return node

    def expr(self) -> ExprNode:
        node = self.term()
        while self.current_token.type in (TokenType.PLUS, TokenType.MINUS):
            token = self.current_token
            if token.type == TokenType.PLUS:
                self.eat(TokenType.PLUS)
            else:
                self.eat(TokenType.MINUS)
            right = self.term()
            node = ExprNode(NodeType.OPERATOR, token.value, (node, right))
        return node

    def term(self) -> ExprNode:
        node = self.factor()
        while self.current_token.type in (TokenType.MUL, TokenType.DIV):
            token = self.current_token
            if token.type == TokenType.MUL:
                self.eat(TokenType.MUL)
            else:
                self.eat(TokenType.DIV)
            right = self.factor()
            node = ExprNode(NodeType.OPERATOR, token.value, (node, right))
        return node

    def factor(self) -> ExprNode:
        if self.current_token.type in (TokenType.PLUS, TokenType.MINUS):
            token = self.current_token
            if token.type == TokenType.PLUS:
                self.eat(TokenType.PLUS)
                return self.factor()
            self.eat(TokenType.MINUS)
            zero = ExprNode(NodeType.CONSTANT, "0")
            operand = self.factor()
            return ExprNode(NodeType.OPERATOR, "-", (zero, operand))
        return self.primary()

    def primary(self) -> ExprNode:
        token = self.current_token
        if token.type == TokenType.NUMBER:
            self.eat(TokenType.NUMBER)
            return ExprNode(NodeType.CONSTANT, token.value)
        if token.type == TokenType.IDENTIFIER:
            name = token.value
            self.eat(TokenType.IDENTIFIER)
            if self.current_token.type == TokenType.LPAREN:
                self.eat(TokenType.LPAREN)
                args = self.parse_args()
                self.eat(TokenType.RPAREN)
                if name in Lexer.UNARY_FUNCTIONS:
                    window = None
                    if len(args) == 2 and isinstance(args[1], ExprNode) and args[1].node_type == NodeType.CONSTANT:
                        window = int(args[1].value)
                        children: tuple[ExprNode, ...] = (args[0],)
                    else:
                        children = tuple(args)
                    return ExprNode(NodeType.FUNCTION, name, children, window=window)
                if name in Lexer.UNARY_NO_WINDOW or name in Lexer.CROSS_SECTION_FUNCTIONS:
                    if len(args) != 1:
                        raise ValueError(f"Function {name} expects 1 argument, got {len(args)}")
                    return ExprNode(NodeType.FUNCTION, name, args, window=None)
                if name in Lexer.TERNARY_FUNCTIONS:
                    if len(args) != 3:
                        raise ValueError(f"Function {name} expects 3 arguments, got {len(args)}")
                    return ExprNode(NodeType.FUNCTION, name, args, window=None)
                if name in Lexer.BINARY_FUNCTIONS:
                    window = None
                    if len(args) == 3 and isinstance(args[2], ExprNode) and args[2].node_type == NodeType.CONSTANT:
                        window = int(args[2].value)
                        children = (args[0], args[1])
                    else:
                        children = tuple(args)
                    return ExprNode(NodeType.FUNCTION, name, children, window=window)
                # Unknown function: keep the node so the evaluator can raise
                # a descriptive error (parse-time syntax only).
                return ExprNode(NodeType.FUNCTION, name, args, window=None)
            # Accept any identifier as a feature; evaluator will validate
            return ExprNode(NodeType.FEATURE, name)
        if token.type == TokenType.LPAREN:
            self.eat(TokenType.LPAREN)
            node = self.expr()
            self.eat(TokenType.RPAREN)
            return node
        raise ValueError(f"Unexpected token: {token}")

    def parse_args(self) -> tuple[ExprNode, ...]:
        args: list[ExprNode] = []
        if self.current_token.type == TokenType.RPAREN:
            return tuple(args)
        while True:
            if self.current_token.type == TokenType.WINDOW_KW:
                self.eat(TokenType.WINDOW_KW)
                # After eating WINDOW_KW, the next token could be NUMBER
                # MyPy might think it's still WINDOW_KW, so use type: ignore
                if self.current_token.type == TokenType.NUMBER:  # type: ignore[comparison-overlap]
                    value = self.current_token.value
                    self.eat(TokenType.NUMBER)
                    args.append(ExprNode(NodeType.CONSTANT, value))
                else:
                    raise ValueError("Expected number after n=")
            else:
                args.append(self.expr())
            if self.current_token.type == TokenType.COMMA:
                self.eat(TokenType.COMMA)
                continue
            break
        return tuple(args)


def parse_expression(expression: str) -> ExprNode:
    lexer = Lexer(expression)
    parser = Parser(lexer)
    return parser.parse()


# ============================================================================
# TYPE CHECKING & LOOK-AHEAD DETECTION
# ============================================================================

class ExpressionValidationError(ValueError):
    """Raised when an expression tree fails structural/type validation."""


# Identifier patterns that typically leak future information into a factor.
LOOKAHEAD_NAME_PATTERNS = ("future", "fwd", "forward", "lead_", "next_")


def infer_type(node: ExprNode) -> str:
    """Infer the value kind of a node: ``"series"`` or ``"scalar"``."""
    if node.node_type == NodeType.CONSTANT:
        return "scalar"
    return "series"


def validate_expression(node: ExprNode) -> None:
    """Validate node types, arities and window values of an expression tree.

    Raises:
        ExpressionValidationError: on the first invalid construct.
    """
    if node.node_type == NodeType.FEATURE:
        if not node.value:
            raise ExpressionValidationError("Empty feature name")
        return

    if node.node_type == NodeType.CONSTANT:
        try:
            float(node.value)
        except (TypeError, ValueError) as e:
            raise ExpressionValidationError(
                f"Constant {node.value!r} is not numeric"
            ) from e
        return

    if node.node_type == NodeType.OPERATOR:
        if node.value not in Lexer.OPERATORS:
            raise ExpressionValidationError(f"Unknown operator: {node.value!r}")
        if len(node.children) != 2:
            raise ExpressionValidationError(
                f"Operator {node.value!r} expects 2 operands, got {len(node.children)}"
            )
        for child in node.children:
            validate_expression(child)
        return

    if node.node_type == NodeType.FUNCTION:
        name = node.value
        if name in Lexer.UNARY_FUNCTIONS:
            _require_window(name, node, expected_children=1)
        elif name in Lexer.UNARY_NO_WINDOW or name in Lexer.CROSS_SECTION_FUNCTIONS:
            _require_arity(name, node, expected_children=1)
            _require_no_window(name, node)
        elif name in Lexer.TERNARY_FUNCTIONS:
            _require_arity(name, node, expected_children=3)
            _require_no_window(name, node)
        elif name in Lexer.BINARY_FUNCTIONS:
            _require_window(name, node, expected_children=2)
        else:
            raise ExpressionValidationError(f"Unknown function: {name!r}")
        for child in node.children:
            validate_expression(child)
        return

    raise ExpressionValidationError(f"Unknown node type: {node.node_type!r}")


def _require_arity(name: str, node: ExprNode, expected_children: int) -> None:
    if len(node.children) != expected_children:
        raise ExpressionValidationError(
            f"Function {name!r} expects {expected_children} argument(s), got {len(node.children)}"
        )


def _require_no_window(name: str, node: ExprNode) -> None:
    if node.window is not None:
        raise ExpressionValidationError(
            f"Function {name!r} does not accept a window"
        )


def _require_window(name: str, node: ExprNode, expected_children: int) -> None:
    _require_arity(name, node, expected_children)
    if node.window is None:
        raise ExpressionValidationError(
            f"Function {name!r} requires a positive integer window"
        )
    if isinstance(node.window, bool) or not isinstance(node.window, int):
        raise ExpressionValidationError(
            f"Function {name!r} window must be an integer, got {node.window!r}"
        )
    if node.window <= 0:
        raise ExpressionValidationError(
            f"Function {name!r} window must be positive, got {node.window}"
        )


def detect_lookahead(node: ExprNode) -> list[str]:
    """Return a list of look-ahead issues found in the expression tree.

    An empty list means no future-data usage was detected.
    """
    issues: list[str] = []

    if node.node_type == NodeType.FEATURE:
        lowered = node.value.lower()
        if any(pattern in lowered for pattern in LOOKAHEAD_NAME_PATTERNS):
            issues.append(f"Feature {node.value!r} looks like future data")
        return issues

    if node.node_type == NodeType.FUNCTION:
        if node.window is not None and node.window <= 0:
            issues.append(
                f"Function {node.value!r} uses non-positive window {node.window}"
            )
        for child in node.children:
            issues.extend(detect_lookahead(child))

    if node.node_type == NodeType.OPERATOR:
        for child in node.children:
            issues.extend(detect_lookahead(child))

    return issues


def validate_and_detect(expression: str) -> tuple[ExprNode, list[str]]:
    """Parse an expression, validate its structure and report look-ahead issues."""
    node = parse_expression(expression)
    validate_expression(node)
    return node, detect_lookahead(node)


__all__ = [
    "NodeType", "ExprNode", "GRAMMAR", "ExpressionGenerator",
    "TokenType", "Token", "Lexer", "Parser", "parse_expression",
    "ExpressionValidationError", "infer_type", "validate_expression",
    "detect_lookahead", "validate_and_detect",
]
