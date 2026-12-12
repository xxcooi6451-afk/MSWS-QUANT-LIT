"""
Factor Expression DSL Parser

A domain-specific language for quantitative factor expressions.
Supports time-series operations, cross-sectional operations, and conditional logic.

Grammar (precedence from lowest to highest):
    program        -> statement* EOF
    statement      -> expr | assignment
    assignment     -> IDENTIFIER "=" expr
    expr           -> logical_or
    logical_or     -> logical_and ("or" logical_and)*
    logical_and    -> comparison ("and" comparison)*
    comparison     -> additive (("==" | "!=" | "<" | ">" | "<=" | ">=") additive)*
    additive       -> multiplicative (("+" | "-") multiplicative)*
    multiplicative -> power (("*" | "/" | "%") power)*
    power          -> unary ("**" unary)?
    unary          -> ("-" | "not") unary | primary
    primary        -> NUMBER | STRING | IDENTIFIER | function_call | "(" expr ")"
    function_call  -> IDENTIFIER "(" (expr ("," expr)*)? ")"

Features:
- Time-series functions: ts_rank, ts_zscore, ts_delta, ts_returns, ts_log, ts_sqrt, ts_abs, ts_sign, ts_reverse, ts_decay
- Cross-sectional functions: cs_rank, cs_zscore, cs_mean, cs_std, cs_sum, cs_prod
- Binary time-series: ts_corr, ts_cov, ts_sum, ts_prod, ts_beta, ts_regression
- Conditional: if(condition, true_val, false_val) / where(condition, true_val, false_val)
- Custom: zscore, rank
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any

import numpy as np
import pandas as pd

# =============================================================================
# Token Types
# =============================================================================

class TokenType(Enum):
    # Literals
    NUMBER = auto()
    STRING = auto()
    IDENTIFIER = auto()

    # Operators - Arithmetic
    PLUS = auto()
    MINUS = auto()
    MULTIPLY = auto()
    DIVIDE = auto()
    MODULO = auto()
    POWER = auto()

    # Operators - Comparison
    EQ = auto()
    NE = auto()
    LT = auto()
    GT = auto()
    LE = auto()
    GE = auto()

    # Operators - Logical
    AND = auto()
    OR = auto()
    NOT = auto()

    # Punctuation
    LPAREN = auto()
    RPAREN = auto()
    COMMA = auto()
    ASSIGN = auto()

    # Keywords
    IF = auto()
    WHERE = auto()
    TRUE = auto()
    FALSE = auto()
    NONE = auto()

    # Special
    EOF = auto()
    NEWLINE = auto()


# Token type mapping for keywords
KEYWORDS = {
    "and": TokenType.AND,
    "or": TokenType.OR,
    "not": TokenType.NOT,
    "if": TokenType.IF,
    "where": TokenType.WHERE,
    "true": TokenType.TRUE,
    "false": TokenType.FALSE,
    "none": TokenType.NONE,
    "null": TokenType.NONE,
}


@dataclass(frozen=True)
class Token:
    type: TokenType
    value: Any = None
    line: int = 1
    column: int = 1

    def __repr__(self) -> str:
        if self.value is not None:
            return f"Token({self.type.name}, {self.value!r}, line={self.line}, col={self.column})"
        return f"Token({self.type.name}, line={self.line}, col={self.column})"


# =============================================================================
# Lexer
# =============================================================================

class Lexer:
    """Tokenizes DSL source code into a stream of tokens."""

    def __init__(self, source: str):
        self.source = source
        self.pos = 0
        self.line = 1
        self.column = 1
        self.tokens: list[Token] = []

    def tokenize(self) -> list[Token]:
        while self.pos < len(self.source):
            self._scan_token()
        self.tokens.append(Token(TokenType.EOF, line=self.line, column=self.column))
        return self.tokens

    def _scan_token(self) -> None:
        ch = self._peek()

        # Skip whitespace
        if ch in " \t\r":
            self._advance()
            return

        # Newline
        if ch == "\n":
            self._advance()
            self.tokens.append(Token(TokenType.NEWLINE, line=self.line, column=self.column))
            return

        # Comments
        if ch == "#":
            self._skip_comment()
            return

        # String literals
        if ch in "\"'":
            self._scan_string(ch)
            return

        # Numbers
        if ch.isdigit() or (ch == "." and self._peek_next().isdigit()):
            self._scan_number()
            return

        # Identifiers and keywords
        if ch.isalpha() or ch == "_":
            self._scan_identifier()
            return

        # Operators and punctuation
        self._scan_operator()

    def _scan_string(self, quote: str) -> None:
        start_line, start_col = self.line, self.column
        self._advance()  # Skip opening quote
        value = ""
        while self.pos < len(self.source):
            ch = self._peek()
            if ch == quote:
                self._advance()
                break
            if ch == "\\":
                self._advance()
                esc = self._peek()
                escapes = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", quote: quote}
                value += escapes.get(esc, esc)
                self._advance()
            else:
                value += ch
                self._advance()
        self.tokens.append(Token(TokenType.STRING, value, line=start_line, column=start_col))

    def _scan_number(self) -> None:
        start_line, start_col = self.line, self.column
        value = ""
        has_dot = False
        has_exp = False

        while self.pos < len(self.source):
            ch = self._peek()
            if ch.isdigit():
                value += ch
                self._advance()
            elif ch == "." and not has_dot and not has_exp:
                has_dot = True
                value += ch
                self._advance()
            elif ch in "eE" and not has_exp:
                has_exp = True
                value += ch
                self._advance()
                if self._peek() in "+-":
                    value += self._peek()
                    self._advance()
            else:
                break

        # Convert to int or float
        num_value = float(value) if has_dot or has_exp else int(value)

        self.tokens.append(Token(TokenType.NUMBER, num_value, line=start_line, column=start_col))

    def _scan_identifier(self) -> None:
        start_line, start_col = self.line, self.column
        value = ""

        while self.pos < len(self.source):
            ch = self._peek()
            if ch.isalnum() or ch == "_":
                value += ch
                self._advance()
            else:
                break

        token_type = KEYWORDS.get(value.lower(), TokenType.IDENTIFIER)
        self.tokens.append(Token(token_type, value if token_type == TokenType.IDENTIFIER else None,
                                line=start_line, column=start_col))

    def _scan_operator(self) -> None:
        start_line, start_col = self.line, self.column
        ch = self._peek()

        # Two-character operators
        two_char = ch + self._peek_next()
        two_char_ops = {
            "**": TokenType.POWER,
            "==": TokenType.EQ,
            "!=": TokenType.NE,
            "<=": TokenType.LE,
            ">=": TokenType.GE,
        }

        if two_char in two_char_ops:
            self._advance()
            self._advance()
            self.tokens.append(Token(two_char_ops[two_char], line=start_line, column=start_col))
            return

        # Single-character operators
        single_char_ops = {
            "+": TokenType.PLUS,
            "-": TokenType.MINUS,
            "*": TokenType.MULTIPLY,
            "/": TokenType.DIVIDE,
            "%": TokenType.MODULO,
            "<": TokenType.LT,
            ">": TokenType.GT,
            "(": TokenType.LPAREN,
            ")": TokenType.RPAREN,
            ",": TokenType.COMMA,
            "=": TokenType.ASSIGN,
        }

        if ch in single_char_ops:
            self._advance()
            self.tokens.append(Token(single_char_ops[ch], line=start_line, column=start_col))
            return

        raise SyntaxError(f"Unexpected character: {ch!r} at line {self.line}, column {self.column}")

    def _skip_comment(self) -> None:
        while self.pos < len(self.source) and self._peek() != "\n":
            self._advance()

    def _peek(self) -> str:
        if self.pos < len(self.source):
            return self.source[self.pos]
        return "\0"

    def _peek_next(self) -> str:
        if self.pos + 1 < len(self.source):
            return self.source[self.pos + 1]
        return "\0"

    def _advance(self) -> str:
        ch = self._peek()
        self.pos += 1
        if ch == "\n":
            self.line += 1
            self.column = 1
        else:
            self.column += 1
        return ch


# =============================================================================
# AST Nodes
# =============================================================================

@dataclass(frozen=True)
class ASTNode:
    """Base class for all AST nodes."""


@dataclass(frozen=True)
class Number(ASTNode):
    value: int | float
    line: int = 1
    column: int = 1


@dataclass(frozen=True)
class String(ASTNode):
    value: str
    line: int = 1
    column: int = 1


@dataclass(frozen=True)
class Identifier(ASTNode):
    name: str
    line: int = 1
    column: int = 1


@dataclass(frozen=True)
class BinaryOp(ASTNode):
    left: ASTNode
    op: TokenType
    right: ASTNode
    line: int = 1
    column: int = 1


@dataclass(frozen=True)
class UnaryOp(ASTNode):
    op: TokenType
    operand: ASTNode
    line: int = 1
    column: int = 1


@dataclass(frozen=True)
class FunctionCall(ASTNode):
    name: str
    args: list[ASTNode]
    line: int = 1
    column: int = 1


@dataclass(frozen=True)
class IfExpr(ASTNode):
    condition: ASTNode
    true_branch: ASTNode
    false_branch: ASTNode
    line: int = 1
    column: int = 1


@dataclass(frozen=True)
class Assignment(ASTNode):
    name: str
    value: ASTNode
    line: int = 1
    column: int = 1


@dataclass(frozen=True)
class Program(ASTNode):
    statements: list[ASTNode]
    line: int = 1
    column: int = 1


# =============================================================================
# Parser
# =============================================================================

class Parser:
    """Parses tokens into an Abstract Syntax Tree using precedence climbing."""

    def __init__(self, tokens: list[Token]):
        self.tokens = tokens
        self.pos = 0
        self.current = tokens[0] if tokens else Token(TokenType.EOF)

    def parse(self) -> Program:
        statements = []
        while self.current.type != TokenType.EOF:
            if self.current.type == TokenType.NEWLINE:
                self._advance()
                continue
            statements.append(self._parse_statement())
        return Program(statements)

    def _parse_statement(self) -> ASTNode:
        # Check for assignment: identifier = expr
        if (self.current.type == TokenType.IDENTIFIER and
            self.pos + 1 < len(self.tokens) and
            self.tokens[self.pos + 1].type == TokenType.ASSIGN):
            return self._parse_assignment()
        return self._parse_expression()

    def _parse_assignment(self) -> Assignment:
        name = self.current.value
        line, col = self.current.line, self.current.column
        self._advance()  # consume identifier
        self._advance()  # consume '='
        value = self._parse_expression()
        return Assignment(name, value, line=line, column=col)

    def _parse_expression(self) -> ASTNode:
        return self._parse_logical_or()

    # Precedence climbing methods (lowest to highest precedence)

    def _parse_logical_or(self) -> ASTNode:
        left = self._parse_logical_and()
        while self.current.type == TokenType.OR:
            op = self.current
            self._advance()
            right = self._parse_logical_and()
            left = BinaryOp(left, op.type, right, line=op.line, column=op.column)
        return left

    def _parse_logical_and(self) -> ASTNode:
        left = self._parse_comparison()
        while self.current.type == TokenType.AND:
            op = self.current
            self._advance()
            right = self._parse_comparison()
            left = BinaryOp(left, op.type, right, line=op.line, column=op.column)
        return left

    def _parse_comparison(self) -> ASTNode:
        left = self._parse_additive()
        while self.current.type in (TokenType.EQ, TokenType.NE, TokenType.LT,
                                     TokenType.GT, TokenType.LE, TokenType.GE):
            op = self.current
            self._advance()
            right = self._parse_additive()
            left = BinaryOp(left, op.type, right, line=op.line, column=op.column)
        return left

    def _parse_additive(self) -> ASTNode:
        left = self._parse_multiplicative()
        while self.current.type in (TokenType.PLUS, TokenType.MINUS):
            op = self.current
            self._advance()
            right = self._parse_multiplicative()
            left = BinaryOp(left, op.type, right, line=op.line, column=op.column)
        return left

    def _parse_multiplicative(self) -> ASTNode:
        left = self._parse_power()
        while self.current.type in (TokenType.MULTIPLY, TokenType.DIVIDE, TokenType.MODULO):
            op = self.current
            self._advance()
            right = self._parse_power()
            left = BinaryOp(left, op.type, right, line=op.line, column=op.column)
        return left

    def _parse_power(self) -> ASTNode:
        left = self._parse_unary()
        if self.current.type == TokenType.POWER:
            op = self.current
            self._advance()
            right = self._parse_unary()
            left = BinaryOp(left, op.type, right, line=op.line, column=op.column)
        return left

    def _parse_unary(self) -> ASTNode:
        if self.current.type in (TokenType.MINUS, TokenType.NOT):
            op = self.current
            self._advance()
            operand = self._parse_unary()
            return UnaryOp(op.type, operand, line=op.line, column=op.column)
        return self._parse_primary()

    def _parse_primary(self) -> ASTNode:
        token = self.current

        if token.type == TokenType.NUMBER:
            self._advance()
            return Number(token.value, line=token.line, column=token.column)

        if token.type == TokenType.STRING:
            self._advance()
            return String(token.value, line=token.line, column=token.column)

        if token.type in (TokenType.IDENTIFIER, TokenType.IF, TokenType.WHERE):
            name = token.value if token.type == TokenType.IDENTIFIER else token.type.name.lower()
            line, col = token.line, token.column
            self._advance()

            # Function call
            if self.current.type == TokenType.LPAREN:
                return self._parse_function_call(name, line, col)

            return Identifier(name, line=line, column=col)

        if token.type in (TokenType.TRUE, TokenType.FALSE):
            self._advance()
            return Number(1 if token.type == TokenType.TRUE else 0,
                         line=token.line, column=token.column)

        if token.type == TokenType.NONE:
            self._advance()
            return Number(float("nan"), line=token.line, column=token.column)

        if token.type == TokenType.LPAREN:
            self._advance()
            expr = self._parse_expression()
            if self.current.type != TokenType.RPAREN:
                raise SyntaxError(f"Expected ')' at line {self.current.line}, column {self.current.column}")
            self._advance()
            return expr

        raise SyntaxError(f"Unexpected token: {token} at line {token.line}, column {token.column}")

    def _parse_function_call(self, name: str, line: int, column: int) -> FunctionCall:
        self._advance()  # consume '('
        args = []

        if self.current.type != TokenType.RPAREN:
            args.append(self._parse_expression())
            while self.current.type == TokenType.COMMA:
                self._advance()
                args.append(self._parse_expression())

        if self.current.type != TokenType.RPAREN:
            raise SyntaxError(f"Expected ')' at line {self.current.line}, column {self.current.column}")
        self._advance()  # consume ')'

        return FunctionCall(name, args, line=line, column=column)

    def _advance(self) -> None:
        self.pos += 1
        if self.pos < len(self.tokens):
            self.current = self.tokens[self.pos]


# =============================================================================
# DSLEvaluator
# =============================================================================

class DSLEvaluator:
    """Evaluates DSL expressions on panel data (multi-factor DataFrames)."""

    def __init__(self, data: dict[str, pd.DataFrame],
                 feature_columns: list[str] | None = None):
        """
        Args:
            data: Dict mapping feature names to DataFrames (dates x assets)
            feature_columns: Optional list of feature columns to use
        """
        self.data = data
        self.feature_columns = feature_columns or list(data.keys())
        self.variables: dict[str, Any] = {}
        self._register_builtins()

    def _register_builtins(self) -> None:
        # Unary time-series functions
        self.unary_funcs = {
            "ts_rank": self._ts_rank,
            "ts_zscore": self._ts_zscore,
            "ts_mean": self._ts_mean,
            "ts_std": self._ts_std,
            "ts_min": self._ts_min,
            "ts_max": self._ts_max,
            "ts_median": self._ts_median,
            "ts_delta": self._ts_delta,
            "ts_returns": self._ts_returns,
            "ts_log": self._ts_log,
            "ts_sqrt": self._ts_sqrt,
            "ts_abs": self._ts_abs,
            "ts_sign": self._ts_sign,
            "ts_reverse": self._ts_reverse,
            "ts_decay": self._ts_decay,
        }

        # Binary time-series functions (require two series)
        self.binary_ts_funcs = {
            "ts_corr": self._ts_corr,
            "ts_cov": self._ts_cov,
            "ts_sum": self._ts_sum,
            "ts_prod": self._ts_prod,
            "ts_beta": self._ts_beta,
            "ts_regression": self._ts_regression,
        }

        # Cross-sectional functions
        self.cs_funcs = {
            "cs_rank": self._cs_rank,
            "cs_zscore": self._cs_zscore,
            "cs_mean": self._cs_mean,
            "cs_std": self._cs_std,
            "cs_sum": self._cs_sum,
            "cs_prod": self._cs_prod,
        }

        # Custom functions
        self.custom_funcs: dict[str, Callable[..., Any]] = {
            "zscore": self._zscore,
            "rank": self._rank,
            "if": self._if_func,
            "where": self._if_func,
        }

    def evaluate(self, node: ASTNode) -> Any:
        """Evaluate an AST node."""
        if isinstance(node, (Number, String)):
            return node.value
        if isinstance(node, Identifier):
            return self._get_variable(node.name)
        if isinstance(node, BinaryOp):
            return self._eval_binary_op(node)
        if isinstance(node, UnaryOp):
            return self._eval_unary_op(node)
        if isinstance(node, FunctionCall):
            return self._eval_function_call(node)
        if isinstance(node, IfExpr):
            return self._eval_if(node)
        if isinstance(node, Assignment):
            val = self.evaluate(node.value)
            self.variables[node.name] = val
            return val
        if isinstance(node, Program):
            result = None
            for stmt in node.statements:
                result = self.evaluate(stmt)
            return result
        raise ValueError(f"Unknown AST node type: {type(node)}")

    def _get_variable(self, name: str) -> Any:
        # Check user variables first
        if name in self.variables:
            return self.variables[name]

        # Check data
        if name in self.data:
            return self.data[name]

        # Try feature columns
        for col in self.feature_columns:
            if col in self.data:
                df = self.data[col]
                if name in df.columns:
                    return df[name]

        raise NameError(f"Variable '{name}' not found")

    def _eval_binary_op(self, node: BinaryOp) -> Any:
        left = self.evaluate(node.left)
        right = self.evaluate(node.right)

        # Handle panel data (DataFrame) operations
        if isinstance(left, pd.DataFrame) and isinstance(right, pd.DataFrame):
            return self._align_and_apply(left, right, node.op)
        if isinstance(left, pd.DataFrame):
            return self._apply_scalar_to_panel(left, right, node.op, left_first=True)
        if isinstance(right, pd.DataFrame):
            return self._apply_scalar_to_panel(left, right, node.op, left_first=False)
        return self._apply_scalar(left, right, node.op)

    def _eval_unary_op(self, node: UnaryOp) -> Any:
        operand = self.evaluate(node.operand)

        if isinstance(operand, pd.DataFrame):
            if node.op == TokenType.MINUS:
                return -operand
            if node.op == TokenType.NOT:
                return ~operand.astype(bool)
        else:
            if node.op == TokenType.MINUS:
                return -operand
            if node.op == TokenType.NOT:
                return not operand
        raise ValueError(f"Unsupported unary operation: {node.op}")

    def _eval_function_call(self, node: FunctionCall) -> Any:
        name = node.name.lower()
        args = [self.evaluate(arg) for arg in node.args]

        # Unary time-series functions: func(series, window)
        if name in self.unary_funcs:
            if len(args) < 1 or len(args) > 2:
                raise TypeError(f"{name} requires 1-2 arguments")
            series = args[0]
            window = args[1] if len(args) > 1 else 20
            return self.unary_funcs[name](series, window)

        # Binary time-series functions: func(series1, series2, window)
        if name in self.binary_ts_funcs:
            if len(args) < 2 or len(args) > 3:
                raise TypeError(f"{name} requires 2-3 arguments")
            s1, s2 = args[0], args[1]
            window = args[2] if len(args) > 2 else 20
            return self.binary_ts_funcs[name](s1, s2, window)

        # Cross-sectional functions: func(series, axis=1)
        if name in self.cs_funcs:
            if len(args) < 1 or len(args) > 2:
                raise TypeError(f"{name} requires 1-2 arguments")
            return self.cs_funcs[name](args[0], args[1] if len(args) > 1 else 1)

        # Custom functions
        if name in self.custom_funcs:
            return self.custom_funcs[name](*args)

        raise NameError(f"Unknown function: {name}")

    def _eval_if(self, node: IfExpr) -> Any:
        cond = self.evaluate(node.condition)
        true_val = self.evaluate(node.true_branch)
        false_val = self.evaluate(node.false_branch)

        if isinstance(cond, pd.DataFrame):
            return cond.where(cond, false_val).where(~cond, true_val)
        return true_val if cond else false_val

    # Panel alignment and broadcasting
    def _align_and_apply(self, left: pd.DataFrame, right: pd.DataFrame,
                         op: TokenType) -> pd.DataFrame:
        # Align on both index and columns
        left_aligned, right_aligned = left.align(right, join="outer", axis=0)
        left_aligned, right_aligned = left_aligned.align(right_aligned, join="outer", axis=1)
        return self._apply_scalar_to_panel(left_aligned, right_aligned, op, left_first=True)

    def _apply_scalar_to_panel(self, left: Any, right: Any, op: TokenType,
                               left_first: bool) -> pd.DataFrame:
        if left_first:
            panel, scalar = left, right
        else:
            panel, scalar = right, left

        if isinstance(scalar, pd.DataFrame):
            # Both are DataFrames - apply element-wise
            result = panel.copy()
            for col in result.columns:
                if col in scalar.columns:
                    result[col] = self._apply_scalar(result[col], scalar[col], op)
            return result

        result = panel.copy()
        for col in result.columns:
            result[col] = self._apply_scalar(result[col], scalar, op) if left_first \
                         else self._apply_scalar(scalar, result[col], op)
        return result

    def _apply_scalar(self, left: Any, right: Any, op: TokenType) -> Any:
        ops = {
            TokenType.PLUS: operator.add,
            TokenType.MINUS: operator.sub,
            TokenType.MULTIPLY: operator.mul,
            TokenType.DIVIDE: operator.truediv,
            TokenType.MODULO: operator.mod,
            TokenType.POWER: operator.pow,
            TokenType.EQ: operator.eq,
            TokenType.NE: operator.ne,
            TokenType.LT: operator.lt,
            TokenType.GT: operator.gt,
            TokenType.LE: operator.le,
            TokenType.GE: operator.ge,
            TokenType.AND: operator.and_,
            TokenType.OR: operator.or_,
        }
        if op not in ops:
            raise ValueError(f"Unsupported operator: {op}")
        try:
            return ops[op](left, right)
        except Exception:
            return float("nan")

    # =========================================================================
    # Built-in Function Implementations
    # =========================================================================

    # Unary time-series functions
    def _ts_rank(self, series: pd.DataFrame, window: int) -> pd.DataFrame:
        """Rolling rank within window."""
        return series.rolling(window=window, min_periods=1).apply(
            lambda x: pd.Series(x).rank().iloc[-1] if len(x) > 0 else np.nan,
            raw=True
        )

    def _ts_zscore(self, series: pd.DataFrame, window: int) -> pd.DataFrame:
        """Rolling z-score normalization."""
        mean = series.rolling(window=window, min_periods=1).mean()
        std = series.rolling(window=window, min_periods=1).std()
        return (series - mean) / std.replace(0, np.nan)

    def _ts_mean(self, series: pd.DataFrame, window: int) -> pd.DataFrame:
        """Rolling mean."""
        return series.rolling(window=window, min_periods=1).mean()

    def _ts_std(self, series: pd.DataFrame, window: int) -> pd.DataFrame:
        """Rolling standard deviation."""
        return series.rolling(window=window, min_periods=1).std()

    def _ts_min(self, series: pd.DataFrame, window: int) -> pd.DataFrame:
        """Rolling minimum."""
        return series.rolling(window=window, min_periods=1).min()

    def _ts_max(self, series: pd.DataFrame, window: int) -> pd.DataFrame:
        """Rolling maximum."""
        return series.rolling(window=window, min_periods=1).max()

    def _ts_median(self, series: pd.DataFrame, window: int) -> pd.DataFrame:
        """Rolling median."""
        return series.rolling(window=window, min_periods=1).median()

    def _ts_delta(self, series: pd.DataFrame, window: int) -> pd.DataFrame:
        """Rolling difference: current - value window periods ago."""
        return series.diff(periods=window)

    def _ts_returns(self, series: pd.DataFrame, window: int) -> pd.DataFrame:
        """Rolling returns: (current - lag) / lag."""
        lagged = series.shift(window)
        return (series - lagged) / lagged.replace(0, np.nan)

    def _ts_log(self, series: pd.DataFrame, window: int) -> pd.DataFrame:
        """Natural logarithm."""
        del window
        return np.log(series.replace(0, np.nan))

    def _ts_sqrt(self, series: pd.DataFrame, window: int) -> pd.DataFrame:
        """Square root."""
        del window
        return np.sqrt(series.clip(lower=0))

    def _ts_abs(self, series: pd.DataFrame, window: int) -> pd.DataFrame:
        """Absolute value."""
        del window
        return series.abs()

    def _ts_sign(self, series: pd.DataFrame, window: int) -> pd.DataFrame:
        """Sign function: -1, 0, 1."""
        del window
        return np.sign(series)

    def _ts_reverse(self, series: pd.DataFrame, window: int) -> pd.DataFrame:
        """Reverse the series (multiply by -1)."""
        del window
        return -series

    def _ts_decay(self, series: pd.DataFrame, window: int) -> pd.DataFrame:
        """Exponential decay weighting."""
        weights = np.exp(-np.arange(window) / (window / 3))
        weights = weights / weights.sum()
        return series.rolling(window=window, min_periods=1).apply(
            lambda x: np.dot(x, weights[-len(x):]) if len(x) > 0 else np.nan,
            raw=True
        )

    # Binary time-series functions
    def _ts_corr(self, s1: pd.DataFrame, s2: pd.DataFrame, window: int) -> pd.DataFrame:
        """Rolling correlation."""
        s1_aligned, s2_aligned = s1.align(s2, join="outer", axis=0)
        s1_aligned, s2_aligned = s1_aligned.align(s2_aligned, join="outer", axis=1)
        return s1_aligned.rolling(window=window, min_periods=2).corr(s2_aligned)

    def _ts_cov(self, s1: pd.DataFrame, s2: pd.DataFrame, window: int) -> pd.DataFrame:
        """Rolling covariance."""
        s1_aligned, s2_aligned = s1.align(s2, join="outer", axis=0)
        s1_aligned, s2_aligned = s1_aligned.align(s2_aligned, join="outer", axis=1)
        return s1_aligned.rolling(window=window, min_periods=2).cov(s2_aligned)

    def _ts_sum(self, s1: pd.DataFrame, s2: pd.DataFrame, window: int) -> pd.DataFrame:
        """Rolling sum of two series."""
        s1_aligned, s2_aligned = s1.align(s2, join="outer", axis=0)
        s1_aligned, s2_aligned = s1_aligned.align(s2_aligned, join="outer", axis=1)
        return (s1_aligned + s2_aligned).rolling(window=window, min_periods=1).sum()

    def _ts_prod(self, s1: pd.DataFrame, s2: pd.DataFrame, window: int) -> pd.DataFrame:
        """Rolling product of two series."""
        s1_aligned, s2_aligned = s1.align(s2, join="outer", axis=0)
        s1_aligned, s2_aligned = s1_aligned.align(s2_aligned, join="outer", axis=1)
        return (s1_aligned * s2_aligned).rolling(window=window, min_periods=1).apply(
            lambda x: np.prod(x) if len(x) > 0 else np.nan, raw=True
        )

    def _ts_beta(self, s1: pd.DataFrame, s2: pd.DataFrame, window: int) -> pd.DataFrame:
        """Rolling beta (regression coefficient)."""
        s1_aligned, s2_aligned = s1.align(s2, join="outer", axis=0)
        s1_aligned, s2_aligned = s1_aligned.align(s2_aligned, join="outer", axis=1)
        cov = s1_aligned.rolling(window=window, min_periods=2).cov(s2_aligned)
        var = s2_aligned.rolling(window=window, min_periods=2).var()
        return cov / var.replace(0, np.nan)

    def _ts_regression(self, s1: pd.DataFrame, s2: pd.DataFrame, window: int) -> pd.DataFrame:
        """Rolling linear regression R-squared."""
        s1_aligned, s2_aligned = s1.align(s2, join="outer", axis=0)
        s1_aligned, s2_aligned = s1_aligned.align(s2_aligned, join="outer", axis=1)
        corr = s1_aligned.rolling(window=window, min_periods=2).corr(s2_aligned)
        return corr ** 2

    # Cross-sectional functions
    def _cs_rank(self, series: pd.DataFrame, axis: int = 1) -> pd.DataFrame:
        """Cross-sectional rank."""
        return series.rank(axis=axis, method="average")

    def _cs_zscore(self, series: pd.DataFrame, axis: int = 1) -> pd.DataFrame:
        """Cross-sectional z-score."""
        mean = series.mean(axis=axis)
        std = series.std(axis=axis)
        if axis == 1:
            return series.sub(mean, axis=0).div(std.replace(0, np.nan), axis=0)
        return series.sub(mean, axis=1).div(std.replace(0, np.nan), axis=1)

    def _cs_mean(self, series: pd.DataFrame, axis: int = 1) -> pd.DataFrame:
        """Cross-sectional mean."""
        return series.mean(axis=axis)

    def _cs_std(self, series: pd.DataFrame, axis: int = 1) -> pd.DataFrame:
        """Cross-sectional standard deviation."""
        return series.std(axis=axis)

    def _cs_sum(self, series: pd.DataFrame, axis: int = 1) -> pd.DataFrame:
        """Cross-sectional sum."""
        return series.sum(axis=axis)

    def _cs_prod(self, series: pd.DataFrame, axis: int = 1) -> pd.DataFrame:
        """Cross-sectional product."""
        return series.prod(axis=axis)

    # Custom functions
    def _zscore(self, series: pd.DataFrame) -> pd.DataFrame:
        """Global z-score normalization."""
        mean = series.stack().mean()
        std = series.stack().std()
        return (series - mean) / std if std != 0 else series * 0

    def _rank(self, series: pd.DataFrame) -> pd.DataFrame:
        """Global rank."""
        return series.rank(method="average")

    def _if_func(self, condition: Any, true_val: Any, false_val: Any) -> Any:
        """Conditional function: if(condition, true_val, false_val)."""
        if isinstance(condition, pd.DataFrame):
            return condition.where(condition, false_val).where(~condition, true_val)
        return true_val if condition else false_val


# =============================================================================
# Convenience Functions
# =============================================================================

def parse_expression(source: str) -> Program:
    """Parse a DSL expression string into an AST."""
    lexer = Lexer(source)
    tokens = lexer.tokenize()
    parser = Parser(tokens)
    return parser.parse()


def evaluate_expression(source: str, data: dict[str, pd.DataFrame],
                        feature_columns: list[str] | None = None) -> Any:
    """Parse and evaluate a DSL expression in one call."""
    ast = parse_expression(source)
    evaluator = DSLEvaluator(data, feature_columns)
    return evaluator.evaluate(ast)


def compile_expression(source: str) -> Callable[[dict[str, pd.DataFrame], list[str] | None], Any]:
    """Compile a DSL expression into a callable function."""
    ast = parse_expression(source)

    def compiled_func(data: dict[str, pd.DataFrame],
                      feature_columns: list[str] | None = None) -> Any:
        evaluator = DSLEvaluator(data, feature_columns)
        return evaluator.evaluate(ast)

    return compiled_func


# =============================================================================
# Main entry point for testing
# =============================================================================

if __name__ == "__main__":
    # Simple test
    test_expr = "ts_rank(close, 20) + ts_zscore(volume, 10)"
    print(f"Testing: {test_expr}")

    # Create sample data
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    assets = ["A", "B", "C"]

    data = {
        "close": pd.DataFrame(
            np.random.randn(100, 3).cumsum(axis=0) + 100,
            index=dates, columns=assets
        ),
        "volume": pd.DataFrame(
            np.random.rand(100, 3) * 1e6,
            index=dates, columns=assets
        ),
    }

    try:
        result = evaluate_expression(test_expr, data)
        print(f"Result shape: {result.shape}")
        print(result.tail())
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
