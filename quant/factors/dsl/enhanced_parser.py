"""增强版 DSL 解析器 - 支持模板、组合、编译优化。"""

from __future__ import annotations

import ast
import contextlib
import operator
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .parser import ASTNode, BinaryOp, FunctionCall, Identifier, UnaryOp
from .parser import FactorDSLParser as BaseParser
from .template_registry import TemplateRegistry, get_default_registry


@dataclass
class ParseResult:
    ast: ASTNode | None = None
    expression: str = ""
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    variables: list[str] = field(default_factory=list)


_FORBIDDEN_CALLS = frozenset({
    "__import__", "eval", "exec", "compile", "open", "input", "breakpoint",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "memoryview",
})
_FORBIDDEN_NODES = (
    ast.Lambda, ast.Import, ast.ImportFrom, ast.Await, ast.Yield, ast.YieldFrom,
    ast.Starred, ast.NamedExpr,
)


class _UnsafeExpressionTypeError(TypeError, ValueError):
    """非法 AST 节点类型，同时兼容公开 ValueError 合同。"""


from typing import Callable

_BIN_OPS: dict[type[ast.AST], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.AST], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos, ast.USub: operator.neg,
    ast.Not: operator.not_, ast.Invert: operator.invert,
}
_COMPARE_OPS: dict[type[ast.AST], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
    ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
}


def _parse_validated(expression: str) -> ast.expr:
    """Parse and reject unsafe constructs, returning the expression node."""
    try:
        tree = ast.parse(str(expression), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"表达式语法非法: {exc.msg}") from exc

    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_NODES):
            raise _UnsafeExpressionTypeError(
                f"表达式含不允许的语法: {type(node).__name__}"
            )
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError(f"表达式含不允许的属性访问: {node.attr}")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError(f"表达式含不允许的名称: {node.id}")
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in _FORBIDDEN_CALLS:
                raise ValueError(f"表达式含不允许的调用: {func.id}")
            if isinstance(func, ast.Attribute) and func.attr.startswith("_"):
                raise ValueError(f"表达式含不允许的方法调用: {func.attr}")
            if any(keyword.arg is None for keyword in node.keywords):
                raise ValueError("表达式不支持 **kwargs 展开")
    return tree.body


def validate_safe_expression(expression: str) -> None:
    """Reject expression text that could escape the ``eval`` sandbox.

    ``eval`` with ``{"__builtins__": {}}`` is *not* a sandbox: any object in the
    local dict exposes ``__class__``, so ``().__class__.__bases__[0].__subclasses__()``
    can walk out. This keeps the arithmetic / pandas-method-chain surface
    (``close.rolling(20).mean()``) while blocking dunder access and dangerous
    builtin calls. Raises ``ValueError`` on the first offending construct.
    """
    _parse_validated(expression)


def _eval_constant(node: ast.Constant, env: dict[str, Any]) -> Any:
    del env
    return node.value


def _eval_name(node: ast.Name, env: dict[str, Any]) -> Any:
    if node.id in env:
        return env[node.id]
    raise NameError(f"name {node.id!r} is not defined")


def _eval_binop(node: ast.BinOp, env: dict[str, Any]) -> Any:
    func = _BIN_OPS.get(type(node.op))
    if func is None:
        raise ValueError(f"不支持的运算符: {type(node.op).__name__}")
    return func(_evaluate(node.left, env), _evaluate(node.right, env))


def _eval_unaryop(node: ast.UnaryOp, env: dict[str, Any]) -> Any:
    func: Callable[[Any], Any] | None = _UNARY_OPS.get(type(node.op))
    if func is None:
        raise ValueError(f"不支持的一元运算符: {type(node.op).__name__}")
    return func(_evaluate(node.operand, env))


def _eval_boolop(node: ast.BoolOp, env: dict[str, Any]) -> Any:
    result: Any = None
    is_and = isinstance(node.op, ast.And)
    for value in node.values:
        result = _evaluate(value, env)
        if is_and and not result:
            return result
        if not is_and and result:
            return result
    return result


def _eval_compare(node: ast.Compare, env: dict[str, Any]) -> Any:
    left = _evaluate(node.left, env)
    if len(node.ops) == 1:
        # Single comparison keeps the raw result so element-wise comparisons on
        # pandas/numpy objects behave exactly like ``eval`` did.
        func = _COMPARE_OPS.get(type(node.ops[0]))
        if func is None:
            raise ValueError(f"不支持的比较运算符: {type(node.ops[0]).__name__}")
        return func(left, _evaluate(node.comparators[0], env))

    # Chained comparison (a < b < c) needs truthiness; only meaningful on scalars.
    for op, comparator in zip(node.ops, node.comparators, strict=False):
        func = _COMPARE_OPS.get(type(op))
        if func is None:
            raise ValueError(f"不支持的比较运算符: {type(op).__name__}")
        right = _evaluate(comparator, env)
        if not func(left, right):
            return False
        left = right
    return True


def _eval_ifexp(node: ast.IfExp, env: dict[str, Any]) -> Any:
    branch = node.body if _evaluate(node.test, env) else node.orelse
    return _evaluate(branch, env)


def _eval_attribute(node: ast.Attribute, env: dict[str, Any]) -> Any:
    base = _evaluate(node.value, env)
    return getattr(base, node.attr)


def _eval_call(node: ast.Call, env: dict[str, Any]) -> Any:
    func = _evaluate(node.func, env)
    if not callable(func):
        raise TypeError("表达式调用了不可调用对象")
    args = [_evaluate(arg, env) for arg in node.args]
    kwargs = {kw.arg: _evaluate(kw.value, env) for kw in node.keywords if kw.arg is not None}
    return func(*args, **kwargs)


def _eval_subscript(node: ast.Subscript, env: dict[str, Any]) -> Any:
    index = node.slice
    if isinstance(index, ast.Slice):
        index_val = slice(
            _evaluate(index.lower, env) if index.lower else None,
            _evaluate(index.upper, env) if index.upper else None,
            _evaluate(index.step, env) if index.step else None,
        )
    else:
        index_val = _evaluate(index, env)
    return _evaluate(node.value, env)[index_val]


def _eval_sequence(node: ast.List | ast.Tuple, env: dict[str, Any]) -> Any:
    items = [_evaluate(element, env) for element in node.elts]
    return tuple(items) if isinstance(node, ast.Tuple) else items


_EVALUATORS: dict[type[ast.AST], Callable[[ast.expr, dict[str, Any]], Any]] = {
    ast.Constant: _eval_constant,  # type: ignore[dict-item]
    ast.Name: _eval_name,  # type: ignore[dict-item]
    ast.BinOp: _eval_binop,  # type: ignore[dict-item]
    ast.UnaryOp: _eval_unaryop,  # type: ignore[dict-item]
    ast.BoolOp: _eval_boolop,  # type: ignore[dict-item]
    ast.Compare: _eval_compare,  # type: ignore[dict-item]
    ast.IfExp: _eval_ifexp,  # type: ignore[dict-item]
    ast.Attribute: _eval_attribute,  # type: ignore[dict-item]
    ast.Call: _eval_call,  # type: ignore[dict-item]
    ast.Subscript: _eval_subscript,  # type: ignore[dict-item]
    ast.List: _eval_sequence,  # type: ignore[dict-item]
    ast.Tuple: _eval_sequence,  # type: ignore[dict-item]
}


def _evaluate(node: ast.expr, env: dict[str, Any]) -> Any:
    """Evaluate an already-validated node without ``eval``/builtins."""
    handler = _EVALUATORS.get(type(node))
    if handler is None:
        raise ValueError(f"不支持的表达式节点: {type(node).__name__}")
    return handler(node, env)


def compile_expression(expression: str) -> Callable[[dict[str, Any]], Any]:
    """Compile expression text into a callable ``f(local_dict)``.

    This never touches the interpreter's evaluation machinery: names resolve
    *only* from ``local_dict``, and only whitelisted node types are executed.
    """
    node = _parse_validated(expression)

    def _run(local_dict: dict[str, Any] | None = None) -> Any:
        return _evaluate(node, dict(local_dict or {}))

    return _run


class EnhancedDSLParser:
    def __init__(self, registry: TemplateRegistry | None = None) -> None:
        self.base_parser = BaseParser()
        self.registry = registry or get_default_registry()
        self._compile_cache: dict[str, Callable[..., Any]] = {}

    def parse(self, expression: str) -> ParseResult:
        result = ParseResult()

        expanded_expr, template_errors = self._expand_templates(expression)
        result.errors.extend(template_errors)
        result.expression = expanded_expr

        if result.errors:
            return result

        try:
            ast = self.base_parser.parse(expanded_expr)
            result.ast = ast
        except Exception as e:
            result.errors.append("Parse error: " + str(e))
            return result

        result.variables = self._extract_variables(ast)

        return result

    def _expand_templates(self, expression: str) -> tuple[str, list[str]]:
        errors: list[str] = []
        pattern = r"@(\w+)(?:\s*\(\s*([^)]*)\s*\))?"

        def replace_template(match: re.Match[str]) -> str:
            template_name = match.group(1)
            params_str = match.group(2) or ""

            params: dict[str, Any] = {}
            if params_str.strip():
                params_str = params_str.strip()
                if params_str.startswith("{") and params_str.endswith("}"):
                    params_str = params_str[1:-1]

                for param in params_str.split(","):
                    param = param.strip()
                    if ":" in param:
                        key, value = param.split(":", 1)
                        key = key.strip().strip('"').strip("'")
                        value = value.strip().strip('"').strip("'")
                        with contextlib.suppress(ValueError):
                            value = float(value) if "." in value else int(value)
                        params[key] = value

            template = self.registry.get(template_name)
            if not template:
                errors.append("Template '" + template_name + "' not found")
                return match.group(0)

            try:
                return str(template.instantiate(params))
            except Exception as e:
                errors.append("Template '" + template_name + "' error: " + str(e))
                return match.group(0)

        expanded = re.sub(pattern, replace_template, expression)
        return expanded, errors

    def _extract_variables(self, node: ASTNode, variables: list[str] | None = None) -> list[str]:
        if variables is None:
            variables = []

        if isinstance(node, Identifier):
            if node.name not in variables:
                variables.append(node.name)
        elif isinstance(node, BinaryOp):
            self._extract_variables(node.left, variables)
            self._extract_variables(node.right, variables)
        elif isinstance(node, UnaryOp):
            self._extract_variables(node.operand, variables)
        elif isinstance(node, FunctionCall):
            for arg in node.args:
                self._extract_variables(arg, variables)

        return variables

    def compile(self, expression: str, backend: str = "pandas") -> Callable[[dict[str, Any]], Any]:
        # Validate *before* caching: parsing/validation is cheap and keeps the
        # cache free of unsafe expressions (see validate_safe_expression).
        _parse_validated(expression)
        cache_key = backend + ":" + expression
        if cache_key in self._compile_cache:
            return self._compile_cache[cache_key]

        if backend == "numexpr":
            try:
                import numexpr as ne
                compiled_fn: Callable[[dict[str, Any]], Any] = lambda local_dict: ne.evaluate(expression, local_dict=local_dict)
                self._compile_cache[cache_key] = compiled_fn
            except ImportError:
                pass
            else:
                return compiled_fn

        # ``pandas`` and any unknown backend: safe AST interpreter, no ``eval``.
        compiled_fn = compile_expression(expression)
        self._compile_cache[cache_key] = compiled_fn
        return compiled_fn


class FactorExpressionBuilder:
    def __init__(self, registry: TemplateRegistry | None = None) -> None:
        self.registry = registry or get_default_registry()
        self._parts: list[str] = []
        self._params: dict[str, Any] = {}

    def template(self, name: str, **params: Any) -> 'FactorExpressionBuilder':
        template = self.registry.get(name)
        if not template:
            raise ValueError("Template '" + name + "' not found")
        expanded = template.instantiate(params)
        self._parts.append("(" + expanded + ")")
        return self

    def add(self, expression: str) -> 'FactorExpressionBuilder':
        self._parts.append("(" + expression + ")")
        return self

    def multiply(self) -> 'FactorExpressionBuilder':
        if len(self._parts) < 2:
            raise ValueError("Need at least 2 parts to multiply")
        combined = " * ".join(self._parts)
        self._parts = ["(" + combined + ")"]
        return self

    def add_op(self) -> 'FactorExpressionBuilder':
        if len(self._parts) < 2:
            raise ValueError("Need at least 2 parts to add")
        combined = " + ".join(self._parts)
        self._parts = ["(" + combined + ")"]
        return self

    def divide(self) -> 'FactorExpressionBuilder':
        if len(self._parts) < 2:
            raise ValueError("Need at least 2 parts to divide")
        combined = " / ".join(self._parts)
        self._parts = ["(" + combined + ")"]
        return self

    def weight(self, weights: list[float]) -> 'FactorExpressionBuilder':
        if len(self._parts) != len(weights):
            raise ValueError("Number of weights must match number of parts")
        weighted_parts = ["(" + str(w) + ") * (" + p + ")" for w, p in zip(weights, self._parts, strict=False)]
        combined = " + ".join(weighted_parts)
        self._parts = ["(" + combined + ")"]
        return self

    def zscore(self, window: int = 20) -> 'FactorExpressionBuilder':
        if not self._parts:
            raise ValueError("No expression to standardize")
        expr = self._parts[0]
        standardized = "(" + expr + " - " + expr + ".rolling(" + str(window) + ").mean()) / " + expr + ".rolling(" + str(window) + ").std()"
        self._parts = [standardized]
        return self

    def rank(self, method: str = "average") -> 'FactorExpressionBuilder':
        if not self._parts:
            raise ValueError("No expression to rank")
        expr = self._parts[0]
        ranked = expr + ".rank(axis=1, method='" + method + "', pct=True)"
        self._parts = [ranked]
        return self

    def winsorize(self, lower: float = 0.01, upper: float = 0.99) -> 'FactorExpressionBuilder':
        if not self._parts:
            raise ValueError("No expression to winsorize")
        expr = self._parts[0]
        winsorized = expr + ".clip(lower=" + expr + ".quantile(" + str(lower) + ", axis=1), upper=" + expr + ".quantile(" + str(upper) + ", axis=1), axis=1)"
        self._parts = [winsorized]
        return self

    def build(self) -> str:
        if not self._parts:
            raise ValueError("No expression parts")
        return self._parts[0] if len(self._parts) == 1 else " + ".join(self._parts)

    def __str__(self) -> str:
        return self.build()


def parse_expression(expression: str, registry: TemplateRegistry | None = None) -> ParseResult:
    parser = EnhancedDSLParser(registry)
    return parser.parse(expression)


def build_expression(*parts: Any, registry: TemplateRegistry | None = None) -> FactorExpressionBuilder:
    builder = FactorExpressionBuilder(registry)
    for part in parts:
        if isinstance(part, tuple) and len(part) == 2:
            builder.template(part[0], **part[1])
        else:
            builder.add(str(part))
    return builder


def compile_factor(expression: str, backend: str = "pandas") -> Callable[[dict[str, Any]], Any]:
    parser = EnhancedDSLParser()
    return parser.compile(expression, backend)
