# Parametric OHLCV expression templates.
#
# The historical ALPHA101/ALPHA158/ALPHA191 names are retained for API
# compatibility. They are slices of one generated template sequence, not the
# classic Kakushadze/Qlib/GTJA definitions; use alpha.classic for those sets.
from __future__ import annotations

import ast
import contextlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

try:
    from quant.services.advanced_mining import parse_expression
except Exception:  # pragma: no cover - parser optional at import time
    parse_expression = None


class FactorCategory(Enum):
    MOMENTUM = "momentum"
    REVERSION = "reversion"
    VOLATILITY = "volatility"
    LIQUIDITY = "liquidity"
    FUNDAMENTAL = "fundamental"
    ALTERNATIVE = "alternative"
    MICROSTRUCTURE = "microstructure"


@dataclass
class AlphaFactor:
    id: str
    name: str
    expression: str
    category: FactorCategory
    description: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    source: str = "parametric_template"
    implementation: str = "expression_template"
    required_fields: tuple[str, ...] = ()
    is_proxy: bool = False
    frequency: str = "1d"

    def __post_init__(self) -> None:
        self._parsed_expr = None
        if not self.required_fields:
            self.required_fields = self._infer_required_fields()
        if parse_expression is not None:
            with contextlib.suppress(Exception):
                self._parsed_expr = parse_expression(self.expression)

    def _infer_required_fields(self) -> tuple[str, ...]:
        """从表达式 AST 提取数据字段，排除函数名与数字常量。"""
        try:
            tree = ast.parse(self.expression, mode="eval")
        except (SyntaxError, ValueError):
            return ()
        functions = {
            node.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        fields = {
            node.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Name) and node.id not in functions
        }
        return tuple(sorted(fields))

    @property
    def parsed_expr(self) -> Any:
        return self._parsed_expr

    @property
    def is_valid(self) -> bool:
        return self._parsed_expr is not None


# ============================================================
# Alpha 001-020: hand-written base factors
# ============================================================
ALPHA: list[AlphaFactor] = [
    AlphaFactor("Alpha001", "Alpha1", "ts_rank(ts_argmax(ts_corr(close, volume, 10), 10), 20)", FactorCategory.MOMENTUM, "Close-volume correlation max position rank"),
    AlphaFactor("Alpha002", "Alpha2", "-1 * ts_delta(close, 1) / close", FactorCategory.REVERSION, "Negative daily return"),
    AlphaFactor("Alpha003", "Alpha3", "-1 * ts_corr(close, volume, 10)", FactorCategory.REVERSION, "Negative price-volume correlation"),
    AlphaFactor("Alpha004", "Alpha4", "-1 * ts_rank(ts_std(close, 10), 20)", FactorCategory.VOLATILITY, "Negative volatility rank"),
    AlphaFactor("Alpha005", "Alpha5", "ts_rank(ts_mean(volume, 10), 20) - ts_rank(ts_mean(volume, 30), 20)", FactorCategory.LIQUIDITY, "Short vs long term volume rank diff"),
    AlphaFactor("Alpha006", "Alpha6", "-1 * ts_corr(open, volume, 10)", FactorCategory.REVERSION, "Negative open-volume correlation"),
    AlphaFactor("Alpha007", "Alpha7", "ts_rank(ts_delta(close, 5), 20)", FactorCategory.MOMENTUM, "5-day price change rank"),
    AlphaFactor("Alpha008", "Alpha8", "-1 * ts_rank(ts_delta(close, 5), 20)", FactorCategory.REVERSION, "Negative 5-day price change rank"),
    AlphaFactor("Alpha009", "Alpha9", "ts_rank(ts_std(close, 5), 20)", FactorCategory.VOLATILITY, "Short-term volatility rank"),
    AlphaFactor("Alpha010", "Alpha10", "ts_rank(ts_delta(ts_mean(close, 10), 5), 20)", FactorCategory.MOMENTUM, "10-day MA 5-day change rank"),
    AlphaFactor("Alpha011", "Alpha11", "ts_rank(ts_corr(close, volume, 5), 20)", FactorCategory.MOMENTUM, "Short-term price-volume correlation rank"),
    AlphaFactor("Alpha012", "Alpha12", "-1 * ts_rank(ts_corr(close, volume, 5), 20)", FactorCategory.REVERSION, "Negative short-term price-volume correlation rank"),
    AlphaFactor("Alpha013", "Alpha13", "ts_rank(ts_delta(close, 10), 20)", FactorCategory.MOMENTUM, "10-day price change rank"),
    AlphaFactor("Alpha014", "Alpha14", "-1 * ts_delta(ts_mean(close, 5), 1) / ts_mean(close, 5)", FactorCategory.REVERSION, "Negative 5-day MA daily change rate"),
    AlphaFactor("Alpha015", "Alpha15", "ts_rank(ts_std(close, 20), 20)", FactorCategory.VOLATILITY, "Medium-term volatility rank"),
    AlphaFactor("Alpha016", "Alpha16", "-1 * ts_rank(ts_corr(close, ts_mean(volume, 10), 10), 20)", FactorCategory.REVERSION, "Negative close vs avg volume correlation rank"),
    AlphaFactor("Alpha017", "Alpha17", "ts_rank(ts_delta(volume, 5), 20)", FactorCategory.LIQUIDITY, "Volume 5-day change rank"),
    AlphaFactor("Alpha018", "Alpha18", "-1 * ts_rank(ts_delta(volume, 5), 20)", FactorCategory.LIQUIDITY, "Negative volume 5-day change rank"),
    AlphaFactor("Alpha019", "Alpha19", "ts_rank(ts_std(volume, 10), 20)", FactorCategory.LIQUIDITY, "Volume volatility rank"),
    AlphaFactor("Alpha020", "Alpha20", "ts_rank(ts_corr(close, ts_mean(volume, 30), 10), 20)", FactorCategory.MOMENTUM, "Close vs long-term avg volume correlation rank"),
]

WINDOWS_81 = [2, 3, 5, 10, 15, 20, 30, 60, 120]

# ============================================================
# Alpha 021-101: 9 pattern families x 9 windows = 81
# ============================================================
FAMILIES_21_101 = [
    ("ts_rank(ts_corr(close, volume, {w}), 20)", FactorCategory.MOMENTUM, "Price-volume correlation rank"),
    ("-1 * ts_rank(ts_corr(close, volume, {w}), 20)", FactorCategory.REVERSION, "Negative price-volume correlation rank"),
    ("ts_rank(ts_std(close, {w}), 20)", FactorCategory.VOLATILITY, "Volatility rank"),
    ("ts_rank(ts_delta(close, {w}), 20)", FactorCategory.MOMENTUM, "Price change rank"),
    ("ts_rank(ts_corr(high, low, {w}), 20)", FactorCategory.VOLATILITY, "High-low correlation rank"),
    ("ts_rank(ts_corr(close, ts_mean(volume, {w}), {w}), 20)", FactorCategory.MOMENTUM, "Close vs avg volume correlation rank"),
    ("-1 * ts_rank(ts_delta(close, {w}), 20)", FactorCategory.REVERSION, "Negative price change rank"),
    ("ts_rank(ts_std(ts_delta(close, 1), {w}), 20)", FactorCategory.VOLATILITY, "Return volatility rank"),
    ("ts_rank(ts_mean(volume, {w}), 20)", FactorCategory.LIQUIDITY, "Average volume rank"),
]

WINDOWS_90 = [2, 3, 5, 10, 15, 20, 30, 60, 120, 250]

# ============================================================
# Alpha 102-191: 10 pattern families x 9 windows = 90
# ============================================================
FAMILIES_102_191 = [
    ("ts_rank(ts_mean(close, {w}) / ts_mean(close, 60) - 1, 20)", FactorCategory.MOMENTUM, "Short/base MA ratio rank"),
    ("ts_rank(ts_delta(close, {w}) / ts_std(ts_delta(close, {w}), 60), 20)", FactorCategory.MOMENTUM, "Normalized return rank"),
    ("-1 * ts_rank(ts_delta(close, {w}) / ts_std(ts_delta(close, {w}), 60), 20)", FactorCategory.REVERSION, "Negative normalized return rank"),
    ("ts_rank(ts_std(close, {w}) / ts_std(close, 60), 20)", FactorCategory.VOLATILITY, "Short/base volatility ratio rank"),
    ("ts_rank(ts_mean(volume, {w}) / ts_mean(volume, 60), 20)", FactorCategory.LIQUIDITY, "Short/base volume ratio rank"),
    ("ts_rank((high - low) / close, {w})", FactorCategory.MICROSTRUCTURE, "Amplitude ratio rank"),
    ("ts_rank((close - open) / (high - low), {w})", FactorCategory.MICROSTRUCTURE, "Body/amplitude ratio rank"),
    ("ts_rank(ts_corr(ts_delta(close, 1), ts_delta(volume, 1), {w}), 20)", FactorCategory.MOMENTUM, "Price-volume change correlation rank"),
    ("ts_rank(ts_delta(ts_corr(close, volume, {w}), 5), 20)", FactorCategory.ALTERNATIVE, "Price-volume correlation change rank"),
    ("ts_rank(ts_std(ts_delta(close, 1), {w}) / ts_std(ts_delta(close, 1), 60), 20)", FactorCategory.VOLATILITY, "Return volatility ratio rank"),
]


def _generate_range(start: int, families: list[tuple[str, FactorCategory, str]], windows: list[int], stop: int) -> list[AlphaFactor]:
    out: list[AlphaFactor] = []
    num = start
    for pattern, cat, desc in families:
        for w in windows:
            if num > stop:
                return out
            out.append(AlphaFactor(
                id=f"Alpha{num:03d}",
                name=f"Alpha{num}",
                expression=pattern.format(w=w),
                category=cat,
                description=f"{desc} (w={w})",
            ))
            num += 1
    return out


ALPHA.extend(_generate_range(21, FAMILIES_21_101, WINDOWS_81, 101))
ALPHA.extend(_generate_range(102, FAMILIES_102_191, WINDOWS_90, 191))

ALPHA101 = ALPHA[:101]
ALPHA158 = ALPHA[:158]
ALPHA191 = ALPHA


# ============================================================
# Registry
# ============================================================
class AlphaRegistry:
    def __init__(self) -> None:
        self._by_id: dict[str, AlphaFactor] = {f.id: f for f in ALPHA191}
        self._by_cat: dict[FactorCategory, list[AlphaFactor]] = {}
        for f in ALPHA191:
            self._by_cat.setdefault(f.category, []).append(f)

    def get(self, fid: str) -> AlphaFactor | None:
        return self._by_id.get(fid)

    def by_category(self, cat: FactorCategory) -> list[AlphaFactor]:
        return self._by_cat.get(cat, [])

    def all(self, ver: str = "191") -> list[AlphaFactor]:
        if ver == "101":
            return ALPHA101
        if ver == "158":
            return ALPHA158
        return ALPHA191

    def valid(self, ver: str = "191") -> list[AlphaFactor]:
        return [f for f in self.all(ver) if f.is_valid]

    def expressions(self, ver: str = "191") -> list[str]:
        return [f.expression for f in self.all(ver)]

    def stats(self) -> dict[str, int]:
        return {c.value: len(v) for c, v in self._by_cat.items()}

    def validate(self, ver: str = "191") -> dict[str, Any]:
        res: dict[str, Any] = {
            "total": 0,
            "valid": 0,
            "invalid": 0,
            "by_cat": {},
            "errors": []
        }
        for f in self.all(ver):
            res["total"] += 1
            cat = f.category.value
            if cat not in res["by_cat"]:
                res["by_cat"][cat] = {"total": 0, "valid": 0}
            res["by_cat"][cat]["total"] += 1
            if f.is_valid:
                res["valid"] += 1
                res["by_cat"][cat]["valid"] += 1
            else:
                res["invalid"] += 1
                res["errors"].append({"id": f.id, "expression": f.expression})
        return res


registry = AlphaRegistry()


def get_registry() -> AlphaRegistry:
    return registry


def get_factors(ver: str = "191") -> list[AlphaFactor]:
    return registry.all(ver)


def get_expressions(ver: str = "191") -> list[str]:
    return registry.expressions(ver)


def validate_factors(ver: str = "191") -> dict[str, Any]:
    return registry.validate(ver)


__all__ = [
    "FactorCategory",
    "AlphaFactor",
    "AlphaRegistry",
    "ALPHA101",
    "ALPHA158",
    "ALPHA191",
    "registry",
    "get_registry",
    "get_factors",
    "get_expressions",
    "validate_factors",
]
