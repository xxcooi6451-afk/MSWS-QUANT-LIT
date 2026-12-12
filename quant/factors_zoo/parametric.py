"""Parametric factor specifications for the vendored factor zoo."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import pandas as pd

Panel = dict[str, pd.DataFrame]
Operator = Callable[[Panel], pd.DataFrame]


@dataclass(frozen=True, slots=True)
class FactorSpec:
    """Declarative description of one factor family/window combination."""

    family: str
    window: int
    description: str
    operator: Operator
    columns_required: tuple[str, ...] = ()
    theme: tuple[str, ...] = ()
    formula_latex: str = ""
    id_prefix: str = "qlib158"


@dataclass(frozen=True, slots=True)
class ParametricFactor:
    """A built factor with a stable public identifier and compute callable."""

    factor_id: str
    metadata: dict[str, object]
    compute: Operator


def build_factor(spec: FactorSpec) -> ParametricFactor:
    """Build an immutable factor handle from a declarative specification."""

    if not spec.family:
        raise ValueError("factor family must not be empty")
    if spec.window < 0:
        raise ValueError("factor window must be >= 0")
    if not callable(spec.operator):
        raise TypeError("factor operator must be callable")

    window_suffix = str(spec.window) if spec.window else ""
    factor_id = f"{spec.family.upper()}{window_suffix}"
    columns = list(spec.columns_required)
    if not columns:
        raise ValueError(f"factor {factor_id} must declare required columns")

    metadata: dict[str, object] = {
        "id": f"{spec.id_prefix}_{spec.family.lower()}{window_suffix}",
        "family": spec.family.upper(),
        "window": spec.window,
        "description": spec.description,
        "theme": list(spec.theme),
        "formula_latex": spec.formula_latex,
        "columns_required": columns,
        "universe": ["equity_us", "equity_cn", "equity_hk"],
        "frequency": ["1d"],
        "decay_horizon": max(spec.window, 1),
        "min_warmup_bars": max(spec.window, 1),
    }
    return ParametricFactor(factor_id=factor_id, metadata=metadata, compute=spec.operator)


def required_columns(specs: Sequence[FactorSpec]) -> tuple[str, ...]:
    """Return the sorted union of columns required by a set of specifications."""

    return tuple(sorted({column for spec in specs for column in spec.columns_required}))


def parametric_factor(
    *,
    family: str,
    description: str,
    columns_required: tuple[str, ...],
    theme: tuple[str, ...] = (),
    window: int = 0,
    formula_latex: str = "",
    id_prefix: str = "qlib158",
):
    """Build a factor decorator from declarative metadata."""

    def decorator(operator: Operator) -> ParametricFactor:
        return build_factor(
            FactorSpec(
                family=family,
                window=window,
                description=description,
                operator=operator,
                columns_required=columns_required,
                theme=theme,
                formula_latex=formula_latex,
                id_prefix=id_prefix,
            )
        )

    return decorator
