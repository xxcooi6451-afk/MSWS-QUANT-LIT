"""经典 Alpha 因子库的只读适配层。

本模块直接复用 ``quant.factors_zoo`` 中带来源和逐因子公式的实现，不把
参数化表达式模板冒充经典定义。Qlib158 的 158 个特征由 154 个信号与
OPEN/HIGH/LOW/VWAP 四个原始输入组成，二者在元数据中明确区分。
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from quant.factors.alpha import FactorCategory
from quant.factors_zoo import iter_alphas

Panel = dict[str, pd.DataFrame]
Compute = Callable[[Panel], pd.DataFrame]

_FAMILY_ALIASES = {
    "101": "alpha101",
    "alpha101": "alpha101",
    "158": "qlib158",
    "qlib158": "qlib158",
    "191": "gtja191",
    "gtja191": "gtja191",
}

_SOURCES = {
    "alpha101": "Kakushadze (2015), arXiv:1601.00991",
    "qlib158": "microsoft/qlib@d5379c520f66a39953bad76234a7019a72796fd0",
    "gtja191": "Guotai Junan Securities (2014), GTJA Alpha 191",
}


def _category(themes: Any) -> FactorCategory:
    tags = {str(item).lower() for item in themes or ()}
    if tags & {"fundamental", "earnings", "value", "quality"}:
        return FactorCategory.FUNDAMENTAL
    if tags & {"alternative", "sentiment"}:
        return FactorCategory.ALTERNATIVE
    if tags & {"microstructure", "intraday"}:
        return FactorCategory.MICROSTRUCTURE
    if tags & {"volatility", "vol"}:
        return FactorCategory.VOLATILITY
    if tags & {"liquidity", "volume"}:
        return FactorCategory.LIQUIDITY
    if tags & {"reversal", "reversion", "mean_reversion"}:
        return FactorCategory.REVERSION
    return FactorCategory.MOMENTUM


@dataclass(frozen=True)
class ClassicFactor:
    """带来源、输入契约和真实计算函数的经典因子。"""

    id: str
    name: str
    family: str
    category: FactorCategory
    formula: str
    source: str
    required_fields: tuple[str, ...]
    frequency: tuple[str, ...]
    min_warmup_bars: int
    _compute: Compute = field(compare=False, repr=False)
    tags: tuple[str, ...] = ()
    notes: str = ""
    is_raw_input: bool = False
    implementation: str = "vendored_compute"
    is_proxy: bool = False
    metadata: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def is_valid(self) -> bool:
        return callable(self._compute) and bool(self.required_fields)

    def missing_fields(self, panel: Panel) -> tuple[str, ...]:
        return tuple(name for name in self.required_fields if name not in panel)

    def compute(self, panel: Panel) -> pd.DataFrame:
        """校验输入后计算，缺失字段、形状漂移和无穷值均显式失败。"""
        missing = self.missing_fields(panel)
        if missing:
            raise KeyError(f"{self.id} 缺少必需字段: {', '.join(missing)}")

        reference = panel.get("close")
        if reference is None:
            reference = panel[self.required_fields[0]]
        result = self._compute(panel)
        if not isinstance(result, pd.DataFrame):
            raise TypeError(f"{self.id} 必须返回 pandas.DataFrame")
        if not result.index.equals(reference.index) or not result.columns.equals(
            reference.columns
        ):
            raise ValueError(f"{self.id} 输出的日期或标的轴与输入面板不一致")
        if np.isinf(result.to_numpy(dtype=np.float64, na_value=np.nan)).any():
            raise ValueError(f"{self.id} 输出包含无穷值")
        return result


def _raw_input(field_name: str) -> ClassicFactor:
    factor_id = f"qlib158_{field_name}"

    def compute(panel: Panel) -> pd.DataFrame:
        return panel[field_name].copy()

    return ClassicFactor(
        id=factor_id,
        name=field_name.upper(),
        family="qlib158",
        category=FactorCategory.MOMENTUM,
        formula=field_name.upper(),
        source=_SOURCES["qlib158"],
        required_fields=(field_name,),
        frequency=("1d",),
        min_warmup_bars=1,
        tags=("raw_input",),
        notes="Qlib Alpha158 原始输入特征，不是独立 Alpha 信号。",
        is_raw_input=True,
        _compute=compute,
    )


def _from_zoo(entry: dict[str, Any]) -> ClassicFactor:
    family = str(entry["zoo"])
    meta = dict(entry["meta"])
    columns = list(meta.get("columns_required") or ())
    columns.extend(meta.get("extras_required") or ())
    required_fields = tuple(dict.fromkeys(str(item) for item in columns))
    themes = tuple(str(item) for item in meta.get("theme") or ())
    return ClassicFactor(
        id=str(entry["id"]),
        name=str(meta.get("nickname") or meta.get("description") or entry["id"]),
        family=family,
        category=_category(themes),
        formula=str(meta.get("formula_latex") or ""),
        source=_SOURCES[family],
        required_fields=required_fields,
        frequency=tuple(str(item) for item in meta.get("frequency") or ()),
        min_warmup_bars=int(meta.get("min_warmup_bars") or 1),
        tags=themes,
        notes=str(meta.get("notes") or ""),
        metadata=meta,
        _compute=entry["compute"],
    )


class ClassicAlphaRegistry:
    """按 Kakushadze101、Qlib158、GTJA191 三个独立谱系索引因子。"""

    def __init__(self, factors: list[ClassicFactor]) -> None:
        self._factors = tuple(factors)
        self._by_id = {factor.id: factor for factor in self._factors}
        if len(self._by_id) != len(self._factors):
            raise ValueError("经典因子 id 存在重复")
        self._by_family = {
            family: tuple(factor for factor in self._factors if factor.family == family)
            for family in set(_FAMILY_ALIASES.values())
        }

    def all(self, version: str | None = None) -> list[ClassicFactor]:
        if version is None:
            return list(self._factors)
        key = str(version).lower()
        if key not in _FAMILY_ALIASES:
            raise ValueError(f"未知经典因子库版本: {version}")
        return list(self._by_family[_FAMILY_ALIASES[key]])

    def get(self, factor_id: str) -> ClassicFactor:
        try:
            return self._by_id[factor_id]
        except KeyError as exc:
            raise KeyError(f"未知经典因子: {factor_id}") from exc

    def coverage(self, version: str) -> dict[str, int]:
        factors = self.all(version)
        raw_count = sum(factor.is_raw_input for factor in factors)
        return {
            "feature_count": len(factors),
            "signal_count": len(factors) - raw_count,
            "raw_input_count": raw_count,
        }

    def validate(self, version: str | None = None) -> dict[str, Any]:
        factors = self.all(version)
        invalid = [factor.id for factor in factors if not factor.is_valid]
        return {
            "total": len(factors),
            "valid": len(factors) - len(invalid),
            "invalid": len(invalid),
            "errors": invalid,
        }


@lru_cache(maxsize=1)
def _build_registry() -> ClassicAlphaRegistry:
    factors = [
        _from_zoo(entry)
        for entry in iter_alphas()
        if entry["zoo"] in set(_FAMILY_ALIASES.values())
    ]
    factors.extend(_raw_input(name) for name in ("open", "high", "low", "vwap"))
    return ClassicAlphaRegistry(factors)


def get_classic_registry() -> ClassicAlphaRegistry:
    return _build_registry()


def iter_classic_factors(version: str | None = None) -> Iterator[ClassicFactor]:
    return iter(get_classic_registry().all(version))


__all__ = [
    "ClassicAlphaRegistry",
    "ClassicFactor",
    "get_classic_registry",
    "iter_classic_factors",
]
