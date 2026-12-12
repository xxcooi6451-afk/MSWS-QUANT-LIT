"""因子正交化：把多个因子面板合成为正交主成分（P0：纯计算，无 I/O）。

对应 gap 5.1 的 ``_orthogonalize_factors()``。算法原语早就在
``quant/factors/mining/gp_v2/orthogonalization/pca.py``（``FactorPCA`` /
``ICWeightedPCA``），本模块只负责把「对齐口径 → 拟合 → 还原成 (dates × assets)
面板 → 产出可复现 recipe」这一段接起来。

设计约束（详见 ``docs/factor_orthogonalization_plan.md``）：

* 对齐口径与 ``compute_correlation_matrix()`` 一致：``.stack()`` + inner join + dropna；
* 产出的是**新增**因子，不覆盖原始因子；
* ``recipe`` 是纯 JSON（不含 sklearn 对象），足够重建主成分得分；
* 主成分命名由 recipe 的规范化哈希决定 → 相同输入得到相同名字（幂等）。

注意：不要用 ``pca_orthogonalize()`` / ``ic_pca_orthogonalize()`` 这两个便捷函数，
它们不传 ``feature_names``，``PCAResult.feature_names`` 会退化成 ``factor_0`` 占位名，
载荷表就没法按真实因子名对齐。这里直接实例化类并传名字。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd

from quant.exceptions import ConfigurationError
from quant.factors.mining.gp_v2.orthogonalization.pca import (
    FactorPCA,
    ICWeightedPCA,
    PCAResult,
)

_METHODS = ("pca", "ic_pca")
#: 解释方差累计到多少就够（缺省组件数规则的一部分）
_VARIANCE_TARGET = 0.9
#: 缺省最多取几个主成分
_MAX_DEFAULT_COMPONENTS = 5


@dataclass(frozen=True)
class OrthogonalComponent:
    """一个正交主成分：可直接落库的因子面板 + 它的配方。"""

    name: str  # "pca_1@<hash>" / "icpca_1@<hash>"
    panel: pd.DataFrame  # (dates × assets)
    loadings: Mapping[str, float]  # 参与的因子名 → 系数
    explained_variance_ratio: float


@dataclass(frozen=True)
class OrthogonalizationResult:
    method: str
    source_factors: tuple[str, ...]  # 实际参与拟合的因子（IC-PCA 已过滤）
    components: tuple[OrthogonalComponent, ...]
    recipe: dict[str, Any]  # 纯 JSON，可存档 / 可回放


def _align_stack(
    panels: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """把多张 (dates × assets) 因子面板对齐成 (n_samples × n_factors)。

    口径与 ``compute_correlation_matrix()`` 保持一致（``.stack()`` + inner join
    + dropna），避免相关性、去冗余、正交化三处各算各的。
    """
    if len(panels) < 2:
        raise ConfigurationError("正交化至少需要两个因子")
    series = []
    for name in sorted(panels):
        panel = panels[name]
        if not isinstance(panel, pd.DataFrame) or panel.empty:
            raise ConfigurationError(f"因子 {name!r} 的面板为空，无法正交化")
        series.append(panel.stack().rename(name))
    aligned = pd.concat(series, axis=1, join="inner").dropna()
    if aligned.empty:
        raise ConfigurationError("因子面板之间没有公共 (date, asset) 样本")
    return aligned


def _validate(method: str, n_components: int | None) -> None:
    if method not in _METHODS:
        raise ConfigurationError(
            f"method 只能是 {' / '.join(_METHODS)}，收到 {method!r}"
        )
    if n_components is not None and n_components < 1:
        raise ConfigurationError("n_components 必须 >= 1")


def _icir_array(
    feature_names: Sequence[str],
    icir_values: Mapping[str, float] | None,
) -> np.ndarray:
    if icir_values is None:
        raise ConfigurationError("method='ic_pca' 需要 icir_values")
    missing = [name for name in feature_names if name not in icir_values]
    if missing:
        raise ConfigurationError(f"缺少这些因子的 ICIR: {', '.join(missing)}")
    return np.array([float(icir_values[name]) for name in feature_names], dtype=float)  # type: ignore[no-any-return]


def _fit(
    matrix: np.ndarray,
    feature_names: Sequence[str],
    *,
    method: str,
    cap: int,
    icir: np.ndarray | None,
    icir_threshold: float,
    standardize: bool,
) -> tuple[np.ndarray, PCAResult, Any]:
    """拟合并返回 (主成分得分, PCAResult, 拟合器)。"""
    if method == "ic_pca":
        fitted = ICWeightedPCA(n_components=cap, icir_threshold=icir_threshold)
        scores = fitted.fit_transform(
            matrix,
            feature_names=list(feature_names),
            icir_values=icir,
            standardize=standardize,
        )
    else:
        fitted = FactorPCA(n_components=cap)
        scores = fitted.fit_transform(
            matrix, feature_names=list(feature_names), standardize=standardize
        )
    return np.asarray(scores, dtype=float), fitted.get_result(), fitted


def _pick_components(result: PCAResult, cap: int) -> int:
    """缺省组件数：解释方差累计 >= 0.9 的最小 k，上限 ``cap``。"""
    ratios = np.asarray(result.explained_variance_ratio, dtype=float)
    if ratios.size == 0:
        return 1
    cumulative: np.ndarray = np.cumsum(ratios)
    reached = int(np.searchsorted(cumulative, _VARIANCE_TARGET)) + 1
    return int(min(cap, max(1, reached)))


def _recipe_digest(recipe: Mapping[str, Any]) -> str:
    payload = json.dumps(recipe, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]


def _build_recipe(
    *,
    method: str,
    result: PCAResult,
    fitted: Any,
    loadings: np.ndarray,
    ratios: np.ndarray,
    ic_weights: np.ndarray | None,
    icir_threshold: float,
    standardize: bool,
) -> dict[str, Any]:
    """配方必须自带标准化参数——只在 PCAResult.mean 里是重建不出得分的。"""
    scaler_mean, scaler_scale = _scaler_recipe(fitted)
    threshold = float(icir_threshold) if method == "ic_pca" else None
    return {
        "version": 1,
        "method": method,
        "standardize": bool(standardize),
        "source_factors": [str(name) for name in result.feature_names],
        "scaler_mean": scaler_mean,
        "scaler_scale": scaler_scale,
        "ic_weights": _plain_or_none(ic_weights),
        "pca_mean": _plain(result.mean),
        "loadings": [_plain(row) for row in loadings],
        "explained_variance_ratio": _plain(ratios),
        "icir_threshold": threshold,
        "n_components_rule": (
            f"cumulative_explained_variance>={_VARIANCE_TARGET} "
            f"capped at {_MAX_DEFAULT_COMPONENTS}"
        ),
    }


def _plain(values: Any) -> list[float]:
    return [float(value) for value in values]


def _plain_or_none(values: Any | None) -> list[float] | None:
    return None if values is None else _plain(values)


def _scaler_recipe(fitted: Any) -> tuple[list[float] | None, list[float] | None]:
    """标准化参数（``standardize=False`` 时两者都是 ``None``）。"""
    scaler = getattr(fitted, "_scaler", None)
    if scaler is None:
        return None, None
    return _plain(scaler.mean_), _plain(scaler.scale_)


def _components_from_scores(
    scores: np.ndarray,
    index: pd.Index,
    *,
    feature_names: Sequence[str],
    loadings: np.ndarray,
    ratios: np.ndarray,
    digest: str,
    prefix: str,
) -> list[OrthogonalComponent]:
    """把 (n_samples × k) 得分还原成 (dates × assets) 面板并打上幂等名字。"""
    components: list[OrthogonalComponent] = []
    for j in range(loadings.shape[0]):
        name = f"{prefix}_{j + 1}@{digest}"
        series = pd.Series(scores[:, j], index=index, name=name)
        components.append(
            OrthogonalComponent(
                name=name,
                panel=series.unstack(),
                loadings={
                    str(factor): float(value)
                    for factor, value in zip(feature_names, loadings[j], strict=False)
                },
                explained_variance_ratio=float(ratios[j]),
            )
        )
    return components


def _assemble_result(
    *,
    method: str,
    scores: np.ndarray,
    result: Any,
    fitted: Any,
    aligned: pd.DataFrame,
    k: int,
    icir_threshold: float,
    standardize: bool,
) -> OrthogonalizationResult:
    loadings = np.asarray(result.components, dtype=float)[:k]
    ratios = np.asarray(result.explained_variance_ratio, dtype=float)[:k]
    recipe = _build_recipe(
        method=method,
        result=result,
        fitted=fitted,
        loadings=loadings,
        ratios=ratios,
        ic_weights=getattr(result, "ic_weights", None),
        icir_threshold=icir_threshold,
        standardize=standardize,
    )
    digest = _recipe_digest(recipe)
    prefix = "icpca" if method == "ic_pca" else "pca"
    return OrthogonalizationResult(
        method=method,
        source_factors=tuple(str(name) for name in result.feature_names),
        components=tuple(
            _components_from_scores(
                scores,
                aligned.index,
                feature_names=result.feature_names,
                loadings=loadings,
                ratios=ratios,
                digest=digest,
                prefix=prefix,
            )
        ),
        recipe=recipe,
    )


def orthogonalize_panels(
    panels: Mapping[str, pd.DataFrame],
    *,
    method: str = "ic_pca",
    n_components: int | None = None,
    icir_values: Mapping[str, float] | None = None,
    icir_threshold: float = 0.0,
    standardize: bool = True,
) -> OrthogonalizationResult:
    """把多张因子面板合成为正交主成分。

    Args:
        panels: 因子名 → (dates × assets) 面板。
        method: ``"pca"`` 或 ``"ic_pca"``（后者按 |ICIR| 加权并按阈值过滤因子）。
        n_components: 显式指定主成分数；``None`` 时按解释方差累计 ≥ 0.9 自动取，
            上限 ``min(5, 可用因子数)``。
        icir_values: ``method="ic_pca"`` 必填，因子名 → ICIR。
        icir_threshold: IC-PCA 的 |ICIR| 过滤阈值。
        standardize: 是否先标准化（标准化参数会写进 recipe，保证可回放）。

    Raises:
        ConfigurationError: 因子少于两个、面板为空、无公共样本、method 非法、
            样本数不足以估计（< 2 × 因子数）、IC-PCA 缺 ICIR、组件数越界。
    """
    _validate(method, n_components)
    aligned = _align_stack(panels)
    feature_names = [str(name) for name in aligned.columns]
    matrix = aligned.to_numpy(dtype=float)
    n_samples, n_factors = matrix.shape
    if n_samples < 2 * n_factors:
        raise ConfigurationError(
            f"公共样本 {n_samples} 少于 2 × 因子数 {n_factors}，"
            "样本不足时载荷不可信，拒绝拟合"
        )

    icir = _icir_array(feature_names, icir_values) if method == "ic_pca" else None
    available = n_factors
    if icir is not None:
        kept = int(np.count_nonzero(np.abs(icir) >= icir_threshold))
        if kept == 0:
            # 与 ICWeightedPCA 的兜底一致：全都低于阈值时退化为 25 分位
            kept = max(1, int(round(n_factors * 0.75)))
        available = kept
    cap = min(_MAX_DEFAULT_COMPONENTS, available)
    if n_components is not None and n_components > available:
        raise ConfigurationError(
            f"n_components={n_components} 超过可用因子数 {available}"
        )

    scores, result, fitted = _fit(
        matrix,
        feature_names,
        method=method,
        cap=cap,
        icir=(np.abs(icir) if icir is not None else None),
        icir_threshold=icir_threshold,
        standardize=standardize,
    )
    k = n_components if n_components is not None else _pick_components(result, cap)
    return _assemble_result(
        method=method,
        scores=scores,
        result=result,
        fitted=fitted,
        aligned=aligned,
        k=k,
        icir_threshold=icir_threshold,
        standardize=standardize,
    )


def scores_from_recipe(
    recipe: Mapping[str, Any],
    matrix: np.ndarray,
    feature_names: Sequence[str],
) -> np.ndarray:
    """仅用 ``recipe`` 重算主成分得分（不依赖 sklearn 对象）。

    用途：验证配方确实可复现（契约测试）与事后回放。``feature_names`` 是
    ``matrix`` 的列名，函数按 ``recipe["source_factors"]`` 选列并重排。
    """
    index = {str(name): i for i, name in enumerate(feature_names)}
    missing = [name for name in recipe["source_factors"] if name not in index]
    if missing:
        raise ConfigurationError(f"矩阵缺少这些因子列: {', '.join(missing)}")
    columns = [index[str(name)] for name in recipe["source_factors"]]
    X = np.asarray(matrix, dtype=float)[:, columns]

    scaler_mean = recipe.get("scaler_mean")
    if recipe.get("standardize") and scaler_mean is not None:
        X = (X - np.asarray(scaler_mean, dtype=float)) / np.asarray(
            recipe["scaler_scale"], dtype=float
        )
    weights = recipe.get("ic_weights")
    if weights is not None:
        X = X * np.asarray(weights, dtype=float)
    loadings = np.asarray(recipe["loadings"], dtype=float)
    pca_mean = np.asarray(recipe["pca_mean"], dtype=float)
    return cast(np.ndarray, np.asarray((X - pca_mean) @ loadings.T))


__all__ = [
    "OrthogonalComponent",
    "OrthogonalizationResult",
    "orthogonalize_panels",
    "scores_from_recipe",
]
