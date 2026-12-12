"""契约：因子正交化 service（P0，纯计算层）。

对应 `docs/factor_orthogonalization_plan.md` §6 的第 1–5 项，外加一条实现红线：
载荷必须按**真实因子名**对齐（便捷函数 `pca_orthogonalize()` 不传 feature_names，
会把载荷退化成 `factor_0` 占位名，不能直接用）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.exceptions import ConfigurationError
from quant.services.factor_orthogonalization import (
    orthogonalize_panels,
    scores_from_recipe,
)


def _panels(rows: int = 120, cols: int = 20, seed: int = 3) -> dict:
    """四个因子：f_c 与 f_a/f_b 相关（制造主成分结构），f_d 独立。"""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-01-01", periods=rows, freq="D")
    columns = [f"s{i}" for i in range(cols)]
    first = pd.DataFrame(rng.normal(0, 1, (rows, cols)), index=index,
                         columns=columns)
    second = pd.DataFrame(rng.normal(0, 1, (rows, cols)), index=index,
                          columns=columns)
    return {
        "f_a": first,
        "f_b": second,
        "f_c": (first + second) / np.sqrt(2.0),
        "f_d": pd.DataFrame(rng.normal(0, 1, (rows, cols)), index=index,
                            columns=columns),
    }


def _aligned(panels: dict) -> pd.DataFrame:
    """与 service 同口径的对齐（`.stack()` + inner join + dropna，列名排序）。"""
    series = [panels[name].stack().rename(name) for name in sorted(panels)]
    return pd.concat(series, axis=1, join="inner").dropna()


# ── §6.1 口径 / 可复现 ────────────────────────────────────────────────────

def test_recipe_reproduces_component_panels():
    panels = _panels()
    result = orthogonalize_panels(panels, method="pca", n_components=3)

    aligned = _aligned(panels)
    replay = scores_from_recipe(result.recipe, aligned.to_numpy(),
                                list(aligned.columns))

    assert replay.shape == (len(aligned), 3)
    for j, component in enumerate(result.components):
        values = component.panel.stack().reindex(aligned.index).to_numpy()
        np.testing.assert_allclose(values, replay[:, j], atol=1e-9)


def test_recipe_has_no_volatile_fields():
    """配方要能决定因子名 → 不能带时间戳之类的易变字段。"""
    first = orthogonalize_panels(_panels(), method="pca", n_components=2)
    second = orthogonalize_panels(_panels(), method="pca", n_components=2)

    assert first.recipe == second.recipe
    assert [c.name for c in first.components] == [c.name for c in second.components]
    assert first.components[0].name.startswith("pca_1@")


# ── §6.2 正交性 ───────────────────────────────────────────────────────────

def test_components_are_linearly_orthogonal():
    """PCA 的正交性是**线性**意义下的：Pearson 相关为机器零。

    秩相关（Spearman）只保证「近似小」——秩变换是非线性的，两个线性正交的
    组合其秩相关一般不为 0（实测这组数据约 0.009）。不要把后者当成契约去收紧，
    否则会把正确实现判成错的。
    """
    result = orthogonalize_panels(_panels(), method="pca", n_components=3)

    stacked = pd.concat(
        {c.name: c.panel.stack() for c in result.components},
        axis=1, join="inner").dropna()
    mask = ~np.eye(len(result.components), dtype=bool)

    pearson = stacked.corr().to_numpy()
    assert np.abs(pearson[mask]).max() < 1e-8

    spearman = stacked.corr(method="spearman").to_numpy()
    assert np.abs(spearman[mask]).max() < 0.05


# ── §6.3 解释方差 ─────────────────────────────────────────────────────────

def test_explained_variance_is_monotonic_and_bounded():
    result = orthogonalize_panels(_panels(), method="pca", n_components=4)

    ratios = [c.explained_variance_ratio for c in result.components]
    assert ratios == sorted(ratios, reverse=True)
    assert 0.0 < sum(ratios) <= 1.0 + 1e-9
    assert result.recipe["explained_variance_ratio"] == pytest.approx(ratios)


def test_default_component_count_follows_the_variance_rule():
    """缺省组件数：累计解释方差 ≥ 0.9（未触上限时），且不超过 5 个。"""
    result = orthogonalize_panels(_panels(), method="pca")

    assert 1 <= len(result.components) <= 5
    if len(result.components) < 5:
        assert sum(c.explained_variance_ratio
                   for c in result.components) >= 0.9
    assert result.recipe["n_components_rule"].startswith(
        "cumulative_explained_variance>=0.9")


# ── §6.4 IC-PCA 语义 ──────────────────────────────────────────────────────

def test_ic_pca_drops_factors_below_the_icir_threshold():
    icir = {"f_a": 0.30, "f_b": 0.25, "f_c": 0.02, "f_d": 0.20}

    result = orthogonalize_panels(
        _panels(), method="ic_pca", icir_values=icir, icir_threshold=0.1,
        n_components=2)

    assert "f_c" not in result.source_factors
    for component in result.components:
        assert "f_c" not in component.loadings
    assert result.recipe["icir_threshold"] == pytest.approx(0.1)
    assert result.recipe["ic_weights"] is not None


def test_loadings_use_real_factor_names():
    """不能退化成 factor_0 之类的占位名（便捷函数的老陷阱）。"""
    icir = {"f_a": 0.30, "f_b": 0.25, "f_c": 0.10, "f_d": 0.20}

    result = orthogonalize_panels(
        _panels(), method="ic_pca", icir_values=icir, n_components=2)

    for component in result.components:
        assert set(component.loadings) <= {"f_a", "f_b", "f_c", "f_d"}
        assert not any(name.startswith("factor_")
                       for name in component.loadings)


# ── §6.5 数据不足 / 参数校验 ──────────────────────────────────────────────

def test_rejects_insufficient_samples():
    index = pd.date_range("2024-01-01", periods=1)
    panels = {
        f"f{i}": pd.DataFrame([[1.0, 2.0]], index=index, columns=["a", "b"])
        for i in range(4)
    }

    with pytest.raises(ConfigurationError, match="样本不足|少于"):
        orthogonalize_panels(panels, method="pca")


def test_rejects_single_factor():
    with pytest.raises(ConfigurationError, match="至少需要两个因子"):
        orthogonalize_panels({"only": _panels()["f_a"]}, method="pca")


def test_rejects_unknown_method():
    with pytest.raises(ConfigurationError, match="method"):
        orthogonalize_panels(_panels(), method="kernel_pca")


def test_ic_pca_requires_icir_values():
    with pytest.raises(ConfigurationError, match="icir_values"):
        orthogonalize_panels(_panels(), method="ic_pca")


def test_ic_pca_requires_icir_for_every_factor():
    with pytest.raises(ConfigurationError, match="缺少这些因子的 ICIR"):
        orthogonalize_panels(_panels(), method="ic_pca",
                             icir_values={"f_a": 0.3})


def test_rejects_component_count_beyond_available_factors():
    with pytest.raises(ConfigurationError, match="超过可用因子数"):
        orthogonalize_panels(
            _panels(), method="ic_pca",
            icir_values={"f_a": 0.3, "f_b": 0.2, "f_c": 0.02, "f_d": 0.25},
            icir_threshold=0.1, n_components=4)


def test_rejects_no_common_samples():
    left = _panels()["f_a"].iloc[:5]
    right = _panels(seed=9)["f_a"].iloc[:5]
    right.index = right.index + pd.Timedelta(days=365)

    with pytest.raises(ConfigurationError, match="公共"):
        orthogonalize_panels({"left": left, "right": right}, method="pca")
