"""PCA 与 IC-PCA 正交化回归测试（锁定此前的字段缺失与参数名不匹配两处缺陷）。"""
from __future__ import annotations

import numpy as np

from quant.factors.mining.gp_v2.orthogonalization.pca import (
    ICWeightedPCA,
    ic_pca_orthogonalize,
    pca_orthogonalize,
    reconstruct_factors,
)


def _data(n_samples: int = 120, n_features: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n_samples, n_features))


def test_pca_result_exposes_mean_and_n_components():
    factor_matrix = _data()
    orthogonal, result = pca_orthogonalize(factor_matrix, n_components=3)

    assert orthogonal.shape == (120, 3)
    assert result.mean.shape == (6,)
    assert result.n_components == 3


def test_pca_output_components_are_decorrelated():
    orthogonal, _ = pca_orthogonalize(_data(), n_components=3)
    corr = np.corrcoef(orthogonal, rowvar=False)
    off_diagonal = corr - np.eye(3)
    assert np.abs(off_diagonal).max() < 1e-8


def test_ic_pca_orthogonalize_accepts_icir_values():
    """回归：此前会抛 TypeError（icir_values vs ic_weights）。"""
    factor_matrix = _data()
    icir = np.array([0.5, -0.3, 0.02, 0.4, 0.0, -0.1])

    orthogonal, result = ic_pca_orthogonalize(
        factor_matrix, icir, n_components=3)

    assert orthogonal.shape == (120, 3)
    assert result.n_components == 3


def test_ic_pca_threshold_filters_columns_before_fitting():
    factor_matrix = _data()
    icir = np.array([0.5, -0.3, 0.02, 0.4, 0.0, -0.1])

    pca = ICWeightedPCA(icir_threshold=0.25, n_components=2)
    pca.fit(factor_matrix, icir_values=icir)

    assert int(pca.mask_.sum()) == 3
    assert pca._scaler.n_features_in_ == 3


def test_ic_pca_transform_accepts_both_widths():
    """原矩阵宽度与过滤后宽度都必须可用（掩码自动套用）。"""
    factor_matrix = _data()
    icir = np.array([0.5, -0.3, 0.02, 0.4, 0.0, -0.1])
    pca = ICWeightedPCA(icir_threshold=0.25, n_components=2)
    pca.fit(factor_matrix, icir_values=icir)

    from_full = pca.transform(factor_matrix)
    from_filtered = pca.transform(factor_matrix[:, pca.mask_])

    assert from_full.shape == (120, 2)
    np.testing.assert_allclose(from_full, from_filtered)


def test_ic_pca_fit_transform_with_threshold():
    factor_matrix = _data()
    icir = np.array([0.5, -0.3, 0.02, 0.4, 0.0, -0.1])
    pca = ICWeightedPCA(icir_threshold=0.25, n_components=2)

    out = pca.fit_transform(factor_matrix, icir_values=icir)

    assert out.shape == (120, 2)


def test_reconstruct_factors_round_trip_shape():
    factor_matrix = _data()
    icir = np.array([0.5, -0.3, 0.02, 0.4, 0.0, -0.1])
    _, result = ic_pca_orthogonalize(factor_matrix, icir, n_components=3)

    restored = reconstruct_factors(result, n_components=3)

    assert restored.shape[1] == 6
