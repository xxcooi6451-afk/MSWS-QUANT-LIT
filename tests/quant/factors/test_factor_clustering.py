"""Regression tests for factor clustering / deduplication."""
import numpy as np
import pytest

from quant.factors.mining.gp_v2.orthogonalization.clustering import (
    ClusteringConfig,
    ClusteringMethod,
    FactorClusterer,
    correlation_clustering,
    hierarchical_clustering,
    remove_redundant_factors,
    select_representative_factors,
)


@pytest.fixture()
def correlated_factors():
    rng = np.random.default_rng(3)
    T, N = 200, 12
    base = rng.normal(0, 1, (T, 4))
    fm = np.zeros((T, N))
    for j in range(N):
        fm[:, j] = base[:, j % 4] + 0.15 * rng.normal(0, 1, T)
    return fm


def test_hierarchical_clustering_runs(correlated_factors):
    corr = np.corrcoef(correlated_factors, rowvar=False)
    labels = hierarchical_clustering(corr, threshold=0.5)
    assert len(labels) == correlated_factors.shape[1]
    assert len(set(labels)) == 4


def test_hierarchical_clustering_symmetric_distance(correlated_factors):
    # Regression: floating point asymmetry must not break squareform.
    corr = np.corrcoef(correlated_factors, rowvar=False)
    labels = hierarchical_clustering(corr, n_clusters=4)
    assert len(labels) == correlated_factors.shape[1]


def test_correlation_clustering(correlated_factors):
    corr = np.corrcoef(correlated_factors, rowvar=False)
    labels = correlation_clustering(corr, threshold=0.5)
    assert len(labels) == correlated_factors.shape[1]
    assert len(set(labels)) == 4


def test_factor_clusterer_get_result(correlated_factors):
    cfg = ClusteringConfig(method=ClusteringMethod.HIERARCHICAL, threshold=0.5)
    clusterer = FactorClusterer(cfg).fit(correlated_factors)
    result = clusterer.get_result()
    assert result.n_clusters == 4
    assert len(result.labels) == correlated_factors.shape[1]


def test_select_representative_greedy(correlated_factors):
    _, rep_idx = select_representative_factors(correlated_factors, method="greedy")
    assert isinstance(rep_idx, list)
    assert len(rep_idx) >= 1


def test_select_representative_clustering(correlated_factors):
    _, rep_idx = select_representative_factors(correlated_factors, n_representatives=4)
    assert len(rep_idx) == 4


def test_remove_redundant_factors(correlated_factors):
    kept, kept_idx = remove_redundant_factors(correlated_factors, threshold=0.5)
    n_total = correlated_factors.shape[1]
    # Highly correlated synthetic factors should dedup well below N.
    assert len(kept_idx) < n_total
