from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.factors.mining.canonical import build_candidate
from quant.factors.relations.graph import FactorRelationGraph
from quant.factors.relations.metrics import (
    conditional_ic,
    conditional_rank_ic,
    incremental_rank_ic,
    mutual_information,
    pairwise_correlation,
)
from quant.factors.relations.service import FactorRelationService


def _panels(n_days: int = 40, n_assets: int = 6):
    rng = np.random.default_rng(7307)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="B")
    assets = [f"A{i}" for i in range(n_assets)]
    source_values = rng.normal(size=(n_days, n_assets))
    target_values = 0.8 * source_values + 0.4 * rng.normal(
        size=(n_days, n_assets)
    )
    returns_values = 0.6 * target_values + 0.5 * rng.normal(
        size=(n_days, n_assets)
    )
    source = pd.DataFrame(source_values, index=dates, columns=assets)
    target = pd.DataFrame(target_values, index=dates, columns=assets)
    returns = pd.DataFrame(returns_values, index=dates, columns=assets)
    return source, target, returns


def _candidates():
    source = build_candidate("ts_mean(close, 5)", source="manual")
    target = build_candidate("ts_rank(volume, 5)", source="manual")
    return source, target


def _service(graph: FactorRelationGraph, *, stability_blocks: int = 2):
    return FactorRelationService(
        graph,
        min_samples=12,
        min_assets=4,
        min_periods=4,
        stability_blocks=stability_blocks,
        mi_bins=4,
    )


def test_correlation_preserves_signed_effect_and_subperiod_stability():
    left = np.arange(30, dtype=float)
    right = 3.0 * left + 2.0

    result = pairwise_correlation(
        left,
        right,
        method="spearman",
        min_samples=10,
        stability_blocks=3,
    )

    assert result.effect_size == pytest.approx(1.0)
    assert result.p_value < 0.001
    assert result.sample_count == 30
    assert result.stability == pytest.approx((1.0, 1.0, 1.0))


def test_pairwise_metrics_reject_constant_and_insufficient_samples():
    with pytest.raises(ValueError, match="at least 10"):
        pairwise_correlation(np.arange(9), np.arange(9), min_samples=10)
    with pytest.raises(ValueError, match="non-constant|variation"):
        pairwise_correlation(
            np.ones(20), np.arange(20), min_samples=10,
        )
    with pytest.raises(ValueError, match="non-constant"):
        mutual_information(
            np.arange(20), np.ones(20), min_samples=10,
        )


def test_mutual_information_captures_nonlinear_redundancy():
    left = np.linspace(-2.0, 2.0, 60)
    right = left**2

    result = mutual_information(
        left,
        right,
        n_bins=6,
        min_samples=10,
        stability_blocks=2,
    )
    correlation = pairwise_correlation(left, right, min_samples=10)

    assert result.effect_size > 0.4
    assert result.p_value < 0.05
    assert abs(correlation.effect_size) < 0.1
    assert result.sample_count == 60
    assert len(result.stability) == 2


def test_mutual_information_ignores_unoccupied_tie_bins_for_significance():
    values = np.asarray([0.0] * 15 + [1.0] * 15)

    result = mutual_information(
        values,
        values.copy(),
        n_bins=4,
        min_samples=8,
        stability_blocks=1,
    )

    assert result.effect_size == pytest.approx(np.log(2.0))
    assert result.p_value < 0.001
    assert result.sample_count == 30


def test_conditional_and_incremental_ic_have_distinct_definitions():
    source, target, returns = _panels(n_days=12)

    conditional = conditional_rank_ic(
        source,
        target,
        returns,
        min_assets=4,
        min_periods=4,
        stability_blocks=2,
    )
    incremental = incremental_rank_ic(
        source,
        target,
        returns,
        min_assets=4,
        min_periods=4,
        stability_blocks=2,
    )
    expected_conditional = conditional_ic(
        target,
        returns,
        [source],
        min_assets=4,
        min_periods=4,
        stability_blocks=2,
    )
    expected_baseline = float(np.mean([
        source.loc[date].corr(returns.loc[date], method="spearman")
        for date in source.index
    ]))

    assert conditional.effect_size != pytest.approx(incremental.effect_size)
    assert conditional.effect_size == pytest.approx(expected_conditional.effect_size)
    assert incremental.metadata["baseline_ic"] == pytest.approx(expected_baseline)
    assert conditional.metadata["definition"] == "partial_cross_sectional_rank_ic"
    assert incremental.metadata["definition"] == "combined_rank_ic_increment"
    assert conditional.sample_count == incremental.sample_count == 12
    assert len(conditional.stability) == len(incremental.stability) == 2
    assert 0.0 <= conditional.p_value <= 1.0
    assert 0.0 <= incremental.p_value <= 1.0


def test_ic_metrics_fail_closed_without_enough_assets_or_periods():
    source, target, returns = _panels(n_days=5, n_assets=3)

    with pytest.raises(ValueError, match="periods"):
        conditional_rank_ic(source, target, returns, min_periods=6)
    with pytest.raises(ValueError, match="valid cross-sections"):
        incremental_rank_ic(
            source,
            target,
            returns,
            min_assets=4,
            min_periods=2,
        )


def test_ic_metrics_reject_too_few_valid_periods_after_filtering():
    source, target, returns = _panels(n_days=6, n_assets=4)
    target.iloc[3:] = 1.0

    with pytest.raises(ValueError, match="valid periods"):
        conditional_rank_ic(source, target, returns, min_periods=4)

    source, target, returns = _panels(n_days=6, n_assets=4)
    source.iloc[3:] = 1.0
    with pytest.raises(ValueError, match="min_periods"):
        incremental_rank_ic(source, target, returns, min_periods=4)


def test_service_builds_separate_oos_edges_and_ignores_in_sample_changes():
    source, target, returns = _panels()
    source_candidate, target_candidate = _candidates()
    graph = FactorRelationGraph("EVS-oos")
    changed_graph = FactorRelationGraph("EVS-oos")
    for current in (graph, changed_graph):
        current.register(source_candidate)
        current.register(target_candidate)

    edges = _service(graph).build_pair(
        source_candidate.ast_hash,
        target_candidate.ast_hash,
        source,
        target,
        returns,
        window=20,
        validation_ratio=0.25,
    )
    changed_source = source.copy()
    changed_target = target.copy()
    changed_source.iloc[:30] = 1_000_000.0
    changed_target.iloc[:30] = -1_000_000.0
    changed_edges = _service(changed_graph).build_pair(
        source_candidate.ast_hash,
        target_candidate.ast_hash,
        changed_source,
        changed_target,
        returns,
        window=20,
        validation_ratio=0.25,
    )

    assert [edge.to_dict() for edge in edges] == [
        edge.to_dict() for edge in changed_edges
    ]
    assert {(edge.relation_type, edge.method) for edge in edges} == {
        ("statistical", "spearman"),
        ("statistical", "mutual_information"),
        ("conditional", "conditional_rank_ic"),
        ("combination", "incremental_rank_ic"),
    }
    assert all(edge.window == 10 for edge in edges)
    assert all(edge.causal_claim is False for edge in edges)
    assert all(edge.metadata["sample"] == "out_of_sample" for edge in edges)
    assert all(
        edge.metadata["date_start"] == str(source.index[30].date())
        for edge in edges
    )
    assert all(len(edge.stability) == 2 for edge in edges)
    assert edges[0].sample_count == 60
    assert 4 <= edges[2].sample_count <= 10
    assert 4 <= edges[3].sample_count <= 10

    graph.apply_fdr()
    assert all(edge.fdr_q >= edge.p_value for edge in graph.edges)


def test_service_retains_regime_and_rejects_an_empty_regime():
    source, target, returns = _panels()
    source_candidate, target_candidate = _candidates()
    graph = FactorRelationGraph("EVS-regime")
    graph.register(source_candidate)
    graph.register(target_candidate)
    mask = pd.Series(False, index=source.index)
    mask.iloc[30:35] = True

    edges = _service(graph, stability_blocks=1).build_pair(
        source_candidate.ast_hash,
        target_candidate.ast_hash,
        source,
        target,
        returns,
        window=20,
        regime="high_vol",
        regime_mask=mask,
    )

    assert len(edges) == 4
    assert all(edge.regime == "high_vol" for edge in edges)
    assert all(edge.window == 5 for edge in edges)

    with pytest.raises(ValueError, match="regime has no OOS observations"):
        _service(FactorRelationGraph("EVS-empty")).build_pair(
            source_candidate.ast_hash,
            target_candidate.ast_hash,
            source,
            target,
            returns,
            regime_mask=pd.Series(False, index=source.index),
        )


def test_service_window_limits_the_tail_of_the_oos_regime():
    source, target, returns = _panels()
    source_candidate, target_candidate = _candidates()
    graph = FactorRelationGraph("EVS-window")
    graph.register(source_candidate)
    graph.register(target_candidate)
    service = FactorRelationService(
        graph,
        min_samples=12,
        min_assets=4,
        min_periods=3,
        stability_blocks=1,
        mi_bins=4,
    )

    edges = service.build_pair(
        source_candidate.ast_hash,
        target_candidate.ast_hash,
        source,
        target,
        returns,
        window=5,
    )

    assert len(edges) == 4
    assert all(edge.window == 5 for edge in edges)
    assert all(edge.metadata["requested_window"] == 5 for edge in edges)
    assert all(
        edge.metadata["date_start"] == str(source.index[35].date())
        for edge in edges
    )
