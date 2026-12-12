"""Contracts for pairwise factor correlation analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.services.factor_correlation import (
    CorrelationResult,
    compute_correlation_matrix,
    compute_stored_factor_correlation,
    summarize_crowding,
)


def _make_panel(rows: int = 30, cols: int = 10, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.normal(0, 1, (rows, cols)),
        index=pd.date_range("2024-01-01", periods=rows, freq="D"),
        columns=[f"s{i}" for i in range(cols)],
    )


def _store_generated_pair(tmp_path):
    from quant.data.factor_store import store_factor

    base = _make_panel(seed=42)
    noisy = base + 0.001
    store_factor("generated", "factor_a", base, root=tmp_path)
    store_factor("generated", "factor_b", noisy, root=tmp_path)


class TestCorrelationResult:
    def test_frozen(self):
        result = CorrelationResult(
            factor_names=[], matrix=[], high_correlation_pairs=[],
            max_abs_correlation=0.0,
        )
        with pytest.raises(AttributeError):
            result.max_abs_correlation = 1.0


class TestComputeCorrelationMatrix:
    def test_identical_factors(self):
        panel = _make_panel()
        result = compute_correlation_matrix({"a": panel, "b": panel})
        assert result.max_abs_correlation == 1.0
        assert len(result.high_correlation_pairs) == 1
        assert result.high_correlation_pairs[0]["correlation"] == 1.0

    def test_uncorrelated_factors(self):
        f1 = _make_panel(seed=42)
        f2 = _make_panel(seed=100)
        result = compute_correlation_matrix({"f1": f1, "f2": f2})
        assert abs(result.max_abs_correlation) < 0.5
        assert len(result.high_correlation_pairs) == 0

    def test_negatively_correlated(self):
        panel = _make_panel(seed=42)
        result = compute_correlation_matrix({"pos": panel, "neg": -panel})
        assert result.high_correlation_pairs[0]["correlation"] == pytest.approx(-1.0)

    def test_single_factor(self):
        result = compute_correlation_matrix({"only": _make_panel()})
        assert result.matrix == []
        assert result.high_correlation_pairs == []

    def test_empty(self):
        result = compute_correlation_matrix({})
        assert result.factor_names == []

    def test_matrix_is_symmetric(self):
        panels = {f"f{i}": _make_panel(seed=i) for i in range(5)}
        result = compute_correlation_matrix(panels)
        assert len(result.matrix) == 5
        for i in range(5):
            for j in range(5):
                assert result.matrix[i][j] == pytest.approx(result.matrix[j][i])

    def test_diagonal_is_one(self):
        panels = {f"f{i}": _make_panel(seed=i) for i in range(3)}
        result = compute_correlation_matrix(panels)
        for i in range(3):
            assert result.matrix[i][i] == 1.0

    def test_threshold_filtering(self):
        panel = _make_panel(seed=42)
        result = compute_correlation_matrix(
            {"a": panel, "b": panel}, threshold=0.99
        )
        # Identical factors have correlation 1.0, above 0.99 threshold
        assert len(result.high_correlation_pairs) == 1

        # But if threshold is higher than 1.0, no pairs should be flagged
        result2 = compute_correlation_matrix(
            {"a": panel, "b": panel}, threshold=1.1
        )
        assert len(result2.high_correlation_pairs) == 0

    def test_pearson_method(self):
        f1 = _make_panel(seed=42)
        f2 = _make_panel(seed=100)
        result = compute_correlation_matrix({"f1": f1, "f2": f2}, method="pearson")
        assert isinstance(result.max_abs_correlation, float)


class TestStoredFactorCorrelation:
    def test_loads_generated_panels_and_flags_redundancy(self, tmp_path):
        _store_generated_pair(tmp_path)

        result = compute_stored_factor_correlation(root=tmp_path)

        assert result["ok"] is True
        assert result["count"] == 2
        assert result["factor_names"] == ["factor_a", "factor_b"]
        assert result["max_abs_correlation"] > 0.99
        assert result["high_correlation_pairs"][0] == {
            "factor_1": "factor_a",
            "factor_2": "factor_b",
            "correlation": 1.0,
        }
        crowding = result["crowding"]
        assert crowding["level"] == "extreme"      # |corr| ≈ 1.0 → 最高档
        assert crowding["high_overlap_pairs"] == 1
        assert {row["factor"] for row in crowding["factors"]} == {
            "factor_a", "factor_b"}
        assert crowding["factors"][0]["max_abs_correlation"] > 0.99

    def test_empty_store_returns_empty_matrix(self, tmp_path):
        result = compute_stored_factor_correlation(root=tmp_path)

        assert result["ok"] is True
        assert result["count"] == 0
        assert result["matrix"] == []
        assert result["high_correlation_pairs"] == []


class TestCrowdingSummary:
    """拥挤度 / 重叠度：从相关性矩阵派生，回答「谁最冗余、整体是否拥挤」。"""

    def test_ranks_factors_by_peak_overlap(self):
        panel = _make_panel(seed=42)
        twin = panel + 0.001
        independent = _make_panel(seed=7)
        result = compute_correlation_matrix(
            {"base": panel, "twin": twin, "other": independent})

        crowding = summarize_crowding(result)

        assert crowding["level"] == "extreme"
        assert crowding["high_overlap_pairs"] >= 1
        rows = {row["factor"]: row for row in crowding["factors"]}
        assert rows["base"]["max_abs_correlation"] > 0.99
        assert rows["base"]["peer_count"] == 2
        assert rows["other"]["max_abs_correlation"] < 0.5
        assert crowding["factors"][0]["factor"] in ("base", "twin")

    def test_single_factor_has_no_crowding(self):
        result = compute_correlation_matrix({"only": _make_panel()})

        crowding = summarize_crowding(result)

        assert crowding["factors"] == []
        assert crowding["level"] == "low"
        assert crowding["high_overlap_pairs"] == 0

    def test_level_thresholds_match_crowding_config(self):
        for max_abs, expected in ((0.40, "low"), (0.50, "medium"),
                                  (0.70, "high"), (0.95, "extreme")):
            result = CorrelationResult(
                factor_names=["a", "b"],
                matrix=[[1.0, max_abs], [max_abs, 1.0]],
                high_correlation_pairs=[],
                max_abs_correlation=max_abs,
            )
            assert summarize_crowding(result)["level"] == expected
