"""gp_v2 Pareto 归档的 Hypervolume 正确性测试。

重点回归历史上的 _hv_3d 缺陷：三点案例的精确 HV 应为 4.0，旧实现只给 2.0。
"""
from __future__ import annotations

import numpy as np
import pytest

from quant.factors.mining.gp_v2.core.pareto_archive import HypervolumeCalculator


class TestExactHypervolume:
    def test_2d_known_analytic_value(self):
        c = HypervolumeCalculator(np.array([2.0, 2.0]))
        got = c.compute_exact(np.array([[0.0, 1.0], [1.0, 0.0]]))
        assert got == pytest.approx(3.0)

    def test_3d_known_analytic_value(self):
        # 容斥：3 个柱体各 2，两两交集各 1，三重交集 1 -> 2+2+2-1-1-1+1 = 4
        c = HypervolumeCalculator(np.array([2.0, 2.0, 2.0]))
        pts = np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
        assert c.compute_exact(pts) == pytest.approx(4.0)

    @pytest.mark.parametrize("dim", [2, 3, 4, 5])
    def test_single_point_equals_box_volume(self, dim):
        c = HypervolumeCalculator(np.full(dim, 3.0))
        assert c.compute_exact(np.full((1, dim), 1.0)) == pytest.approx(2.0 ** dim)

    def test_dominated_point_does_not_change_volume(self):
        c = HypervolumeCalculator(np.array([2.0, 2.0, 2.0]))
        base = np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
        dominated = np.array([[1.5, 1.5, 1.5]])
        assert c.compute_exact(np.vstack([base, dominated])) == pytest.approx(4.0)

    def test_point_outside_reference_is_ignored(self):
        c = HypervolumeCalculator(np.array([2.0, 2.0]))
        pts = np.array([[0.0, 1.0], [1.0, 0.0], [5.0, 5.0]])
        assert c.compute_exact(pts) == pytest.approx(3.0)

    def test_larger_reference_point_increases_volume(self):
        pts = np.array([[0.5, 0.5], [0.5, 0.5]])
        small = HypervolumeCalculator(np.array([2.0, 2.0])).compute_exact(pts)
        large = HypervolumeCalculator(np.array([3.0, 3.0])).compute_exact(pts)
        assert large > small

    def test_empty_and_all_outside_give_zero(self):
        c = HypervolumeCalculator(np.array([2.0, 2.0]))
        assert c.compute_exact(np.zeros((0, 2))) == 0.0
        assert c.compute_exact(np.array([[9.0, 9.0]])) == 0.0

    def test_four_dimensions_are_exact_not_sampled(self):
        c = HypervolumeCalculator(np.full(4, 3.0))
        assert c.compute_exact(np.full((1, 4), 1.0)) == pytest.approx(16.0)


class TestHighDimensionalFallback:
    def test_exact_dimension_cutoff_is_five(self):
        assert HypervolumeCalculator.EXACT_MAX_OBJECTIVES == 5

    def test_monte_carlo_single_point_is_exact(self):
        c = HypervolumeCalculator(np.full(6, 4.0))
        assert c.compute_exact(np.full((1, 6), 1.0)) == pytest.approx(3.0 ** 6, rel=1e-6)

    def test_monte_carlo_is_reproducible(self):
        rng = np.random.default_rng(1)
        c = HypervolumeCalculator(np.full(7, 4.0))
        pts = rng.uniform(0, 3, size=(40, 7))
        assert c.compute_exact(pts) == c.compute_exact(pts)
