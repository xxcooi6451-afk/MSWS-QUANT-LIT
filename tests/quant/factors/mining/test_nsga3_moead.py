"""NSGA-III / MOEA/D 的可用性契约。

这两个类此前从未被实例化过：构造函数用了 ObjectiveConfig 不存在的
direction 字段，一调用即 TypeError；NSGA3 的非支配排序还会在末尾越界，
并因 return fronts[:-1] 丢掉唯一的前沿。
"""
from __future__ import annotations

import numpy as np

from quant.factors.mining.gp_v2.search.moead import MOEAD, MOEADConfig
from quant.factors.mining.gp_v2.search.nsga3 import NSGA3, NSGA3Config


def _nsga3(n_objectives=4):
    return NSGA3(NSGA3Config(n_objectives=n_objectives))


class TestNSGA3:
    def test_best_point_maps_to_origin(self):
        # 前 3 维是 maximize、第 4 维（Turnover）是 minimize
        best = np.array([3.0, 3.0, 3.0, 0.0])
        worst = np.array([0.0, 0.0, 0.0, 3.0])
        norm = _nsga3().normalized_front([best, worst], [[0, 1]])
        np.testing.assert_allclose(norm[0], 0.0)
        np.testing.assert_allclose(norm[1], 1.0)

    def test_minimize_dimension_is_oriented(self):
        low_turnover = np.array([1.0, 1.0, 1.0, 0.1])
        high_turnover = np.array([1.0, 1.0, 1.0, 0.9])
        norm = _nsga3().normalized_front([low_turnover, high_turnover], [[0, 1]])
        assert norm[0][3] < norm[1][3]

    def test_empty_front(self):
        assert _nsga3().normalized_front([], []).size == 0

    def test_constructs_without_error(self):
        assert _nsga3().n_ref_points > 0

    def test_objective_directions_include_minimize(self):
        assert [o.direction for o in _nsga3().objectives] == [
            "maximize", "maximize", "maximize", "minimize"]

    def test_empty_population(self):
        assert _nsga3().fast_non_dominated_sort([], []) == []

    def test_single_front_is_not_dropped(self):
        # 回归：原实现 return fronts[:-1] 会把唯一的前沿整个丢掉
        fronts = _nsga3().fast_non_dominated_sort(
            [0], [np.array([1.0, 1.0, 1.0, 0.1])])
        assert fronts == [[0]]

    def test_returns_without_index_error(self):
        # 回归：原实现 `while fronts[i]` 在没有后续前沿时越界
        fits = [np.array([3.0, 3.0, 3.0, 0.1]), np.array([1.0, 1.0, 1.0, 0.5])]
        assert _nsga3().fast_non_dominated_sort([0, 1], fits)

    def test_mutually_non_dominated_pair_shares_a_front(self):
        fits = [np.array([1.0, 1.0, 1.0, 0.1]), np.array([2.0, 2.0, 2.0, 0.2])]
        fronts = _nsga3().fast_non_dominated_sort([0, 1], fits)
        assert fronts and sorted(fronts[0]) == [0, 1]

    def test_minimize_dimension_drives_dominance(self):
        n3 = _nsga3()
        good = np.array([1.0, 1.0, 1.0, 0.1])
        bad = np.array([1.0, 1.0, 1.0, 0.9])
        assert n3._dominates(good, bad) is True
        assert n3._dominates(bad, good) is False

    def test_fronts_are_ordered(self):
        fits = [
            np.array([3.0, 3.0, 3.0, 0.1]),
            np.array([1.0, 1.0, 1.0, 0.5]),
            np.array([0.0, 0.0, 0.0, 0.9]),
        ]
        fronts = _nsga3().fast_non_dominated_sort([0, 1, 2], fits)
        assert len(fronts) == 3
        assert fronts[0] == [0]


class TestMOEAD:
    def test_constructs_without_error(self):
        assert MOEAD(MOEADConfig(n_objectives=4)).n_weights > 0

    def test_objective_directions_include_minimize(self):
        m = MOEAD(MOEADConfig(n_objectives=4))
        assert m.objectives[-1].direction == "minimize"

    def test_ideal_point_becomes_finite(self):
        m = MOEAD(MOEADConfig(n_objectives=4))
        m.upd_ideal([np.array([1.0, 2.0, 3.0, 0.5])])
        assert np.all(np.isfinite(m.ideal_point))

    def test_decomposition_variants_are_finite(self):
        m = MOEAD(MOEADConfig(n_objectives=4))
        f = np.array([1.0, 1.0, 1.0, 0.5])
        w = m.weights[0]
        for name in ("tchebycheff", "weighted_sum", "pbi"):
            m.config.decomposition = name
            assert np.isfinite(m._dec(f, w))

    def test_neighbors_have_expected_width(self):
        cfg = MOEADConfig(n_objectives=4)
        m = MOEAD(cfg)
        assert len(m.neighbors) == m.n_weights
        assert all(len(nb) == cfg.neighborhood_size for nb in m.neighbors)
