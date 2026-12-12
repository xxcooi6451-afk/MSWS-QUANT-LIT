"""ParetoArchive 归档与持久化测试（此前零外部引用、零覆盖）。

回归两个致命缺陷：
- add() 第二次调用必崩（_deduplicate 把 ndarray 传给期望个体的 is_equal）
- load() 必崩（crowding_distance 引用了尚未赋值的 ind）
"""
from __future__ import annotations

import numpy as np
import pytest

from quant.factors.mining.gp_v2.core.pareto_archive import (
    ArchiveConfig,
    ArchivedIndividual,
    ParetoArchive,
    create_pareto_archive,
)


def _ind(name, *fitness):
    return ArchivedIndividual(expr=name, fitness=np.array(fitness, dtype=float))


class TestAddAndDominance:
    def test_first_individual_is_kept(self):
        a = create_pareto_archive()
        assert a.add(_ind("x1", 1.0, 2.0)) is True
        assert len(a) == 1

    def test_second_non_dominated_individual_is_kept(self):
        # 回归：第二次 add 曾直接 AttributeError
        a = create_pareto_archive()
        a.add(_ind("x1", 1.0, 2.0))
        assert a.add(_ind("x2", 2.0, 1.0)) is True
        assert len(a) == 2

    def test_dominated_individual_is_rejected(self):
        a = create_pareto_archive()
        a.add(_ind("x1", 2.0, 2.0))
        assert a.add(_ind("x2", 1.0, 1.0)) is False
        assert len(a) == 1

    def test_dominating_individual_evicts_existing(self):
        a = create_pareto_archive()
        a.add(_ind("x1", 1.0, 1.0))
        assert a.add(_ind("x2", 2.0, 2.0)) is True
        assert [i.expr for i in a.archive] == ["x2"]

    def test_duplicate_is_rejected(self):
        a = create_pareto_archive()
        a.add(_ind("x1", 1.0, 2.0))
        assert a.add(_ind("x2", 1.0, 2.0)) is False
        assert len(a) == 1

    def test_deduplication_can_be_disabled(self):
        a = ParetoArchive(ArchiveConfig(deduplicate=False))
        a.add(_ind("x1", 1.0, 2.0))
        assert a.add(_ind("x2", 1.0, 2.0)) is True
        assert len(a) == 2

    def test_shape_mismatch_is_rejected_not_crashed(self):
        # 归档必须同维；混入不同维度应被拒绝，而不是广播报错
        a = create_pareto_archive()
        a.add(_ind("x1", 1.0, 2.0))
        assert a.add(_ind("x2", 1.0, 2.0, 3.0)) is False
        assert len(a) == 1

    def test_empty_archive_is_falsy(self):
        a = create_pareto_archive()
        assert len(a) == 0
        assert not a
        assert a.get_pareto_front() == []


class TestHypervolumeTracking:
    def test_hv_history_grows_with_archive(self):
        a = create_pareto_archive()
        a.add(_ind("x1", 1.0, 1.0))
        a.add(_ind("x2", 2.0, 3.0))
        assert len(a.hv_history) == 2
        assert all(h > 0 for h in a.hv_history)

    def test_hv_increases_when_front_improves(self):
        a = create_pareto_archive()
        a.add(_ind("x1", 2.0, 2.0))
        before = a.hv_history[-1]
        a.add(_ind("x2", 3.0, 3.0))
        assert a.hv_history[-1] > before

    def test_ref_point_sits_beyond_the_worst_point(self):
        a = create_pareto_archive()
        a.add(_ind("x1", 1.0, 2.0))
        # 归档按最大化语义，取负后的最差点是 (-1, -2)；参考点必须更大才更差
        assert a._ref_point is not None
        assert np.all(a._ref_point > np.array([-1.0, -2.0]) - 1e-9)


class TestPersistence:
    def test_roundtrip_preserves_archive(self, tmp_path):
        a = create_pareto_archive(max_size=10)
        a.add(_ind("x1", 1.0, 2.0))
        a.add(_ind("x2", 2.0, 1.0))
        path = tmp_path / "arch.json"
        a.save(str(path))

        b = create_pareto_archive()
        b.load(str(path))          # 回归：这里曾 NameError
        assert len(b) == len(a)
        assert [i.expr for i in b.archive] == [i.expr for i in a.archive]
        assert b.hv_history == a.hv_history
        np.testing.assert_allclose(b.archive[0].fitness, a.archive[0].fitness)

    def test_roundtrip_preserves_crowding_distance(self, tmp_path):
        a = create_pareto_archive()
        ind = _ind("x1", 1.0, 2.0)
        ind.crowding_distance = 0.75
        a.add(ind)
        path = tmp_path / "arch.json"
        a.save(str(path))
        b = create_pareto_archive()
        b.load(str(path))
        assert b.archive[0].crowding_distance == pytest.approx(0.75)

    def test_loaded_archive_can_keep_recording(self, tmp_path):
        a = create_pareto_archive()
        for i in range(3):
            a.add(_ind("x%d" % i, float(i), float(3 - i)))
        path = tmp_path / "arch.json"
        a.save(str(path))
        b = create_pareto_archive()
        b.load(str(path))
        b.add(_ind("new", 9.0, 9.0))
        assert b.hv_history[-1] > 0

    def test_save_creates_parent_directory(self, tmp_path):
        a = create_pareto_archive()
        a.add(_ind("x1", 1.0, 1.0))
        path = tmp_path / "nested" / "deep" / "arch.json"
        a.save(str(path))
        assert path.exists()


class TestUpdateAndStats:
    def test_truncation_keeps_the_extreme_points(self):
        # 回归：截断曾按拥挤度升序保留，等于删掉边界点、留下最拥挤的个体
        a = create_pareto_archive(max_size=2)
        a.add(_ind("lo", 1.0, 5.0))
        a.add(_ind("mid", 3.0, 3.0))
        a.add(_ind("hi", 5.0, 1.0))       # 触发容量截断
        assert {i.expr for i in a.archive} == {"lo", "hi"}

    def test_truncation_respects_max_size(self):
        a = create_pareto_archive(max_size=3)
        for i in range(8):
            a.add(_ind("p%d" % i, float(i), float(8 - i)))
        assert len(a) == 3

    def test_crowding_distance_is_recorded(self):
        a = create_pareto_archive(max_size=2)
        a.add(_ind("lo", 1.0, 5.0))
        a.add(_ind("mid", 3.0, 3.0))
        a.add(_ind("hi", 5.0, 1.0))
        # 边界点拥挤度为 inf，中间点有限
        by_name = {i.expr: i.crowding_distance for i in a.archive}
        assert by_name["lo"] == float("inf") or by_name["hi"] == float("inf")

    def test_update_records_generation_and_counts(self):
        a = create_pareto_archive()
        stats = a.update([_ind("x1", 1.0, 2.0), _ind("x2", 2.0, 1.0)])
        assert stats["generation"] == 1
        assert stats["added"] == 2
        assert stats["archive_size"] == 2

    def test_get_stats_reports_shape(self):
        a = create_pareto_archive()
        # 归档按「越大越好」判定支配：x3(0.5,0.5) 被 x1/x2 支配，会被拒绝
        a.update([_ind("x1", 1.0, 2.0), _ind("x2", 2.0, 1.0), _ind("x3", 0.5, 0.5)])
        st = a.get_stats()
        assert st["size"] == 2
        assert st["objectives"] == 2
        assert st["fronts"] >= 1
        assert len(st["fitness_range"]["max"]) == 2

    def test_empty_stats(self):
        assert create_pareto_archive().get_stats()["size"] == 0


class TestConvergence:
    def test_insufficient_history(self):
        a = create_pareto_archive()
        converged, msg = a.check_convergence(no_improvement_gens=5)
        assert converged is False
        assert "历史不足" in msg

    def test_detects_plateau(self):
        a = create_pareto_archive()
        a.hv_history = [1.0] * 6
        converged, msg = a.check_convergence(hv_threshold=1e-4, no_improvement_gens=5)
        assert converged is True

    def test_reports_not_converged_while_improving(self):
        a = create_pareto_archive()
        a.hv_history = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        converged, msg = a.check_convergence(hv_threshold=1e-4, no_improvement_gens=5)
        assert converged is False
