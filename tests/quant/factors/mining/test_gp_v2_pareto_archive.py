"""GPv2Search 与 ParetoArchive 的接线契约（A1 收尾）。

归档是 opt-in：默认不创建归档对象，行为与历史版本一致；开启后提供跨代累积
与 checkpoint 续跑。
"""
from __future__ import annotations

import pytest

from quant.factors.mining.gp_v2.initialization.heuristic_seeding import ExpressionTree
from quant.factors.mining.gp_v2.search.gp_v2_search import GPv2Config, GPv2Search


def _search(**cfg):
    return GPv2Search(GPv2Config(**cfg))


def _front(points, generation=0):
    return [
        {"expression": "e%d" % i, "fitness": [float(v) for v in p],
         "generation": generation}
        for i, p in enumerate(points)
    ]


def _with_population(search, generation=0):
    search.population = [ExpressionTree.from_lisp("close")]
    search.fitness_values = [[1.0, 1.0]]
    search.generation = generation
    return search


class TestArchiveDisabledByDefault:
    def test_no_archive_object(self):
        assert _search().pareto_archive is None

    def test_config_default(self):
        assert GPv2Config().use_pareto_archive is False

    def test_update_is_noop_when_disabled(self):
        s = _search()
        s.pareto_front = _front([[1.0, 2.0]])
        s._update_pareto_archive()          # 不应抛错
        assert s.pareto_archive is None

    def test_archived_front_falls_back_to_current(self):
        s = _search()
        s.pareto_front = _front([[1.0, 2.0]])
        assert s.get_archived_pareto_front() == s.get_pareto_front()


class TestArchiveAccumulation:
    def test_first_generation_is_recorded(self):
        s = _search(use_pareto_archive=True)
        s.pareto_front = _front([[1.0, 2.0]])
        s._update_pareto_archive()
        assert len(s.pareto_archive) == 1

    def test_non_dominated_generations_accumulate(self):
        s = _search(use_pareto_archive=True)
        s.pareto_front = _front([[1.0, 2.0]], generation=0)
        s._update_pareto_archive()
        s.pareto_front = _front([[2.0, 1.0]], generation=1)
        s._update_pareto_archive()
        assert len(s.get_archived_pareto_front()) == 2

    def test_dominating_generation_replaces_older(self):
        s = _search(use_pareto_archive=True)
        s.pareto_front = _front([[1.0, 1.0]])
        s._update_pareto_archive()
        s.pareto_front = _front([[3.0, 3.0]])
        s._update_pareto_archive()
        archived = s.get_archived_pareto_front()
        assert len(archived) == 1
        assert archived[0]["fitness"] == [3.0, 3.0]

    def test_empty_front_is_ignored(self):
        s = _search(use_pareto_archive=True)
        s.pareto_front = []
        s._update_pareto_archive()
        assert len(s.pareto_archive) == 0

    def test_malformed_fitness_does_not_crash(self):
        s = _search(use_pareto_archive=True)
        s.pareto_front = [{"fitness": [1.0, "bad"], "expression": "x"}]
        s._update_pareto_archive()          # 异常被吞掉
        assert len(s.pareto_archive) == 0

    def test_generation_is_preserved(self):
        s = _search(use_pareto_archive=True)
        s.pareto_front = _front([[1.0, 2.0]], generation=7)
        s._update_pareto_archive()
        assert s.get_archived_pareto_front()[0]["generation"] == 7


class TestObjectiveDirectionNormalization:
    def test_minimize_objective_is_negated_before_archiving(self):
        # 默认 4 目标里 Turnover 是 minimize，归档内部只认「越大越好」，
        # 因此必须先取负，否则支配关系整体反向。
        s = _search(use_pareto_archive=True)
        s.pareto_front = _front([[1.0, 1.0, 1.0, 0.1]])
        s._update_pareto_archive()
        stored = s.pareto_archive.archive[0].fitness
        assert stored[3] == pytest.approx(-0.1)
        assert stored[0] == pytest.approx(1.0)

    def test_read_back_restores_original_direction(self):
        s = _search(use_pareto_archive=True)
        s.pareto_front = _front([[1.0, 1.0, 1.0, 0.1]])
        s._update_pareto_archive()
        assert s.get_archived_pareto_front()[0]["fitness"] == [1.0, 1.0, 1.0, 0.1]

    def test_lower_turnover_dominates_inside_the_archive(self):
        # 只有 Turnover 不同：更低的 Turnover 更优，应当驱逐前一个
        s = _search(use_pareto_archive=True)
        s.pareto_front = _front([[1.0, 1.0, 1.0, 0.5]])
        s._update_pareto_archive()
        s.pareto_front = _front([[1.0, 1.0, 1.0, 0.1]])
        s._update_pareto_archive()
        archived = s.get_archived_pareto_front()
        assert len(archived) == 1
        assert archived[0]["fitness"][3] == pytest.approx(0.1)


class TestCheckpointRoundtrip:
    def test_archive_file_is_written(self, tmp_path):
        ckpt = tmp_path / "ckpt.json"
        s = _with_population(_search(use_pareto_archive=True,
                                     checkpoint_path=str(ckpt)))
        s.pareto_front = _front([[1.0, 2.0]])
        s._update_pareto_archive()
        s._save_checkpoint()
        assert ckpt.exists()
        assert (tmp_path / "ckpt.json.archive.json").exists()

    def test_archive_survives_reload(self, tmp_path):
        ckpt = tmp_path / "ckpt.json"
        s = _with_population(_search(use_pareto_archive=True,
                                     checkpoint_path=str(ckpt)))
        s.pareto_front = _front([[1.0, 2.0]])
        s._update_pareto_archive()
        s._save_checkpoint()

        t = _search(use_pareto_archive=True, checkpoint_path=str(ckpt))
        assert t._load_checkpoint() is True
        assert len(t.pareto_archive) == 1
        assert t.get_archived_pareto_front()[0]["fitness"] == [1.0, 2.0]

    def test_missing_archive_file_degrades_gracefully(self, tmp_path):
        ckpt = tmp_path / "ckpt.json"
        s = _with_population(_search(use_pareto_archive=True,
                                     checkpoint_path=str(ckpt)))
        s.pareto_front = _front([[1.0, 2.0]])
        s._update_pareto_archive()
        s._save_checkpoint()
        (tmp_path / "ckpt.json.archive.json").unlink()

        t = _search(use_pareto_archive=True, checkpoint_path=str(ckpt))
        assert t._load_checkpoint() is True     # 主 checkpoint 仍然可用
        assert len(t.pareto_archive) == 0

    def test_disabled_archive_writes_no_extra_file(self, tmp_path):
        ckpt = tmp_path / "ckpt.json"
        s = _with_population(_search(checkpoint_path=str(ckpt)))
        s._save_checkpoint()
        assert ckpt.exists()
        assert not (tmp_path / "ckpt.json.archive.json").exists()
