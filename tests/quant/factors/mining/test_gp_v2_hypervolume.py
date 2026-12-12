"""gp_v2 的 Hypervolume 接线（A1）契约测试。

覆盖 compute_pareto_hypervolume 的目标方向归一、维度约束与失败降级，
以及 hv_convergence_patience 的 opt-in 早停行为与默认零开销。
"""
from __future__ import annotations

from quant.factors.mining.gp_v2.objectives import ObjectiveConfig
from quant.factors.mining.gp_v2.search.gp_v2_search import GPv2Config, GPv2Search


def _search(**cfg):
    return GPv2Search(GPv2Config(**cfg))


def _front(points):
    return [{"fitness": [float(v) for v in p]} for p in points]


def _two_objectives():
    return [
        ObjectiveConfig(name="ICIR", weight=1.0, objective_type="maximize"),
        ObjectiveConfig(name="Turnover", weight=1.0, objective_type="minimize"),
    ]


def _maximize_objectives(n):
    # create_fitness_objective 只认 ICIR/Stability/Decay/Turnover 四个名字，
    # 其中前三个方向是 maximize。
    names = ("ICIR", "Stability", "Decay")[:n]
    return [
        ObjectiveConfig(name=name, weight=1.0, objective_type="maximize")
        for name in names
    ]


class TestComputeParetoHypervolume:
    def test_none_without_front(self):
        assert _search().compute_pareto_hypervolume() is None

    def test_positive_for_two_maximize_objectives(self):
        s = _search(objective_configs=_maximize_objectives(2))
        s.pareto_front = _front([[1.0, 0.5], [0.5, 1.0]])
        hv = s.compute_pareto_hypervolume()
        assert hv is not None
        assert hv > 0.0

    def test_three_objectives_supported(self):
        s = _search(objective_configs=_maximize_objectives(3))
        s.pareto_front = _front([[1.0, 0.5, 0.5], [0.5, 1.0, 0.5], [0.5, 0.5, 1.0]])
        hv = s.compute_pareto_hypervolume()
        assert hv is not None
        assert hv > 0.0

    def test_four_objectives_use_exact_hso(self):
        # 默认即 4 目标。回归：这里曾因只实现 2/3 维精确算法而返回 None。
        s = _search()
        s.pareto_front = _front([[1.0, 1.0, 1.0, 0.1], [1.0, 1.0, 0.5, 0.2]])
        hv = s.compute_pareto_hypervolume()
        assert hv is not None
        assert hv > 0.0

    def test_beyond_exact_objectives_returns_none(self):
        # 超过 EXACT_MAX_OBJECTIVES 维只有蒙特卡洛近似，不给收敛判据用
        cfgs = [ObjectiveConfig(name="ICIR", weight=1.0) for _ in range(6)]
        s = _search(objective_configs=cfgs)
        s.pareto_front = _front([[1.0] * 6])
        assert s.compute_pareto_hypervolume() is None

    def test_minimize_objective_direction_is_respected(self):
        s = _search(objective_configs=_two_objectives())
        s.pareto_front = _front([[1.0, 0.1], [0.5, 0.2]])
        hv_low_turnover = s.compute_pareto_hypervolume()
        s.pareto_front = _front([[1.0, 0.9], [0.5, 0.95]])
        hv_high_turnover = s.compute_pareto_hypervolume()
        assert hv_low_turnover > hv_high_turnover

    def test_better_front_has_larger_hypervolume(self):
        weak = _search(objective_configs=_maximize_objectives(2))
        weak.pareto_front = _front([[1.0, 0.0], [0.0, 1.0]])
        strong = _search(objective_configs=_maximize_objectives(2))
        strong.pareto_front = _front([[2.0, 0.0], [0.0, 2.0]])
        assert strong.compute_pareto_hypervolume() > weak.compute_pareto_hypervolume()

    def test_malformed_fitness_returns_none(self):
        s = _search()
        s.pareto_front = [{"fitness": [1.0, "bad", 0.0, 0.0]}]
        assert s.compute_pareto_hypervolume() is None

    def test_missing_fitness_key_returns_none(self):
        s = _search()
        s.pareto_front = [{"icir": 1.0}]
        assert s.compute_pareto_hypervolume() is None


class TestHypervolumeConvergence:
    def test_disabled_by_default(self):
        assert GPv2Config().hv_convergence_patience == 0

    def test_disabled_path_never_computes_hypervolume(self, monkeypatch):
        s = _search()
        s.pareto_front = _front([[1.0, 1.0, 1.0, 0.5]])

        def _forbidden():
            raise AssertionError("默认关闭时不应触发 HV 计算")

        monkeypatch.setattr(s, "compute_pareto_hypervolume", _forbidden)
        assert s._should_stop() is False
        assert s.stop_reason is None

    def test_stagnation_triggers_stop(self):
        s = _search(hv_convergence_patience=2, objective_configs=_two_objectives())
        s.pareto_front = _front([[1.0, 0.1], [0.5, 0.2]])
        s._hv_best = 1e9                   # 视为永远不会再改善
        assert s._should_stop() is False   # 第 1 代
        assert s._should_stop() is True    # 第 2 代达到阈值
        assert s.stop_reason == "hypervolume_convergence"

    def test_improvement_resets_stagnation(self):
        s = _search(hv_convergence_patience=3, objective_configs=_two_objectives())
        s.pareto_front = _front([[1.0, 0.1], [0.5, 0.2]])
        assert s._should_stop() is False
        assert s._hv_stagnation == 0
        assert s._hv_best > 0.0

    def test_unsupported_objective_count_never_stops(self):
        s = _search(hv_convergence_patience=1)   # 默认 4 目标
        s.pareto_front = _front([[1.0, 1.0, 1.0, 0.5]])
        assert s._should_stop() is False
        assert s.stop_reason is None

    def test_improvement_threshold_is_relative_not_absolute(self):
        # 单点前沿的 HV 约为 (1e-6)^4 = 1e-24，若用绝对阈值 1e-4 判定，
        # 首次就会被误判为「无改善」并立刻早停。
        cfgs = [ObjectiveConfig(name="ICIR", weight=1.0) for _ in range(4)]
        s = _search(hv_convergence_patience=5, objective_configs=cfgs)
        s.pareto_front = _front([[1.0, 1.0, 1.0, 1.0]])
        assert s._should_stop() is False
        assert s._hv_stagnation == 0
        assert s._hv_best > 0.0
