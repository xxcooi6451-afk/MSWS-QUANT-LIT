"""Tests for the factor grading/sensitivity -> strategy blueprint bridge."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from quant.selection import (
    FactorCandidate,
    FactorPolicyConfig,
    blueprint_from_results,
    build_strategy_blueprint,
    grade_name,
    grade_rank,
)


class _GradeEnum:
    """模拟 FactorGrade 枚举成员（带 .value）。"""

    def __init__(self, value: str):
        self.value = value


def _grade(name, grade, icir, *, cv_icir=0.3, overfit=0.1, score=80.0, reasons=()):
    return SimpleNamespace(
        factor_name=name, grade=_GradeEnum(grade), icir=icir, cv_icir=cv_icir,
        overfitting_prob=overfit, composite_score=score, reasons=list(reasons),
    )


def _stability(name, *, sensitivity=0.1, half_life=10.0, score=90.0, warnings=()):
    return SimpleNamespace(
        factor_name=name,
        param_sensitivity=[SimpleNamespace(sensitivity_score=sensitivity)],
        ic_stability=SimpleNamespace(ic_half_life=half_life),
        overall_stability_score=score,
        warnings=list(warnings),
    )


class TestGradeRanking:
    def test_rank_order(self):
        assert grade_rank("STRONG") > grade_rank("VALID") > grade_rank("MARGINAL")
        assert grade_rank("MARGINAL") > grade_rank("USELESS")

    def test_unknown_grade_is_useless(self):
        assert grade_rank("WHATEVER") == grade_rank("USELESS")

    def test_grade_name_roundtrip(self):
        assert grade_name(grade_rank("VALID")) == "VALID"


class TestFromResults:
    def test_extracts_grade_and_sensitivity(self):
        cand = FactorCandidate.from_results(
            _grade("mom_20", "VALID", 0.4),
            _stability("mom_20", sensitivity=0.25, half_life=15.0),
        )
        assert cand.name == "mom_20"
        assert cand.grade == "VALID"
        assert cand.icir == 0.4
        assert cand.sensitivity == 0.25
        assert cand.ic_half_life == 15.0

    def test_without_stability_defaults_to_zero_sensitivity(self):
        cand = FactorCandidate.from_results(_grade("x", "STRONG", 0.6))
        assert cand.sensitivity == 0.0
        assert cand.ic_half_life == 0.0


class TestGating:
    def test_marginal_below_threshold_is_excluded(self):
        bp = build_strategy_blueprint([
            FactorCandidate("weak", grade="MARGINAL", icir=0.5),
        ])
        assert bp.factor_ids == []
        assert bp.decisions[0].included is False
        assert "低于门槛" in bp.decisions[0].reason

    def test_high_sensitivity_is_excluded(self):
        bp = build_strategy_blueprint([
            FactorCandidate("fragile", grade="STRONG", icir=0.8, sensitivity=0.9),
        ])
        assert bp.factor_ids == []
        assert "参数敏感性" in bp.decisions[0].reason

    def test_high_overfitting_is_excluded(self):
        bp = build_strategy_blueprint([
            FactorCandidate("overfit", grade="STRONG", icir=0.8,
                            overfitting_prob=0.9),
        ])
        assert bp.factor_ids == []
        assert "过拟合" in bp.decisions[0].reason

    def test_low_icir_is_excluded(self):
        bp = build_strategy_blueprint([
            FactorCandidate("tiny", grade="VALID", icir=0.01),
        ])
        assert bp.factor_ids == []
        assert "ICIR" in bp.decisions[0].reason

    def test_strong_factor_enters_pool(self):
        bp = build_strategy_blueprint([
            FactorCandidate("good", grade="STRONG", icir=0.7),
        ])
        assert bp.factor_ids == ["good"]
        assert bp.decisions[0].included is True
        assert bp.decisions[0].weight == pytest.approx(1.0)


class TestWeighting:
    def test_higher_icir_gets_higher_weight(self):
        bp = build_strategy_blueprint([
            FactorCandidate("a", grade="VALID", icir=0.4),
            FactorCandidate("b", grade="VALID", icir=0.2),
        ])
        assert bp.weights["a"] > bp.weights["b"]
        assert sum(bp.weights.values()) == pytest.approx(1.0)

    def test_sensitivity_penalizes_weight(self):
        bp = build_strategy_blueprint([
            FactorCandidate("stable", grade="VALID", icir=0.4, sensitivity=0.0),
            FactorCandidate("fragile", grade="VALID", icir=0.4, sensitivity=0.5),
        ])
        assert bp.weights["stable"] > bp.weights["fragile"]

    def test_equal_weight_fallback_when_all_raw_zero(self):
        bp = build_strategy_blueprint([
            FactorCandidate("a", grade="VALID", icir=0.0, sensitivity=1.0),
            FactorCandidate("b", grade="VALID", icir=0.0, sensitivity=1.0),
        ], FactorPolicyConfig(min_icir=0.0, max_sensitivity=1.0))
        assert bp.weights["a"] == pytest.approx(0.5)
        assert bp.weights["b"] == pytest.approx(0.5)

    def test_max_factors_caps_pool(self):
        cands = [
            FactorCandidate(f"f{i}", grade="VALID", icir=0.5 - i * 0.01)
            for i in range(5)
        ]
        bp = build_strategy_blueprint(cands, FactorPolicyConfig(max_factors=2))
        assert len(bp.factor_ids) == 2
        assert any("max_factors" in d.reason for d in bp.decisions)


class TestExitPolicy:
    def test_short_half_life_means_weekly_rebalance(self):
        bp = build_strategy_blueprint([
            FactorCandidate("fast", grade="VALID", icir=0.4, ic_half_life=3.0),
        ])
        assert bp.rebalance_freq == "W"

    def test_long_half_life_means_quarterly_rebalance(self):
        bp = build_strategy_blueprint([
            FactorCandidate("slow", grade="VALID", icir=0.4, ic_half_life=40.0),
        ])
        assert bp.rebalance_freq == "Q"

    def test_unknown_half_life_uses_default(self):
        bp = build_strategy_blueprint([
            FactorCandidate("nohl", grade="VALID", icir=0.4),
        ])
        assert bp.rebalance_freq == "M"
        assert bp.holding_bars is None

    def test_holding_bars_derived_from_half_life(self):
        bp = build_strategy_blueprint([
            FactorCandidate("f", grade="VALID", icir=0.4, ic_half_life=7.0),
        ])
        assert bp.holding_bars == 14      # ceil(7 × 2.0)

    def test_drop_below_grade_tracks_policy(self):
        bp = build_strategy_blueprint(
            [FactorCandidate("f", grade="STRONG", icir=0.6)],
            FactorPolicyConfig(min_grade="STRONG"),
        )
        assert bp.drop_below_grade == "STRONG"


class TestOutputs:
    def test_strategy_config_shape(self):
        bp = build_strategy_blueprint([
            FactorCandidate("f", grade="VALID", icir=0.5),
        ])
        cfg = bp.strategy_config(cash=200000.0)
        assert cfg["factor_ids"] == ["f"]
        assert cfg["weight_method"] == "ic_weighted"
        assert cfg["ic_values"] == bp.weights
        assert cfg["cash"] == 200000.0

    def test_summary_counts(self):
        bp = build_strategy_blueprint([
            FactorCandidate("good", grade="VALID", icir=0.5),
            FactorCandidate("bad", grade="USELESS", icir=0.01),
        ])
        summary = bp.summary()
        assert summary["n_included"] == 1
        assert summary["n_excluded"] == 1

    def test_empty_pool_emits_warning(self):
        bp = build_strategy_blueprint([])
        assert bp.factor_ids == []
        assert bp.warnings

    def test_blueprint_from_results_end_to_end(self):
        grades = {"mom": _grade("mom", "STRONG", 0.6),
                  "junk": _grade("junk", "USELESS", 0.01)}
        stability = {"mom": _stability("mom", sensitivity=0.2, half_life=8.0)}
        bp = blueprint_from_results(grades, stability)
        assert bp.factor_ids == ["mom"]
        assert bp.rebalance_freq == "M"


class TestConfigValidation:
    @pytest.mark.parametrize("kwargs", [
        {"max_factors": 0},
        {"top_n": 0},
        {"max_sensitivity": 1.5},
        {"max_overfitting_prob": -0.1},
        {"min_grade": "NOPE"},
    ])
    def test_bad_config_raises(self, kwargs):
        with pytest.raises(ValueError):
            FactorPolicyConfig(**kwargs)


class TestStrategyWiring:
    """验收链路：分级/敏感性 → 蓝图 → 多因子策略 → 目标持仓。"""

    def _panel(self, n_days=120, n_symbols=4, seed=11):
        import numpy as np
        import pandas as pd

        rng = np.random.default_rng(seed)
        dates = pd.date_range("2024-01-01", periods=n_days, freq="B")
        syms = [f"S{i}" for i in range(n_symbols)]
        steps = rng.normal(0, 1, (n_days, n_symbols)).cumsum(axis=0)
        close = pd.DataFrame(100 + steps, index=dates, columns=syms)
        volume = pd.DataFrame(
            rng.integers(10**6, 5 * 10**6, (n_days, n_symbols)),
            index=dates, columns=syms,
        )
        return syms, {
            "close": close, "open": close, "high": close + 1, "low": close - 1,
            "volume": volume, "amount": close * volume,
        }

    def test_blueprint_drives_multi_factor_targets(self):
        from quant.backtest.strategies.selection import (
            MultiFactorConfig,
            MultiFactorSelectionStrategy,
        )

        grades = {"mom_20": _grade("mom_20", "STRONG", 0.6)}
        stability = {"mom_20": _stability("mom_20", sensitivity=0.1,
                                          half_life=12.0)}
        bp = blueprint_from_results(grades, stability)
        cfg = MultiFactorConfig(**bp.strategy_config(top_n=2, max_weight=0.5))
        assert cfg.factor_ids == ["mom_20"]
        assert cfg.weight_method == "ic_weighted"
        assert cfg.ic_values == bp.weights

        syms, panel = self._panel()
        targets = MultiFactorSelectionStrategy(cfg).generate_targets(
            syms, panel, panel["close"])
        assert set(targets) == set(syms)
        assert any(q > 0 for q in sum(targets.values(), []))

    def test_excluded_factor_never_reaches_strategy(self):
        bp = build_strategy_blueprint([
            FactorCandidate("vol_20", grade="USELESS", icir=0.01),
        ])
        # 空池必须显式报错，否则下游会把空 factor_ids 当作"使用全部因子"
        with pytest.raises(ValueError, match="没有因子通过门禁"):
            bp.strategy_config()

    def test_empty_pool_can_be_allowed_explicitly(self):
        bp = build_strategy_blueprint([])
        cfg = bp.strategy_config(allow_empty=True)
        assert cfg["factor_ids"] == []
