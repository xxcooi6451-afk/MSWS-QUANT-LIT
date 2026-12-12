"""统一评估器的秩复用必须与独立计算保持数值等价。"""

import numpy as np
import pandas as pd

from quant.factors.mining.gp_v2.evaluation import fast_metrics as fm
from quant.services.advanced_mining import UnifiedEvaluator, VectorizedConfig


def _evaluator(method="spearman"):
    rng = np.random.default_rng(23)
    dates = pd.date_range("2024-01-01", periods=50)
    columns = [f"S{i:02d}" for i in range(12)]
    close = pd.DataFrame(
        100 + np.cumsum(rng.normal(0, 1, (50, 12)), axis=0),
        index=dates,
        columns=columns,
    )
    volume = pd.DataFrame(
        rng.uniform(100, 1000, (50, 12)), index=dates, columns=columns
    )
    returns = close.pct_change().shift(-1)
    evaluator = UnifiedEvaluator(
        {"close": close, "volume": volume},
        returns,
        VectorizedConfig(
            n_jobs=1,
            min_periods=5,
            correlation_method=method,
            use_cache=True,
            use_disk_cache=False,
        ),
    )
    return evaluator, evaluator.evaluate_expression("ts_mean(close, 5)")


def _reference_metrics(factor, returns, method):
    factor_values = factor.values
    returns_values = returns.loc[factor.index, factor.columns].values
    return {
        "icir": fm.compute_icir(
            factor_values, returns_values, min_periods=5, method=method
        ),
        "stability": fm.compute_stability(
            factor_values, returns_values, min_periods=5, method=method
        ),
        "decay": fm.compute_decay(
            factor_values, returns_values, min_periods=5, method=method
        ),
        "turnover": fm.compute_turnover(factor_values, min_periods=10),
    }


def test_shared_ranks_match_independent_metric_calculation(monkeypatch):
    evaluator, factor = _evaluator()
    expected = _reference_metrics(factor, evaluator.returns_panel, "spearman")
    original_rank = fm._rank_rows
    calls = []

    def counted_rank(values):
        calls.append(np.asarray(values).shape)
        return original_rank(values)

    monkeypatch.setattr(fm, "_rank_rows", counted_rank)
    metrics = evaluator._evaluate_single_metric("factor", factor)

    for name, value in expected.items():
        assert getattr(metrics, name) == value
    # 首次评估只计算一次因子秩和一次收益秩；旧路径会重复计算七次。
    assert calls == [(50, 12), (50, 12)]

    evaluator._evaluate_single_metric("factor", factor)
    assert calls == [(50, 12), (50, 12), (50, 12)]


def test_sliced_factor_does_not_reuse_full_panel_returns_rank():
    evaluator, factor = _evaluator()
    evaluator._evaluate_single_metric("full", factor)
    sliced = factor.iloc[3:, :-2]

    metrics = evaluator._evaluate_single_metric("sliced", sliced)
    expected = _reference_metrics(sliced, evaluator.returns_panel, "spearman")

    for name, value in expected.items():
        assert getattr(metrics, name) == value


def test_pearson_ic_still_computes_spearman_turnover_once():
    evaluator, factor = _evaluator(method="pearson")
    metrics = evaluator._evaluate_single_metric("factor", factor)
    expected = _reference_metrics(factor, evaluator.returns_panel, "pearson")

    for name, value in expected.items():
        assert getattr(metrics, name) == value
