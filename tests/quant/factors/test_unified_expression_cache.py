"""统一表达式缓存的容量、开关和命中统计契约。"""

import numpy as np
import pandas as pd

from quant.services.advanced_mining import UnifiedEvaluator, VectorizedConfig


class _CountingEvaluator:
    def __init__(self, inner):
        self.inner = inner
        self.calls = 0

    def evaluate(self, node):
        self.calls += 1
        return self.inner.evaluate(node)


def _evaluator(use_cache=True, cache_size=2):
    rng = np.random.default_rng(31)
    dates = pd.date_range("2024-01-01", periods=20)
    columns = ["A", "B", "C"]
    close = pd.DataFrame(
        100 + np.cumsum(rng.normal(size=(20, 3)), axis=0),
        index=dates,
        columns=columns,
    )
    evaluator = UnifiedEvaluator(
        {"close": close},
        close.pct_change().shift(-1),
        VectorizedConfig(
            n_jobs=1,
            use_cache=use_cache,
            use_disk_cache=False,
            cache_size=cache_size,
        ),
    )
    counter = _CountingEvaluator(evaluator.expr_evaluator)
    evaluator.expr_evaluator = counter
    return evaluator, counter


def test_repeat_evaluation_uses_lru_and_reports_hit_rate():
    evaluator, counter = _evaluator()
    expression = "ts_mean(close, 3)"

    evaluator.evaluate_expression(expression)
    evaluator.evaluate_expression(expression)

    assert counter.calls == 1
    assert evaluator.cache_stats() == {
        "enabled": True,
        "entries": 1,
        "max_entries": 2,
        "hits": 1,
        "misses": 1,
        "hit_rate": 0.5,
    }


def test_lru_evicts_least_recently_used_expression():
    evaluator, counter = _evaluator(cache_size=2)
    first = "ts_mean(close, 3)"
    second = "ts_std(close, 3)"
    third = "ts_delta(close, 1)"

    for expression in (first, second, first, third, second):
        evaluator.evaluate_expression(expression)

    assert counter.calls == 4
    assert list(evaluator._factor_cache) == [third, second]
    assert evaluator.cache_stats()["hits"] == 1
    assert evaluator.cache_stats()["misses"] == 4


def test_disabled_cache_neither_stores_nor_counts_fake_misses():
    evaluator, counter = _evaluator(use_cache=False)
    expression = "ts_mean(close, 3)"

    evaluator.evaluate_expression(expression)
    evaluator.evaluate_expression(expression)

    assert counter.calls == 2
    assert evaluator.get_factor_values(expression) is None
    assert evaluator.cache_stats()["entries"] == 0
    assert evaluator.cache_stats()["hits"] == 0
    assert evaluator.cache_stats()["misses"] == 0


def test_clear_cache_resets_entries_and_counters():
    evaluator, _ = _evaluator()
    expression = "ts_mean(close, 3)"
    evaluator.evaluate_expression(expression)
    evaluator.evaluate_expression(expression)

    evaluator.clear_cache()

    stats = evaluator.cache_stats()
    assert stats["entries"] == 0
    assert stats["hits"] == 0
    assert stats["misses"] == 0
