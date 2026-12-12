"""Correctness and comparison-budget contracts for NSGA-II sorting."""

from __future__ import annotations

import numpy as np
import pytest

from quant.factors.mining.gp_v2.search.gp_v2_search import NSGA2, GPv2Config


def _nsga2() -> NSGA2:
    return NSGA2(GPv2Config(population_size=40, max_generations=1, n_jobs=1))


def _reference_fronts(nsga2: NSGA2, fitness_values: list[list[float]]):
    """The original ordered-pair implementation, kept as an oracle."""
    n = len(fitness_values)
    if n == 0:
        return []
    dominated_by = [[] for _ in range(n)]
    domination_count = [0] * n
    fronts = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if nsga2._dominates(fitness_values[p], fitness_values[q]):
                dominated_by[p].append(q)
            elif nsga2._dominates(fitness_values[q], fitness_values[p]):
                domination_count[p] += 1
        if domination_count[p] == 0:
            fronts[0].append(p)
    i = 0
    while i < len(fronts) and fronts[i]:
        next_front = []
        for p in fronts[i]:
            for q in dominated_by[p]:
                domination_count[q] -= 1
                if domination_count[q] == 0:
                    next_front.append(q)
        i += 1
        if next_front:
            fronts.append(next_front)
    return [front for front in fronts if front]


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_sort_matches_the_reference_front_by_front(seed):
    rng = np.random.default_rng(seed)
    fitness = rng.normal(size=(40, 4)).tolist()
    nsga2 = _nsga2()

    assert nsga2.fast_non_dominated_sort(list(range(40)), fitness) == _reference_fronts(
        nsga2, fitness
    )


def test_each_pair_is_compared_only_once():
    n = 40
    rng = np.random.default_rng(9)
    fitness = rng.normal(size=(n, 4)).tolist()
    nsga2 = _nsga2()
    calls = {"count": 0}
    original = nsga2._dominates

    def counting(left, right):
        calls["count"] += 1
        return original(left, right)

    nsga2._dominates = counting
    nsga2.fast_non_dominated_sort(list(range(n)), fitness)

    assert calls["count"] <= n * (n - 1)


def test_sort_preserves_nan_and_infinity_semantics():
    fitness = [
        [np.nan, 1.0, 0.2, 0.3],
        [1.0, np.nan, 0.2, 0.3],
        [np.inf, 0.0, 0.1, 0.4],
        [-np.inf, 2.0, 0.4, 0.2],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
    nsga2 = _nsga2()

    assert nsga2.fast_non_dominated_sort(list(range(6)), fitness) == _reference_fronts(
        nsga2, fitness
    )
