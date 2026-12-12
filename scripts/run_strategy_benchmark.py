"""Benchmark for the gp_v2 multi-objective search strategies (A4).

Runs every wired strategy on the same synthetic panel and reports wall-clock
cost and front quality, so the "three algorithms behind one interface" claim
is checked against evidence instead of assumed.

Usage:
    python scripts/run_strategy_benchmark.py
    python scripts/run_strategy_benchmark.py --generations 5 --json out.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, ".")

from quant.factors.mining.gp_v2.adapter import adapt_panel_data
from quant.factors.mining.gp_v2.search.base import SearchConfig, create_search_strategy

# 已接线、可直接对比的策略
STRATEGIES = ("nsga2", "nsga3", "moead")


def make_panel(n_dates: int = 200, n_assets: int = 15, seed: int = 7):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n_dates, freq="B")
    cols = ["S%03d" % i for i in range(n_assets)]
    rets = rng.normal(0.0004, 0.018, (n_dates, n_assets))
    close = pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)),
                         index=dates, columns=cols)
    volume = pd.DataFrame(rng.lognormal(15, 0.4, (n_dates, n_assets)),
                          index=dates, columns=cols)
    panel = {"close": close, "volume": volume}
    return panel, close.pct_change(1).shift(-1)


def run_strategy(name: str, panel: dict[str, pd.DataFrame],
                 returns: pd.DataFrame, config: SearchConfig) -> dict[str, Any]:
    data = adapt_panel_data(panel, returns)
    strategy = create_search_strategy(name, config)
    strategy.set_data(data.factor_panel, data.returns_panel)

    started = time.perf_counter()
    population = strategy.initialize_population()
    fitness = strategy.evaluate_population(population)
    for _ in range(config.max_generations):
        parents = strategy.select_parents(population, fitness)
        offspring = strategy.generate_offspring(parents)
        combined = list(population) + list(offspring)
        combined_fitness = list(fitness) + list(strategy.evaluate_population(offspring))
        population = strategy.environmental_selection(combined, combined_fitness)
        # 环境选择只返回个体；重新评估以保持 fitness 与 population 对齐
        fitness = strategy.evaluate_population(population)
    elapsed = time.perf_counter() - started

    icirs = [float(f[0]) for f in fitness] if fitness else [0.0]
    diversity = len({tuple(np.round(np.asarray(f, dtype=float), 6)) for f in fitness})
    return {
        "strategy": name,
        "seconds": round(elapsed, 3),
        "population": len(population),
        "best_icir": round(max(icirs), 6),
        "mean_icir": round(float(np.mean(icirs)), 6),
        "distinct_fitness": diversity,
    }


def format_report(results: list[dict[str, Any]]) -> str:
    lines = [
        "| 策略 | 耗时(s) | 种群 | 最优 ICIR | 平均 ICIR | 不同适应度值 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for item in results:
        lines.append("| {strategy} | {seconds} | {population} | {best_icir}"
                     " | {mean_icir} | {distinct_fitness} |".format(**item))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--json", type=str, default=None,
                        help="把原始结果写入 JSON 文件")
    args = parser.parse_args(argv)

    panel, returns = make_panel()
    config = SearchConfig(population_size=args.population,
                          max_generations=args.generations,
                          max_depth=3, min_depth=2, n_jobs=1)

    results = []
    for name in STRATEGIES:
        try:
            results.append(run_strategy(name, panel, returns, config))
        except Exception as exc:  # 单个策略失败不应中断对比
            results.append({"strategy": name, "error": f"{type(exc).__name__}: {exc}"})

    ok = [r for r in results if "error" not in r]
    if ok:
        print(format_report(ok))
    for item in results:
        if "error" in item:
            print("FAILED {} -> {}".format(item["strategy"], item["error"]))

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(results, fh, ensure_ascii=False, indent=2)
        print(f"raw results -> {args.json}")
    return 0 if len(ok) == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
