"""External seed expressions flow from config into the gp_v2 population."""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant.factors.mining.gp_v2.search.gp_v2_search import GPv2Config, GPv2Search
from quant.factors.mining.gp_v2.unified_search import GPv2UnifiedSearch

SEEDS = ["(ts_mean_20 close)", "(ts_rank_5 volume)"]


def _panel(n_dates: int = 160, n_symbols: int = 4, seed: int = 17) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n_dates, freq="B")
    symbols = [f"S{i}" for i in range(n_symbols)]
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0.0004, 0.018, (n_dates, n_symbols)), axis=0)),
        index=dates,
        columns=symbols,
    )
    volume = pd.DataFrame(
        rng.lognormal(15, 0.4, (n_dates, n_symbols)), index=dates, columns=symbols
    )
    return {"close": close, "volume": volume}


def test_config_seeds_reach_seeder_population():
    searcher = GPv2Search(GPv2Config(population_size=20, seed_expressions=SEEDS))
    assert searcher.seeder.seed_expressions == SEEDS

    population = searcher.seeder.generate_population(20)
    assert len(population) == 20
    rendered = [str(node) for node in population]
    injected = [expr for expr in rendered if expr in set(SEEDS)]
    assert injected, "caller-supplied seeds must survive seeding"


def test_unified_search_forwards_seed_expressions():
    panel = _panel()
    searcher = GPv2UnifiedSearch(
        panel=panel,
        forward_returns=panel["close"].pct_change(1).shift(-1),
        population_size=6,
        max_generations=1,
        max_depth=3,
        n_jobs=1,
        seed_expressions=SEEDS,
    )
    assert searcher.gp_config.seed_expressions == SEEDS


def test_explicit_config_seeds_are_merged_not_replaced():
    panel = _panel()
    config = GPv2Config(
        population_size=6,
        max_generations=1,
        seed_expressions=["(ts_std_10 close)"],
    )
    searcher = GPv2UnifiedSearch(
        panel=panel,
        forward_returns=panel["close"].pct_change(1).shift(-1),
        gp_config=config,
        seed_expressions=SEEDS,
    )
    assert searcher.gp_config.seed_expressions == ["(ts_std_10 close)", *SEEDS]


def test_run_gp_v2_search_accepts_seed_expressions_and_n_iterations():
    from quant.factors.mining.gp_v2.unified_search import run_gp_v2_search

    panel = _panel(n_symbols=12)
    history = run_gp_v2_search(
        panel,
        panel["close"].pct_change(1).shift(-1),
        seed_expressions=SEEDS,
        n_iterations=1,
        population_size=6,
        max_depth=3,
        n_jobs=1,
    )
    # n_iterations used to be forwarded to the constructor and raised TypeError
    assert history is not None
