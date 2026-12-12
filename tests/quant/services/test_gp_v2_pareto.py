"""GP v2 multi-objective acceptance: a Pareto front is produced and exposed."""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant.factors.mining.gp_v2.adapter import adapt_panel_data
from quant.factors.mining.gp_v2.search.gp_v2_search import NSGA2, GPv2Config, GPv2Search
from quant.factors.mining.gp_v2.unified_search import GPv2UnifiedSearch


def _panel(
    n_dates: int = 160, n_symbols: int = 12, seed: int = 11
) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n_dates, freq="B")
    symbols = [f"S{i}" for i in range(n_symbols)]
    returns = rng.normal(0.0004, 0.018, (n_dates, n_symbols))
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(returns, axis=0)), index=dates, columns=symbols
    )
    volume = pd.DataFrame(
        rng.lognormal(15, 0.4, (n_dates, n_symbols)), index=dates, columns=symbols
    )
    return {"close": close, "volume": volume}


def _small_config() -> GPv2Config:
    return GPv2Config(
        population_size=6,
        max_generations=2,
        max_depth=3,
        min_depth=2,
        n_jobs=1,
    )


def test_gp_v2_search_exposes_pareto_front():
    panel = _panel()
    returns = panel["close"].pct_change(1).shift(-1)
    data = adapt_panel_data(panel, returns)

    searcher = GPv2Search(_small_config())
    searcher.fit(data.factor_panel, data.returns_panel)

    front = searcher.get_pareto_front()
    assert front, "multi-objective GP must publish a non-dominated front"
    assert searcher.best_individuals
    for item in front:
        assert item["expression"]
        assert len(item["fitness"]) == 4  # ICIR / stability / decay / turnover
        for key in ("icir", "stability", "decay", "turnover"):
            assert isinstance(item[key], float)
    assert searcher.get_state()["pareto_size"] == len(front)


def test_pareto_front_is_mutually_non_dominated():
    panel = _panel(seed=5)
    returns = panel["close"].pct_change(1).shift(-1)
    data = adapt_panel_data(panel, returns)
    config = _small_config()

    searcher = GPv2Search(config)
    searcher.fit(data.factor_panel, data.returns_panel)
    front = searcher.get_pareto_front()
    nsga2 = NSGA2(config)

    for i, left in enumerate(front):
        for j, right in enumerate(front):
            if i == j:
                continue
            assert not nsga2._dominates(left["fitness"], right["fitness"])


def test_unified_search_history_carries_pareto_front():
    panel = _panel(seed=7)
    returns = panel["close"].pct_change(1).shift(-1)

    history = GPv2UnifiedSearch(
        panel=panel,
        forward_returns=returns,
        population_size=6,
        max_generations=2,
        max_depth=3,
        n_jobs=1,
    ).search()

    front = history.get_pareto_front()
    assert front
    assert front[0].expression
    assert history.pareto_front
    assert front[0].icir >= front[-1].icir
