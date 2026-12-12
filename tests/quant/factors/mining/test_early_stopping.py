"""Tests for early stopping ported from the standalone GP v2.0 implementation.

``services/factor_mining_gp_v2.py`` (an unwired third GP implementation) had a
wall-clock budget and a convergence detector that the main package lacked.
Both are now available on ``GPv2Config`` and are opt-in so existing runs are
unaffected.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))


def _panels(n=140, m=16, seed=5):
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2021-01-01", periods=n, freq="D")
    assets = ["A%03d" % i for i in range(m)]
    close = pd.DataFrame(
        np.cumprod(1 + rng.randn(n, m) * 0.02, axis=0) * 100,
        index=dates, columns=assets)
    fwd = close.pct_change(5).shift(-5)
    return close, fwd


def _searcher(**overrides):
    from quant.factors.mining.gp_v2 import GPv2Config
    from quant.factors.mining.gp_v2.search.gp_v2_search import GPv2Search
    cfg = {"population_size": 12, "max_generations": 6, "max_depth": 3, "n_jobs": 1}
    cfg.update(overrides)
    return GPv2Search(GPv2Config(**cfg))


def test_defaults_are_disabled():
    from quant.factors.mining.gp_v2 import GPv2Config
    cfg = GPv2Config()
    assert cfg.time_budget_seconds is None
    assert cfg.convergence_patience == 0
    assert cfg.convergence_window == 0


def test_default_run_has_no_early_stop():
    close, fwd = _panels()
    searcher = _searcher()
    searcher.fit(close, fwd)
    assert searcher.generation + 1 == 6
    assert searcher.stop_reason is None


def test_time_budget_stops_the_search():
    close, fwd = _panels()
    # 只验证"时间预算"这一条判据：`_should_stop` 里停滞控制器是独立判据，
    # 提速后约 40ms/代，停滞阈值（默认 20）会在约 1s 附近与预算同时到点，
    # 触发哪个取决于机器负载。这里把停滞阈值抬高以隔离待测行为。
    searcher = _searcher(population_size=40, max_generations=500,
                         time_budget_seconds=1.0,
                         stagnation_generations=10 ** 9)
    start = time.perf_counter()
    searcher.fit(close, fwd)
    elapsed = time.perf_counter() - start
    assert searcher.stop_reason == "time_budget"
    # Stopped well before the 500-generation cap
    assert searcher.generation + 1 < 500
    assert elapsed < 30


def test_convergence_window_stops_the_search():
    close, fwd = _panels()
    # A loose threshold makes the variance test trivially true.
    searcher = _searcher(max_generations=60, convergence_window=6,
                         convergence_min_improvement=1.0)
    searcher.fit(close, fwd)
    assert searcher.stop_reason == "convergence_variance"


def test_convergence_patience_stops_the_search():
    close, fwd = _panels()
    searcher = _searcher(max_generations=60, convergence_patience=3,
                         convergence_min_improvement=1e9)
    searcher.fit(close, fwd)
    assert searcher.stop_reason == "convergence_stagnation"


def test_target_fitness_still_reported():
    close, fwd = _panels()
    searcher = _searcher(target_fitness=-1e9)  # trivially reached
    searcher.fit(close, fwd)
    assert searcher.stop_reason == "target_fitness"


def test_mining_config_passthrough():
    from quant.factors.mining.factor_library.auto_mining import MiningConfig
    cfg = MiningConfig(time_budget_seconds=12.5, convergence_window=8,
                       convergence_patience=5,
                       convergence_min_improvement=1e-3)
    assert cfg.time_budget_seconds == 12.5
    assert cfg.convergence_window == 8
    assert cfg.convergence_patience == 5
    assert cfg.convergence_min_improvement == 1e-3
