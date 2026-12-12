"""Plan 1.3: persistent factor-panel cache for the unified evaluator.

The cache is opt-in (``panel_cache_dir=...``) so the cold evaluation path — and
therefore the performance tripwire — is unchanged by default.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant.services.advanced_mining import UnifiedEvaluator, VectorizedConfig
from quant.services.advanced_mining.panel_cache import (
    FactorPanelCache,
    panel_fingerprint,
)


@pytest.fixture()
def cache_root():
    root = Path(__file__).resolve().parent / "_panel_cache_tmp"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _panel(n_dates: int = 40, n_assets: int = 6, seed: int = 7):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-01-01", periods=n_dates, freq="D")
    cols = [f"S{i}" for i in range(n_assets)]
    close = pd.DataFrame(
        100 + np.cumsum(rng.normal(0, 1, (n_dates, n_assets)), axis=0),
        index=dates,
        columns=cols,
    )
    volume = pd.DataFrame(
        np.abs(rng.normal(1e6, 1e5, (n_dates, n_assets))), index=dates, columns=cols
    )
    returns = close.pct_change(1).shift(-1)
    return {"close": close, "volume": volume}, returns


def _evaluator(panel, returns, cache_dir=None) -> UnifiedEvaluator:
    config = VectorizedConfig(n_jobs=1, use_cache=True, min_periods=5)
    return UnifiedEvaluator(
        panel, returns, config, panel_cache_dir=cache_dir
    )


class _CountingEvaluator:
    """Wraps the expression evaluator to count real evaluations."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0

    def evaluate(self, node):
        self.calls += 1
        return self.inner.evaluate(node)


def test_fingerprint_tracks_panel_contents():
    panel, _ = _panel()
    base = panel_fingerprint(panel)
    assert base == panel_fingerprint(panel)

    changed = {name: frame.copy() for name, frame in panel.items()}
    changed["close"].iloc[0, 0] += 1.0
    assert panel_fingerprint(changed) != base


def test_second_evaluator_hits_disk_cache_without_recomputing(cache_root):
    panel, returns = _panel()
    expr = "ts_mean(close, 5)"

    cold = _evaluator(panel, returns, cache_root)
    counter = _CountingEvaluator(cold.expr_evaluator)
    cold.expr_evaluator = counter
    first = cold.evaluate_expression(expr)
    assert counter.calls == 1

    # A brand-new evaluator (fresh process analogue) must load from disk.
    warm = _evaluator(panel, returns, cache_root)
    warm_counter = _CountingEvaluator(warm.expr_evaluator)
    warm.expr_evaluator = warm_counter
    second = warm.evaluate_expression(expr)

    assert warm_counter.calls == 0, "cache miss: expression was re-evaluated"
    pd.testing.assert_frame_equal(first, second)
    stats = warm.panel_cache_stats()
    assert stats["hits"] == 1
    assert stats["disk_entries"] >= 1


def test_changed_panel_is_a_cache_miss(cache_root):
    panel, returns = _panel()
    expr = "ts_mean(close, 5)"
    _evaluator(panel, returns, cache_root).evaluate_expression(expr)

    other_panel, other_returns = _panel(seed=99)
    warm = _evaluator(other_panel, other_returns, cache_root)
    counter = _CountingEvaluator(warm.expr_evaluator)
    warm.expr_evaluator = counter
    warm.evaluate_expression(expr)
    assert counter.calls == 1
    assert warm.panel_cache_stats()["hits"] == 0


def test_cache_disabled_by_default(cache_root):
    panel, returns = _panel()
    evaluator = _evaluator(panel, returns)  # no panel_cache_dir
    assert evaluator.panel_cache_stats() is None
    evaluator.evaluate_expression("ts_mean(close, 5)")
    assert not list(cache_root.glob("**/*.pkl"))


def test_corrupt_cache_file_is_tolerated(cache_root):
    panel, returns = _panel()
    expr = "ts_mean(close, 5)"
    _evaluator(panel, returns, cache_root).evaluate_expression(expr)

    for path in cache_root.glob("**/*.pkl"):
        path.write_bytes(b"not a pickle")

    warm = _evaluator(panel, returns, cache_root)
    counter = _CountingEvaluator(warm.expr_evaluator)
    warm.expr_evaluator = counter
    warm.evaluate_expression(expr)  # must not raise
    assert counter.calls == 1


def test_factor_panel_cache_round_trip(cache_root):
    cache = FactorPanelCache(cache_root, "fp")
    frame = pd.DataFrame({"A": [1.0, 2.0]})
    assert cache.get("expr") is None
    cache.set("expr", frame)
    pd.testing.assert_frame_equal(cache.get("expr"), frame)
    assert cache.stats()["writes"] == 1

    reopened = FactorPanelCache(cache_root, "fp")
    pd.testing.assert_frame_equal(reopened.get("expr"), frame)


def test_disabled_cache_never_touches_disk(cache_root):
    cache = FactorPanelCache(cache_root, "fp", enabled=False)
    cache.set("expr", pd.DataFrame({"A": [1.0]}))
    assert cache.get("expr") is None
    assert not cache.directory.exists()


def test_clear_and_clear_memory_have_distinct_scopes(cache_root):
    cache = FactorPanelCache(cache_root, "fp")
    frame = pd.DataFrame({"A": [1.0]})
    cache.set("expr", frame)
    assert cache.stats()["disk_entries"] == 1

    # clear_memory drops the in-memory copy but keeps the shared disk cache
    cache.clear_memory()
    pd.testing.assert_frame_equal(cache.get("expr"), frame)
    assert cache.stats()["disk_entries"] == 1

    # clear() removes both layers
    cache.clear()
    assert cache.stats()["disk_entries"] == 0
    assert cache.get("expr") is None


def test_write_failure_is_swallowed(cache_root):
    """A cache write failure must never break evaluation (memory copy stays)."""
    blocker = cache_root / "blocked"
    blocker.write_text("not a directory", encoding="utf-8")
    cache = FactorPanelCache(blocker / "cache", "fp")
    frame = pd.DataFrame({"A": [2.0]})

    cache.set("expr", frame)  # must not raise
    assert cache.writes == 0
    pd.testing.assert_frame_equal(cache.get("expr"), frame)  # served from memory
