"""Regression tests for the opt-in cross-sectional Rank IC search path."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.factors.mining.factor_library.auto_mining import (
    AutoMiningPipeline,
    MiningConfig,
)
from quant.factors.mining.gp_v2.initialization.heuristic_seeding import (
    ExpressionTree,
)
from quant.factors.mining.gp_v2.search.gp_v2_search import (
    GPv2Config,
    GPv2Search,
)
from quant.factors.mining.gp_v2.unified_search import GPv2UnifiedSearch

RAW_FEATURES = ("close", "volume", "open", "high", "low", "vwap", "turnover")


def _panel(n_dates=48, n_assets=16, seed=17):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-02", periods=n_dates, freq="B")
    assets = [f"S{i:02d}" for i in range(n_assets)]

    signal = rng.normal(size=(n_dates, n_assets))
    signal -= signal.mean(axis=1, keepdims=True)
    common_trend = np.linspace(0.0, 8.0, n_dates)[:, None]
    close = pd.DataFrame(
        100.0 + common_trend + signal, index=dates, columns=assets
    )
    forward_returns = pd.DataFrame(
        0.03 * signal + rng.normal(0.0, 0.002, signal.shape),
        index=dates,
        columns=assets,
    )
    volume = pd.DataFrame(
        rng.lognormal(15.0, 0.4, signal.shape), index=dates, columns=assets
    )
    panel = {
        "close": close,
        "volume": volume,
        "open": close * 0.999,
        "high": close * 1.005,
        "low": close * 0.995,
        "vwap": close * 1.001,
        "turnover": volume / 1_000_000.0,
    }
    return panel, forward_returns


def _search(panel, forward_returns, *, use_panel_ic=True, close=None):
    config = GPv2Config(
        population_size=2,
        max_generations=1,
        max_depth=2,
        min_depth=1,
        n_jobs=1,
        resume_from_checkpoint=False,
        use_environmental_selection=False,
        use_panel_ic=use_panel_ic,
    )
    search = GPv2Search(config)
    search.set_raw_panel(panel)
    close = panel["close"] if close is None else close
    search.evaluator.set_data(close, forward_returns)
    search.population = [ExpressionTree.from_lisp("close")]
    return search


def test_unified_search_exposes_panel_ic_option():
    panel, forward_returns = _panel()

    unified = GPv2UnifiedSearch(
        panel=panel,
        forward_returns=forward_returns,
        population_size=2,
        max_generations=1,
        n_jobs=1,
        resume_from_checkpoint=False,
        use_panel_ic=True,
    )

    assert unified.gp_config.use_panel_ic is True
    assert unified._build_searcher().config.use_panel_ic is True


def test_auto_mining_propagates_panel_ic_option(tmp_path, monkeypatch):
    panel, forward_returns = _panel()
    config = MiningConfig(
        use_panel_ic=True,
        enable_checkpoint=False,
        db_path=str(tmp_path / "factors.db"),
        results_dir=str(tmp_path / "results"),
    )
    pipeline = AutoMiningPipeline(config)
    task = pipeline.create_task(panel, forward_returns)
    captured = {}

    def fake_search(self):
        captured["use_panel_ic"] = self.gp_config.use_panel_ic

    monkeypatch.setattr(GPv2UnifiedSearch, "search", fake_search)
    monkeypatch.setattr(
        GPv2UnifiedSearch, "get_best_factors", lambda self, top_k: []
    )

    pipeline._run_search(task)

    assert captured["use_panel_ic"] is True


def test_panel_mode_detects_cross_sectional_signal_hidden_from_mean_proxy():
    panel, forward_returns = _panel()
    panel_search = _search(panel, forward_returns, use_panel_ic=True)
    mean_search = _search(panel, forward_returns, use_panel_ic=False)

    panel_fitness = panel_search._evaluate_population_panel()[0]
    mean_fitness = mean_search._evaluate_population()[0]

    assert panel_fitness[0] > 1.0
    assert panel_fitness[0] > abs(mean_fitness[0])
    assert abs(mean_fitness[0]) < 0.5


def test_panel_fit_never_uses_mean_proxy_features(monkeypatch):
    panel, forward_returns = _panel()
    search = _search(panel, forward_returns)
    search.seeder.generate_population = lambda size: [
        ExpressionTree.from_lisp("close") for _ in range(size)
    ]

    def fail_if_mean_proxy_is_used():
        raise AssertionError("mean proxy features are forbidden in panel mode")

    monkeypatch.setattr(search, "_get_factor_data", fail_if_mean_proxy_is_used)

    search.fit(panel["close"], forward_returns)

    assert search.fitness_values
    assert np.isfinite(np.asarray(search.fitness_values, dtype=float)).all()


@pytest.mark.parametrize("missing", RAW_FEATURES)
def test_panel_mode_rejects_missing_raw_feature(missing):
    panel, forward_returns = _panel()
    close = panel["close"]
    del panel[missing]
    search = _search(panel, forward_returns, close=close)

    with pytest.raises(ValueError, match=missing):
        search._evaluate_population_panel()


def test_panel_mode_rejects_missing_raw_panel():
    panel, forward_returns = _panel()
    search = _search(panel, forward_returns)
    search.set_raw_panel(None)

    with pytest.raises(ValueError, match="raw panel"):
        search._evaluate_population_panel()


def test_constant_ic_and_partial_date_overlap_stay_finite_and_aligned():
    panel, forward_returns = _panel()
    close = panel["close"]
    exact_signal_returns = close.sub(close.mean(axis=1), axis=0)
    search = _search(panel, exact_signal_returns.iloc[1:], close=close)

    fitness = search._evaluate_population_panel()[0]

    assert np.isfinite(np.asarray(fitness, dtype=float)).all()
    assert search._evaluated_factor_values[0].shape == (
        len(forward_returns) - 1,
        close.shape[1],
    )


def test_turnover_remains_a_minimization_objective():
    search = _search(*_panel())
    population = [ExpressionTree.from_lisp("close"), ExpressionTree.from_lisp("open")]
    fitness = [
        [1.0, 0.5, 0.5, 0.8],
        [1.0, 0.5, 0.5, 0.2],
    ]

    fronts = search.nsga2.fast_non_dominated_sort(population, fitness)

    assert search.nsga2.objectives[3].direction == "minimize"
    assert fronts[0] == [1]


def test_cross_sectional_operator_ranks_assets_within_each_date():
    panel, forward_returns = _panel()
    search = _search(panel, forward_returns)
    search.population = [
        ExpressionTree.from_lisp("close"),
        ExpressionTree.from_lisp("(cs_rank close)"),
    ]

    fitness = search._evaluate_population_panel()

    assert fitness[1][0] > 1.0
    assert fitness[1][0] == pytest.approx(fitness[0][0])


def test_time_series_operator_rolls_over_dates_for_every_asset():
    panel, forward_returns = _panel()
    search = _search(panel, forward_returns)
    search.population = [ExpressionTree.from_lisp("(ts_mean_5 close)")]

    fitness = search._evaluate_population_panel()[0]
    values = search._evaluated_factor_values[0]
    expected = panel["close"].rolling(5).mean().to_numpy()

    assert np.isfinite(np.asarray(fitness, dtype=float)).all()
    assert np.isnan(values[:4]).all()
    np.testing.assert_allclose(values[4:], expected[4:])


def test_constant_subtree_keeps_panel_axes_through_rolling_operator():
    panel, _ = _panel()
    expression = ExpressionTree.from_lisp("(ts_sum_5 (sqrt 20))")

    values = expression.evaluate(panel)

    assert isinstance(values, pd.DataFrame)
    assert values.index.equals(panel["close"].index)
    assert values.columns.equals(panel["close"].columns)
    assert values.iloc[:4].isna().all().all()
    np.testing.assert_allclose(
        values.iloc[4:].to_numpy(),
        np.full((len(values) - 4, values.shape[1]), 5 * np.sqrt(20)),
    )
