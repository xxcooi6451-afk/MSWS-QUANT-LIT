"""Contracts for same-budget, out-of-fold panel model benchmarks."""

import numpy as np
import pandas as pd
import pytest

from quant.factors.mining.lightgbm.benchmark import (
    BenchmarkConfig,
    prediction_frame,
    run_nested_optuna_benchmark,
    run_panel_benchmark,
)


def _panel(n_dates=24, n_symbols=6):
    dates = pd.date_range("2025-01-02", periods=n_dates, freq="B")
    symbols = [f"S{i}" for i in range(n_symbols)]
    index = pd.MultiIndex.from_product(
        [dates, symbols], names=["date", "symbol"]
    )
    rng = np.random.default_rng(7)
    features = pd.DataFrame(
        rng.normal(size=(len(index), 3)),
        index=index,
        columns=["value", "quality", "noise"],
    )
    labels = pd.Series(
        0.03 * features["value"] + 0.01 * features["quality"]
        + rng.normal(scale=0.005, size=len(index)),
        index=index,
        name="forward_return",
    )
    return features, labels


def test_benchmark_produces_only_oof_predictions_and_fold_metrics():
    features, labels = _panel()
    config = BenchmarkConfig(n_splits=2, horizon_bars=1, purge_bars=1)

    result = run_panel_benchmark(features, labels, config=config)

    assert set(result.predictions) == {"equal", "ridge"}
    assert result.manifest["n_splits"] == 2
    assert len(result.manifest["folds"]) == 2
    assert result.manifest["feature_names"] == list(features.columns)
    for predictions in result.predictions.values():
        assert not predictions.index.has_duplicates
        assert predictions.notna().all()
        assert set(predictions.index).issubset(set(features.index))
    for metrics in result.metrics.values():
        assert metrics["n_dates"] > 0
        assert np.isfinite(metrics["rank_ic_mean"])
        assert np.isfinite(metrics["rank_icir"])
        assert np.isfinite(metrics["quantile_spread_mean"])
        assert 0 <= metrics["selection_turnover"] <= 1


def test_benchmark_is_deterministic_and_exports_backtest_predictions():
    features, labels = _panel()
    config = BenchmarkConfig(n_splits=2)

    first = run_panel_benchmark(features, labels, config=config)
    second = run_panel_benchmark(features, labels, config=config)

    pd.testing.assert_series_equal(
        first.predictions["ridge"], second.predictions["ridge"]
    )
    frame = prediction_frame(first, "ridge")
    assert set(frame.columns) == {"trade_date", "ts_code", "score"}
    assert len(frame) == len(first.predictions["ridge"])
    assert frame["trade_date"].str.len().eq(10).all()


def test_benchmark_rejects_training_and_validation_on_the_same_date():
    features, labels = _panel()

    def overlapping_splits(_dates, **_kwargs):
        train = np.arange(12)
        return [(train, train)]

    with pytest.raises(ValueError, match="same date"):
        run_panel_benchmark(
            features,
            labels,
            config=BenchmarkConfig(n_splits=2),
            split_factory=overlapping_splits,
        )


def test_benchmark_does_not_silently_drop_infinite_feature_rows():
    features, labels = _panel()
    features.iloc[0, 0] = np.inf

    with pytest.raises(ValueError, match="finite"):
        run_panel_benchmark(features, labels)


def test_benchmark_drops_only_missing_alignment_rows():
    features, labels = _panel()
    features.iloc[0, 0] = np.nan

    result = run_panel_benchmark(features, labels)

    assert result.manifest["n_dropped_rows"] == 1
    assert result.manifest["n_rows"] == len(features) - 1


def test_benchmark_runs_the_registered_lightgbm_challenger():
    pytest.importorskip("lightgbm")
    features, labels = _panel()
    config = BenchmarkConfig(
        n_splits=2,
        models=("ridge", "lightgbm"),
        model_params={"lightgbm": {"n_estimators": 5, "n_jobs": 1}},
    )

    result = run_panel_benchmark(features, labels, config=config)

    assert set(result.predictions) == {"ridge", "lightgbm"}
    assert result.predictions["lightgbm"].notna().all()


def test_nested_optuna_tunes_only_inside_each_outer_training_fold(monkeypatch):
    pytest.importorskip("optuna")
    import quant.factors.mining.lightgbm.benchmark as module

    features, labels = _panel()
    fit_sizes = []

    class RecordingModel:
        def __init__(self, **_params):
            pass

        def fit(self, X, _y):
            fit_sizes.append(len(X))
            return self

        def predict(self, X):
            return np.asarray(X)[:, 0]

    monkeypatch.setattr(
        module, "create_model", lambda *_args, **_kwargs: RecordingModel()
    )

    result = run_nested_optuna_benchmark(
        features,
        labels,
        config=BenchmarkConfig(n_splits=2),
        inner_splits=2,
        n_trials=1,
        n_estimators=5,
    )

    assert result.manifest["nested_optuna"] is True
    assert len(result.manifest["trial_records"]) == 2
    assert result.predictions["lightgbm"].notna().all()
    assert fit_sizes
    assert max(fit_sizes) < len(features)


def test_shared_yaml_builds_the_benchmark_contract():
    config = BenchmarkConfig.from_yaml()

    assert config.models == ("equal", "ridge", "lightgbm")
    assert config.horizon_bars == 1
    assert config.n_splits == 5
