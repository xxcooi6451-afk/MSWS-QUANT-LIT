"""Training contracts for the experimental LightGBM factor ranker."""
from __future__ import annotations

import ast
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from quant.factors.mining.lightgbm.trainer import LightGBMFactorRanker


class _Dataset:
    def __init__(self, data, label=None, reference=None):
        self.data = data
        self.label = label
        self.reference = reference


class _Booster:
    def __init__(self, best_iteration=1):
        self.best_iteration = best_iteration
        self.current_iteration = best_iteration

    def predict(self, data, num_iteration=None):
        del num_iteration
        return data["feature"].to_numpy(dtype=float)


def _panel(periods=18, assets=4):
    dates = pd.date_range("2025-01-02", periods=periods, freq="B")
    row_dates = np.repeat(dates.to_numpy(), assets)
    labels = np.tile(np.arange(assets) % 2, periods)
    features = pd.DataFrame({
        "feature": labels * 2.0 - 1.0,
        "other": np.arange(len(row_dates), dtype=float),
    })
    return features, pd.Series(labels, dtype=float), row_dates, dates


def test_train_uses_date_level_purged_folds_and_median_best_iteration(
    monkeypatch,
):
    import quant.factors.mining.lightgbm.trainer as trainer_module

    features, labels, row_dates, dates = _panel()
    folds = []
    final_rounds = []
    best_iterations = iter((2, 4, 6))

    def fake_train(
        params,
        dtrain,
        valid_sets=None,
        num_boost_round=100,
        **kwargs,
    ):
        del params, kwargs
        if valid_sets:
            dval = valid_sets[-1]
            train_dates = pd.DatetimeIndex(row_dates[dtrain.data.index])
            val_dates = pd.DatetimeIndex(row_dates[dval.data.index])
            folds.append((train_dates, val_dates))
            return _Booster(next(best_iterations))
        final_rounds.append(num_boost_round)
        return _Booster()

    monkeypatch.setattr(trainer_module.lgb, "Dataset", _Dataset)
    monkeypatch.setattr(trainer_module.lgb, "train", fake_train)

    ranker = LightGBMFactorRanker()
    ranker.train(
        features,
        labels,
        dates=row_dates,
        cv_splits=3,
        horizon_bars=2,
        purge_bars=1,
        n_estimators=20,
    )

    assert len(folds) == 3
    for train_dates, val_dates in folds:
        assert not set(train_dates).intersection(val_dates)
        train_end = dates.get_loc(train_dates.max())
        val_start = dates.get_loc(val_dates.min())
        assert train_end + 2 + 1 < val_start
    assert final_rounds == [4]
    assert ranker.cv_best_iterations_ == [2, 4, 6]


def test_gpu_device_failure_falls_back_to_cpu_for_remaining_training(
    monkeypatch,
):
    import quant.factors.mining.lightgbm.trainer as trainer_module

    features, labels, row_dates, _ = _panel(periods=12, assets=2)
    devices = []

    def fake_train(params, dtrain, valid_sets=None, **kwargs):
        del dtrain, valid_sets, kwargs
        devices.append(params.get("device", "cpu"))
        if params.get("device") == "gpu":
            raise lgb.basic.LightGBMError("GPU library not found")
        return _Booster()

    monkeypatch.setattr(trainer_module.lgb, "Dataset", _Dataset)
    monkeypatch.setattr(trainer_module.lgb, "train", fake_train)

    ranker = LightGBMFactorRanker(device="gpu")
    with pytest.warns(RuntimeWarning, match="CPU"):
        ranker.train(
            features,
            labels,
            dates=row_dates,
            cv_splits=2,
            n_estimators=3,
        )

    assert devices[0] == "gpu"
    assert set(devices[1:]) == {"cpu"}
    assert ranker.device == "cpu"
    assert ranker.device_fallback_ is True


def test_evaluate_reports_daily_cross_sectional_rank_ic():
    features, labels, row_dates, _ = _panel(periods=2, assets=4)
    ranker = LightGBMFactorRanker()
    ranker.model = _Booster()

    result = ranker.evaluate(features, labels, test_dates=row_dates)

    assert result["rank_ic"] == pytest.approx(1.0)
    assert len(result["daily_rank_ic"]) == 2


def test_optuna_returns_complete_params_and_records_every_trial(monkeypatch):
    import quant.factors.mining.lightgbm.trainer as trainer_module

    pytest.importorskip("optuna")
    features, labels, row_dates, _ = _panel(periods=12, assets=2)

    def fake_train(params, dtrain, valid_sets=None, **kwargs):
        del params, dtrain, valid_sets, kwargs
        return _Booster()

    monkeypatch.setattr(trainer_module.lgb, "Dataset", _Dataset)
    monkeypatch.setattr(trainer_module.lgb, "train", fake_train)
    ranker = LightGBMFactorRanker(seed=7)

    params = ranker.optuna_tune(
        features,
        labels,
        dates=row_dates,
        n_trials=2,
        cv_splits=2,
        n_estimators=3,
    )

    assert params["objective"] == "binary"
    assert "num_leaves" in params
    assert len(ranker.trial_records_) == 2
    repeated = LightGBMFactorRanker(seed=7)
    repeated.optuna_tune(
        features,
        labels,
        dates=row_dates,
        n_trials=2,
        cv_splits=2,
        n_estimators=3,
    )
    assert repeated.study_.best_params == ranker.study_.best_params


def test_optuna_dependency_falls_back_to_registered_defaults(monkeypatch):
    import quant.factors.mining.lightgbm.trainer as trainer_module

    monkeypatch.setattr(trainer_module, "OPTUNA_AVAILABLE", False)
    ranker = LightGBMFactorRanker()

    with pytest.warns(RuntimeWarning, match="默认参数"):
        params = ranker.optuna_tune(
            pd.DataFrame({"feature": [0.0, 1.0]}),
            pd.Series([0, 1]),
        )

    assert params == ranker.build_params()


def test_console_output_literals_support_windows_gbk():
    source = Path(
        "quant/factors/mining/lightgbm/trainer.py",
    ).read_text(encoding="utf-8")
    tree = ast.parse(source)
    print_calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "print"
    ]

    for call in print_calls:
        for node in ast.walk(call):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                node.value.encode("gbk")
