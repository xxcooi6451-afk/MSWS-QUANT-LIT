"""Trusted validation contracts for the experimental LightGBM trainer."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.factors.mining.lightgbm.trainer import LightGBMFactorRanker
from quant.ml.lgbm_ashare import as_booster_params


class _FakeBooster:
    best_iteration = 4

    def predict(self, features, num_iteration=None):
        del num_iteration
        return np.asarray(features)[:, 0]


def _training_data():
    dates = np.repeat(
        pd.date_range("2025-01-02", periods=18, freq="B").to_numpy(), 2,
    )
    features = pd.DataFrame({
        "feature_a": np.arange(len(dates), dtype=float),
        "feature_b": np.linspace(-1, 1, len(dates)),
    })
    labels = pd.Series(np.tile([0, 1], len(dates) // 2))
    return features, labels, dates


def _capture_folds(monkeypatch):
    import quant.factors.mining.lightgbm.trainer as trainer_module

    folds = []

    def fake_train(_params, train_set, valid_sets=None, **_kwargs):
        if valid_sets:
            folds.append((train_set.data.copy(), valid_sets[1].data.copy()))
        return _FakeBooster()

    monkeypatch.setattr(trainer_module.lgb, "train", fake_train)
    return folds


def test_training_requires_sample_dates(monkeypatch):
    features, labels, _ = _training_data()
    _capture_folds(monkeypatch)

    with pytest.raises(ValueError, match="dates"):
        LightGBMFactorRanker().train(features, labels, cv_splits=2)


def test_training_rejects_mismatched_sample_dates(monkeypatch):
    features, labels, dates = _training_data()
    _capture_folds(monkeypatch)

    with pytest.raises(ValueError, match="length"):
        LightGBMFactorRanker().train(
            features, labels, dates=dates[:-1], cv_splits=2,
        )


def test_training_uses_date_purged_walk_forward(monkeypatch):
    features, labels, dates = _training_data()
    folds = _capture_folds(monkeypatch)
    horizon = 1
    purge = 1

    LightGBMFactorRanker().train(
        features,
        labels,
        dates=dates,
        horizon_bars=horizon,
        purge_bars=purge,
        cv_splits=3,
        n_estimators=20,
    )

    assert len(folds) == 3
    date_axis = pd.DatetimeIndex(dates).unique().sort_values()
    row_dates = pd.DatetimeIndex(dates)
    for train_frame, validation_frame in folds:
        train_dates = row_dates[train_frame.index]
        validation_dates = row_dates[validation_frame.index]
        assert not set(train_dates).intersection(validation_dates)
        train_end = date_axis.get_loc(train_dates.max())
        validation_start = date_axis.get_loc(validation_dates.min())
        assert train_end + horizon + purge < validation_start
        for date in validation_dates.unique():
            assert np.sum(validation_dates == date) == 2


def test_prepare_data_uses_the_full_calendar_for_the_holdout_gap():
    dates = pd.date_range("2025-01-02", periods=8, freq="B")
    frame = pd.DataFrame({
        "ts_code": "A",
        "trade_date": dates,
        "feature_a": np.arange(len(dates), dtype=float),
        "target": [0, 1] * 4,
    })

    X_train, _, X_test, _, test_dates = LightGBMFactorRanker().prepare_data(
        frame,
        ["feature_a"],
        train_end=dates[2],
        test_start=dates[4],
        horizon_bars=1,
    )

    assert len(X_train) == 3
    assert len(X_test) == 4
    assert test_dates.min() == dates[4]


def test_prepare_data_rejects_an_overlapping_holdout_label_window():
    dates = pd.date_range("2025-01-02", periods=5, freq="B")
    frame = pd.DataFrame({
        "ts_code": "A",
        "trade_date": dates,
        "feature_a": np.arange(len(dates), dtype=float),
        "target": [0, 1, 0, 1, 0],
    })

    with pytest.raises(ValueError, match="隔离期"):
        LightGBMFactorRanker().prepare_data(
            frame,
            ["feature_a"],
            train_end=dates[3],
            test_start=dates[4],
            horizon_bars=1,
        )


def test_ranker_defaults_come_from_the_shared_ashare_baseline():
    params = LightGBMFactorRanker(seed=7).build_params()

    for key, value in as_booster_params(seed=7).items():
        assert params[key] == value
