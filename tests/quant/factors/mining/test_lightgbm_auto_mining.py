"""Opt-in AutoMining integration for OOF LightGBM challenger metrics."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quant.factors.mining.factor_library.auto_mining import (
    AutoMiningPipeline,
    MiningConfig,
)


def _long(frame, name):
    values = frame.to_numpy(dtype=float).ravel()
    index = pd.MultiIndex.from_product(
        [frame.index, frame.columns], names=["date", "symbol"]
    )
    return pd.Series(values, index=index, name=name)


def _task_data():
    dates = pd.date_range("2025-01-02", periods=60, freq="B")
    symbols = [f"S{i}" for i in range(12)]
    close = pd.DataFrame(100.0, index=dates, columns=symbols)
    rng = np.random.default_rng(12)
    values = pd.DataFrame(
        rng.normal(size=(60, 12)), index=dates, columns=symbols
    )
    forward = values * 0.01
    panel = {"close": close}
    return panel, values, forward


def test_auto_mining_adds_oof_challenger_metrics_and_trials(monkeypatch, tmp_path):
    panel, values, forward = _task_data()
    config = MiningConfig(
        use_panel_ic=True,
        use_lightgbm_evaluator=True,
        min_is_icir=0.0,
        min_oos_icir=0.0,
        db_path=str(tmp_path / "factors.db"),
        results_dir=str(tmp_path / "results"),
    )
    pipeline = AutoMiningPipeline(config)
    task = pipeline.create_task(
        panel,
        forward,
        lightgbm_oof_predictions=_long(forward, "lightgbm_oof"),
    )
    task.metadata["trial_ledger"] = {"trial_family": "test", "n_trials": 3}
    monkeypatch.setattr(
        pipeline, "_evaluate_expression_panel", lambda *_args: values
    )
    monkeypatch.setattr(pipeline, "_p_value_from_report", lambda _report: 0.0)
    result = SimpleNamespace(
        expression="candidate",
        icir=1.0,
        stability=1.0,
        decay=0.0,
        turnover=0.1,
        fitness=1.0,
    )

    validated = pipeline._validate_factors_panel(task, [result])

    assert len(validated) == 1
    metrics = validated[0]["lightgbm_metrics"]
    assert metrics["candidate_rank_ic"] == pytest.approx(1)
    assert metrics["incremental_rank_ic"] == pytest.approx(0)
    assert validated[0]["is_report"].n_periods > 0
    assert task.metadata["trial_ledger"]["n_trials"] == 4
    assert task.metadata["lightgbm_oof_increment"]["n_trials"] == 1


def test_auto_mining_challenger_requires_explicit_oof_predictions(tmp_path):
    panel, _, forward = _task_data()
    pipeline = AutoMiningPipeline(MiningConfig(
        use_panel_ic=True,
        use_lightgbm_evaluator=True,
        db_path=str(tmp_path / "factors.db"),
        results_dir=str(tmp_path / "results"),
    ))
    task = pipeline.create_task(panel, forward)

    with pytest.raises(ValueError, match="OOF"):
        pipeline._validate_factors_panel(task, [])


def test_auto_mining_challenger_is_disabled_by_default(tmp_path):
    config = MiningConfig(
        db_path=str(tmp_path / "factors.db"),
        results_dir=str(tmp_path / "results"),
    )

    assert config.use_lightgbm_evaluator is False
