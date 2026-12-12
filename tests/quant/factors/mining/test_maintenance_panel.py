"""Panel-only maintenance revalidation and append-only metric history."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from quant.factors.mining.factor_library.auto_mining import AutoMiningPipeline
from quant.factors.mining.factor_library.models import (
    FactorFormula,
    FactorMetrics,
    FactorRecord,
)
from quant.factors.mining.factor_library.scheduler import (
    FactorMaintenanceScheduler,
    RevalidationConfig,
)
from quant.factors.mining.factor_library.storage import FactorStorage


def _panel(seed: int = 7, periods: int = 90, assets: int = 12):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=periods, freq="B")
    columns = [f"A{i:03d}" for i in range(assets)]
    close = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0, 0.015, (periods, assets)), axis=0),
        index=dates,
        columns=columns,
    )
    open_ = close.shift(1).fillna(close)
    high = pd.DataFrame(np.maximum(open_, close) * 1.01, index=dates, columns=columns)
    low = pd.DataFrame(np.minimum(open_, close) * 0.99, index=dates, columns=columns)
    volume = pd.DataFrame(
        rng.integers(100_000, 1_000_000, (periods, assets)),
        index=dates,
        columns=columns,
        dtype=float,
    )
    vwap = (high + low + close) / 3.0
    panel = {
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "vwap": vwap,
        "turnover": volume * vwap,
    }
    signal = -close.rolling(5).mean().rank(axis=1, pct=True)
    forward = signal * 0.01 + rng.normal(0, 0.02, signal.shape)
    forward = pd.DataFrame(forward, index=dates, columns=columns)
    return panel, forward


def _stored_record(storage: FactorStorage) -> FactorRecord:
    record = FactorRecord(
        factor_id="panel_maintenance",
        name="panel maintenance",
        formula=FactorFormula(expression="(neg (ts_mean_5 close))"),
        metrics=FactorMetrics(
            ic_mean=0.123,
            icir=0.6,
            stability=0.8,
            turnover=0.123,
            p_value=0.001,
        ),
    )
    storage.save(record)
    return record


def test_maintenance_uses_the_same_panel_expression_and_rank_ic(tmp_path):
    storage = FactorStorage(str(tmp_path / "maintenance.db"))
    _stored_record(storage)
    panel, forward = _panel()
    scheduler = FactorMaintenanceScheduler(
        storage,
        RevalidationConfig(interval_days=0, min_samples=30, forward_days=3),
    )

    report = scheduler.run_cycle(panel, forward, force=True)

    assert report.errors == []
    assert report.status == "completed", report.to_dict()
    assert report.degraded == 0
    assert report.revalidated == 1
    assert report.data_fingerprint
    actual = storage.get("panel_maintenance")
    index = panel["close"].index
    assets = panel["close"].columns
    values = AutoMiningPipeline._evaluate_expression_panel(
        actual.formula.expression, panel, index, assets
    )
    expected = AutoMiningPipeline._panel_ic_report(
        values, forward, actual.formula.expression
    )
    assert actual.metrics.ic_mean == pytest.approx(expected.ic_mean)
    assert actual.metrics.ic_std == pytest.approx(expected.ic_std)
    assert actual.metrics.icir == pytest.approx(expected.icir)
    assert actual.metrics.n_samples == int(
        (values.notna() & forward.notna()).sum().sum()
    )
    assert actual.metrics.n_assets == assets.size
    assert actual.metrics.turnover != 0.123

    entry = actual.validation_history[-1]
    assert entry["data_fingerprint"] == report.data_fingerprint
    assert entry["metric_version"] == 1
    assert entry["provenance"]["validation_mode"] == "panel_rank_ic"
    assert entry["provenance"]["forward_days"] == 3


def test_each_fresh_panel_appends_an_immutable_metric_version(tmp_path):
    storage = FactorStorage(str(tmp_path / "history.db"))
    _stored_record(storage)
    scheduler = FactorMaintenanceScheduler(
        storage, RevalidationConfig(interval_days=0, min_samples=30)
    )
    first_panel, first_forward = _panel(seed=7)
    second_panel, second_forward = _panel(seed=19)

    first = scheduler.run_cycle(first_panel, first_forward, force=True)
    before = deepcopy(storage.get("panel_maintenance").validation_history)
    second = scheduler.run_cycle(second_panel, second_forward, force=True)

    assert first.data_fingerprint != second.data_fingerprint
    record = storage.get("panel_maintenance")
    assert record.validation_count == 2
    assert record.validation_history[0] == before[0]
    assert [row["metric_version"] for row in record.validation_history] == [1, 2]
    persisted = storage.list_metric_history("panel_maintenance")
    assert [row["metric_version"] for row in persisted] == [1, 2]
    assert persisted[0]["data_fingerprint"] == first.data_fingerprint
    assert persisted[1]["data_fingerprint"] == second.data_fingerprint

    with pytest.raises(Exception, match="append-only"):
        storage._get_conn().execute(
            "UPDATE factor_metric_history SET metrics_json = '{}' "
            "WHERE factor_id = 'panel_maintenance' AND metric_version = 1"
        )
    storage._get_conn().rollback()
    with pytest.raises(Exception, match="append-only"):
        storage._get_conn().execute(
            "DELETE FROM factor_metric_history "
            "WHERE factor_id = 'panel_maintenance' AND metric_version = 1"
        )
    storage._get_conn().rollback()


@pytest.mark.parametrize("missing", [False, True])
def test_non_panel_or_incomplete_panel_is_degraded_without_rewriting_metrics(
    tmp_path, missing
):
    storage = FactorStorage(str(tmp_path / "degraded.db"))
    original = _stored_record(storage)
    scheduler = FactorMaintenanceScheduler(storage)
    panel, forward = _panel()
    if missing:
        del panel["turnover"]
        factor_data = panel
    else:
        factor_data = {name: frame.mean(axis=1) for name, frame in panel.items()}
        forward = forward.mean(axis=1)

    report = scheduler.run_cycle(factor_data, forward, force=True)

    assert report.status == "degraded"
    assert report.revalidated == 0
    assert report.skipped == 1
    current = storage.get("panel_maintenance")
    assert current.metrics.ic_mean == original.metrics.ic_mean
    assert current.validation_count == 0
    assert current.validation_history == []
    assert storage.list_metric_history("panel_maintenance") == []
