"""F28 / G9 / G10：BacktestRunRecord 三 hash + ReproducibilityEngine 三级比较契约。

任务书 §10/§12/§17：
- RunRecord 三 hash 缺一不可（G9：三 hash + seed + engine）
- 同条件两跑三级全等 → REPRODUCIBLE
- 改 snapshot_id（Level-1 metadata）→ NOT_REPRODUCIBLE，不再同实验
- Level-2 events diff / Level-3 results diff → NOT_REPRODUCIBLE
- suppressed marker 已过期（stale）→ UNKNOWN，不下结论
"""
from __future__ import annotations

import pytest

from quant.backtest import (
    BacktestRunRecord,
    ReproducibilityEngine,
)
from quant.exceptions import ConfigurationError


def _record(**over) -> BacktestRunRecord:
    base = {
        "run_id": "run-1",
        "strategy_id": "ma",
        "strategy_version": "1.0",
        "snapshot_id": "snap-A",
        "universe_version": "u-1",
        "experiment_id": "exp-1",
        "hypothesis_id": "hyp-1",
        "parameter_hash": "phash",
        "config_hash": "chash",
        "environment_hash": "ehash",
        "engine_version": "engine_v2-1.1",
        "code_commit": "abc123",
        "execution_timing": "next_open",
        "random_seed": 42,
        "python_version": "3.11",
        "timezone": "Asia/Shanghai",
        "start_time": "2026-01-01T09:30:00",
        "end_time": "2026-01-01T15:00:00",
    }
    base.update(over)
    return BacktestRunRecord(**base)


def _artifacts(**over):
    """一次完整运行的可比较产物。"""
    base = {
        "signals": [{"t": "2026-01-02", "d": 1}],
        "orders": [{"order_id": "o1", "t": "2026-01-02"}],
        "fills": [{"order_id": "o1", "fill_time": "2026-01-05", "fill_price": 10.0}],
        "trades": [{"date": "2026-01-05", "side": "BUY", "shares": 100,
                 "price": 10.0, "fee": 0.3,
                 "signal_time": "2026-01-02", "submitted_time": "2026-01-02",
                 "fill_time": "2026-01-05"}],
        "equity_curve": [{"date": "2026-01-02", "value": 100000.0},
                      {"date": "2026-01-05", "value": 100030.0}],
        "metrics": {"total_return": 0.0003, "sharpe": 0.1},
    }
    base.update(over)
    return base


def _engine(stored, fresh):
    return ReproducibilityEngine({"run-1": stored}, rerun=lambda run: fresh)


class TestRunRecordThreeHashes:
    def test_missing_parameter_hash_fails(self):
        with pytest.raises(ConfigurationError):
            _record(parameter_hash="")

    def test_missing_any_hash_fails(self):
        with pytest.raises(ConfigurationError):
            _record(config_hash="")
        with pytest.raises(ConfigurationError):
            _record(environment_hash="")

    def test_full_record_ok_and_metadata(self):
        rec = _record()
        assert rec.metadata()["random_seed"] == 42
        assert rec.metadata()["engine_version"] == "engine_v2-1.1"
        assert "lineage" not in rec.metadata()

    def test_record_is_frozen(self):
        rec = _record()
        with pytest.raises(Exception):
            rec.snapshot_id = "snap-B"  # noqa: B015


class TestReproducibilityEngine:
    def test_identical_two_runs_all_levels_equal(self):
        """同条件两跑：三级全等 → REPRODUCIBLE。"""
        stored = dict(record=_record(), **_artifacts())
        fresh = dict(record=_record(), **_artifacts())
        res = _engine(stored, fresh).reproduce("run-1")
        assert res.status == "REPRODUCIBLE"
        assert res.ok
        assert res.diffs == ()

    def test_snapshot_id_changed_not_same_experiment(self):
        """改 snapshot_id → Level-1 metadata mismatch → NOT_REPRODUCIBLE。"""
        stored = dict(record=_record(), **_artifacts())
        fresh = dict(record=_record(snapshot_id="snap-B"), **_artifacts())
        res = _engine(stored, fresh).reproduce("run-1")
        assert res.status == "NOT_REPRODUCIBLE"
        assert not res.ok
        assert res.failed_level == "metadata"
        assert any("snapshot_id" in d for d in res.diffs)

    def test_events_diff_fails(self):
        """Level-2 events 不一致 → NOT_REPRODUCIBLE / events。"""
        stored = dict(record=_record(), **_artifacts())
        fresh = dict(record=_record(),
                     **_artifacts(orders=[{"order_id": "o9", "t": "2026-01-03"}]))
        res = _engine(stored, fresh).reproduce("run-1")
        assert res.status == "NOT_REPRODUCIBLE"
        assert res.failed_level == "events"

    def test_results_diff_fails(self):
        """Level-3 results 不一致 → NOT_REPRODUCIBLE / results。"""
        stored = dict(record=_record(), **_artifacts())
        fresh = dict(record=_record(),
                     **_artifacts(metrics={"total_return": 0.5, "sharpe": 0.1}))
        res = _engine(stored, fresh).reproduce("run-1")
        assert res.status == "NOT_REPRODUCIBLE"
        assert res.failed_level == "results"

    def test_suppressed_marker_stale_is_unknown(self):
        """suppressed marker 已过期 → UNKNOWN，不得判 REPRODUCIBLE。"""
        stored = dict(record=_record(), suppressed={"stale": True}, **_artifacts())
        res = _engine(stored, stored).reproduce("run-1")
        assert res.status == "UNKNOWN"
        assert not res.ok

    def test_missing_artifacts_is_unknown(self):
        stored = {"record": _record(), "signals": None, "orders": [], "fills": [],
                      "trades": [], "equity_curve": [], "metrics": {}}
        res = _engine(stored, stored).reproduce("run-1")
        assert res.status == "UNKNOWN"

    def test_unknown_run_id(self):
        res = _engine(dict(record=_record(), **_artifacts()),
                      dict(record=_record(), **_artifacts())).reproduce("nope")
        assert res.status == "UNKNOWN"
