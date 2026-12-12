"""PR-02 / F01-F03 契约测试：异常层级 + alias 兼容 + log_event。"""
import json
import logging

import pytest

from quant.common import errors
from quant.common.errors import (
    DataError,
    DataLookAheadError,
    DataQualityError,
    ExecutionError,
    LookAheadViolation,
    PITViolation,
    QuantError,
    SnapshotError,
    SnapshotIntegrityError,
    SurvivorshipViolation,
)
from quant.common.logging import log_event


def test_all_exceptions_under_quant_error():
    for name in ("DataQualityError", "SnapshotIntegrityError", "PITViolation",
                 "DataLookAheadError", "LookAheadViolation", "SurvivorshipViolation",
                 "ReproducibilityError", "ContractViolation", "IntegrityFailure",
                 "UnknownState", "ConfigurationError"):
        assert issubclass(getattr(errors, name), QuantError), name


def test_branch_hierarchy():
    assert issubclass(DataQualityError, DataError)
    assert issubclass(SnapshotIntegrityError, DataError)
    assert issubclass(PITViolation, DataError)
    assert issubclass(DataLookAheadError, PITViolation)
    assert issubclass(LookAheadViolation, ExecutionError)


def test_snapshot_error_is_alias():
    assert SnapshotError is SnapshotIntegrityError


def test_legacy_exceptions_module_are_same_objects():
    import quant.exceptions as old
    for name in ("QuantError", "DataLookAheadError", "LookAheadViolation",
                 "DataQualityError", "ConfigurationError", "PITViolation",
                 "SnapshotIntegrityError", "SurvivorshipViolation",
                 "ReproducibilityError", "UnknownState"):
        assert getattr(old, name) is getattr(errors, name), name


def test_custom_exception_modules_still_catchable_via_new_hierarchy():
    from quant.data.snapshot import SnapshotError as SnapOld
    from quant.universe import UniverseViolation

    assert SnapOld is SnapshotIntegrityError
    assert issubclass(UniverseViolation, SurvivorshipViolation)
    with pytest.raises(SurvivorshipViolation):
        raise UniverseViolation("x")
    with pytest.raises(QuantError):
        raise SnapshotIntegrityError("checksum mismatch")


def test_snapshot_module_exports_canonical_exception():
    from quant.data import snapshot as snapshot_module

    assert snapshot_module.SnapshotIntegrityError is SnapshotIntegrityError
    assert snapshot_module.SnapshotError is SnapshotIntegrityError
    assert {"SnapshotError", "SnapshotIntegrityError"} <= set(snapshot_module.__all__)


def test_log_event_emits_structured_record(caplog):
    with caplog.at_level(logging.INFO, logger="quant"):
        log_event(level="error", module="pit_store", event="pit_violation",
                  run_id="BT-20260910-0001", simulation_time="2018-05-04T15:00:00",
                  entity_id="sh600519")
    rec = caplog.records[-1]
    payload = json.loads(rec.getMessage())
    for key in ("run_id", "module", "event", "simulation_time"):
        assert payload[key], key
    assert payload["entity_id"] == "sh600519"


def test_log_event_level_mapping_and_optional_fields(caplog):
    with caplog.at_level(logging.DEBUG, logger="quant"):
        log_event(level="warning", module="engine_v2", event="cancel",
                  max_wait_bars=10)
    assert caplog.records[-1].levelno == logging.WARNING
    payload = json.loads(caplog.records[-1].getMessage())
    assert payload["run_id"] is None and payload["simulation_time"] is None
