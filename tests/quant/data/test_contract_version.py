"""Versioned data-contract contracts (plan 5.3 item 4)."""
from __future__ import annotations

import pandas as pd
import pytest

from quant.data.contract_version import (
    CompatibilityLevel,
    ContractError,
    ContractRegistry,
    ContractViolation,
    DataContract,
    FieldSpec,
    UnknownContractError,
    compare_contracts,
    contract_from_frame,
    get_contract,
    parse_version,
    validate_frame,
)


def _contract(version: str, *fields: FieldSpec, name: str = "bars.ohlcv") -> DataContract:
    return DataContract(name=name, version=version, fields=tuple(fields))


BASE_FIELDS = (
    FieldSpec("open", "float"),
    FieldSpec("close", "float"),
)


# -- version parsing ---------------------------------------------------------


def test_parse_version_accepts_semver_and_rejects_garbage():
    assert parse_version("1.2.3") == (1, 2, 3)
    for bad in ("1.2", "v1.2.3", "1.2.x", ""):
        with pytest.raises(ContractError):
            parse_version(bad)


def test_duplicate_field_names_are_rejected():
    with pytest.raises(ContractError):
        _contract("1.0.0", FieldSpec("open"), FieldSpec("open"))


# -- comparison --------------------------------------------------------------


def test_identical_contracts_report_identical():
    report = compare_contracts(_contract("1.0.0", *BASE_FIELDS), _contract("1.0.0", *BASE_FIELDS))
    assert report.level is CompatibilityLevel.IDENTICAL
    assert report.compatible is True
    assert report.breaking_changes == []


def test_optional_field_addition_is_compatible():
    new = _contract("1.1.0", *BASE_FIELDS, FieldSpec("volume", "float", required=False))
    report = compare_contracts(_contract("1.0.0", *BASE_FIELDS), new)
    assert report.level is CompatibilityLevel.COMPATIBLE
    assert report.compatible is True
    assert report.version_bump == "minor"
    assert any("volume" in change for change in report.additive_changes)


def test_required_field_addition_is_breaking():
    new = _contract("2.0.0", *BASE_FIELDS, FieldSpec("volume", "float"))
    report = compare_contracts(_contract("1.0.0", *BASE_FIELDS), new)
    assert report.level is CompatibilityLevel.BREAKING
    assert report.compatible is False
    assert any("required field added" in change for change in report.breaking_changes)
    assert report.version_bump == "major"


def test_removed_field_is_breaking():
    report = compare_contracts(
        _contract("1.0.0", *BASE_FIELDS),
        _contract("2.0.0", FieldSpec("open", "float")),
    )
    assert report.level is CompatibilityLevel.BREAKING
    assert any("field removed: close" in change for change in report.breaking_changes)


def test_dtype_change_is_breaking():
    report = compare_contracts(
        _contract("1.0.0", *BASE_FIELDS),
        _contract("2.0.0", FieldSpec("open", "str"), FieldSpec("close", "float")),
    )
    assert report.level is CompatibilityLevel.BREAKING
    assert any("dtype changed" in change for change in report.breaking_changes)


def test_tightening_nullability_is_breaking_but_relaxing_is_not():
    nullable = _contract("1.0.0", FieldSpec("open", "float", nullable=True))
    strict = _contract("2.0.0", FieldSpec("open", "float", nullable=False))
    assert compare_contracts(nullable, strict).level is CompatibilityLevel.BREAKING

    relaxed = _contract("2.0.0", FieldSpec("open", "float", nullable=True))
    assert compare_contracts(strict, relaxed).compatible is True


def test_comparing_different_contract_names_raises():
    with pytest.raises(ContractError):
        compare_contracts(
            _contract("1.0.0", *BASE_FIELDS, name="a"),
            _contract("1.0.0", *BASE_FIELDS, name="b"),
        )


# -- frame validation --------------------------------------------------------


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": [1.0, 2.0],
            "high": [1.5, 2.5],
            "low": [0.5, 1.5],
            "close": [1.2, 2.2],
            "volume": [100.0, 200.0],
        }
    )


def test_default_ohlcv_contract_validates_clean_frame():
    contract = get_contract("bars.ohlcv")
    assert contract.version == "1.0.0"
    assert validate_frame(_frame(), contract) == []


def test_validate_frame_reports_missing_dtype_and_nulls():
    contract = get_contract("bars.ohlcv")
    broken = _frame().drop(columns=["volume"])
    broken["close"] = broken["close"].astype(str)
    broken.loc[0, "open"] = None

    problems = validate_frame(broken, contract)
    assert any("missing required column: volume" in p for p in problems)
    assert any("dtype mismatch for close" in p for p in problems)
    assert any("null values in non-nullable column: open" in p for p in problems)


def test_nullable_field_allows_nulls():
    contract = _contract("1.0.0", FieldSpec("open", "float", nullable=True))
    frame = pd.DataFrame({"open": [1.0, None]})
    assert validate_frame(frame, contract) == []


def test_contract_from_frame_infers_dtypes_and_nullability():
    frame = pd.DataFrame(
        {
            "close": [1.0, 2.0],
            "volume": [10, 20],
            "symbol": ["a", "b"],
            "listed": pd.to_datetime(["2023-01-01", "2023-01-02"]),
            "active": [True, False],
            "note": ["x", None],
        }
    )
    contract = contract_from_frame("inferred", "1.0.0", frame)
    dtypes = {spec.name: spec.dtype for spec in contract.fields}
    assert dtypes == {
        "close": "float",
        "volume": "int",
        "symbol": "str",
        "listed": "datetime",
        "active": "bool",
        "note": "str",
    }
    nullable = {spec.name: spec.nullable for spec in contract.fields}
    assert nullable["note"] is True
    assert nullable["close"] is False
    assert validate_frame(frame, contract) == []


# -- registry ----------------------------------------------------------------


def test_registry_guards_breaking_changes_and_regressions():
    registry = ContractRegistry()
    first = _contract("1.0.0", *BASE_FIELDS)
    assert registry.register(first).level is CompatibilityLevel.IDENTICAL
    assert registry.history("bars.ohlcv") == ["1.0.0"]

    compatible = _contract("1.1.0", *BASE_FIELDS, FieldSpec("volume", required=False))
    assert registry.register(compatible).level is CompatibilityLevel.COMPATIBLE
    assert registry.latest("bars.ohlcv") is compatible

    breaking = _contract("2.0.0", FieldSpec("open", "float"))
    with pytest.raises(ContractViolation):
        registry.register(breaking)
    assert registry.history("bars.ohlcv") == ["1.0.0", "1.1.0"]

    report = registry.register(breaking, allow_breaking=True)
    assert report.level is CompatibilityLevel.BREAKING
    assert registry.history("bars.ohlcv") == ["1.0.0", "1.1.0", "2.0.0"]

    with pytest.raises(ContractError):
        registry.register(_contract("1.2.0", *BASE_FIELDS))


def test_registry_get_and_unknown_lookup():
    registry = ContractRegistry()
    registry.register(_contract("1.0.0", *BASE_FIELDS))
    assert registry.get("bars.ohlcv", "1.0.0").version == "1.0.0"
    assert registry.get("bars.ohlcv").version == "1.0.0"
    assert registry.names() == ["bars.ohlcv"]
    with pytest.raises(UnknownContractError):
        registry.get("nope")
    with pytest.raises(UnknownContractError):
        registry.get("bars.ohlcv", "9.9.9")


def test_default_registry_ships_core_contracts():
    assert get_contract("bars.ohlcv").name == "bars.ohlcv"
    panel = get_contract("factor.panel")
    assert panel.version == "1.0.0"
    assert panel.field("value") is not None
