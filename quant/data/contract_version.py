"""Versioned data contracts (plan 5.3 item 4).

Data contracts change over time (new columns, renamed fields, dtype fixes).
This module makes each change explicit and machine-checkable:

* :class:`DataContract` describes the expected schema at a version;
* :func:`compare_contracts` classifies a change as ``identical`` /
  ``compatible`` / ``breaking``;
* :class:`ContractRegistry` refuses to register a breaking change unless the
  caller opts in, and rejects version regressions;
* :func:`validate_frame` checks a real pandas frame against a contract.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import pandas as pd


class ContractError(Exception):
    """Base error for contract handling."""


class ContractViolation(ContractError):
    """A breaking contract change was attempted without opting in."""


class UnknownContractError(ContractError):
    """Requested contract name/version is not registered."""


class CompatibilityLevel(StrEnum):
    """Outcome of comparing two contract versions."""

    IDENTICAL = "identical"
    COMPATIBLE = "compatible"
    BREAKING = "breaking"


@dataclass(frozen=True)
class FieldSpec:
    """One column of a data contract."""

    name: str
    dtype: str = "float"  # float | int | str | datetime | bool
    required: bool = True
    nullable: bool = False
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "required": self.required,
            "nullable": self.nullable,
            "description": self.description,
        }


@dataclass(frozen=True)
class DataContract:
    """Schema of one dataset at a specific semantic version."""

    name: str
    version: str
    fields: tuple[FieldSpec, ...]
    description: str = ""

    def __post_init__(self) -> None:
        parse_version(self.version)  # fail fast on malformed versions
        names = [spec.name for spec in self.fields]
        if len(names) != len(set(names)):
            raise ContractError(f"duplicate field names in contract {self.name!r}")

    @property
    def field_names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.fields)

    def field(self, name: str) -> FieldSpec | None:
        for spec in self.fields:
            if spec.name == name:
                return spec
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "fields": [spec.to_dict() for spec in self.fields],
        }


@dataclass(frozen=True)
class CompatibilityReport:
    """Result of :func:`compare_contracts`."""

    level: CompatibilityLevel
    breaking_changes: list[str] = field(default_factory=list)
    additive_changes: list[str] = field(default_factory=list)
    version_bump: str = ""

    @property
    def compatible(self) -> bool:
        return self.level is not CompatibilityLevel.BREAKING

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level.value,
            "compatible": self.compatible,
            "breaking_changes": list(self.breaking_changes),
            "additive_changes": list(self.additive_changes),
            "version_bump": self.version_bump,
        }


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``major.minor.patch`` into a comparable tuple."""
    parts = str(version).strip().split(".")
    if len(parts) != 3 or not all(part.isdigit() for part in parts):
        raise ContractError(f"invalid semantic version: {version!r}")
    return int(parts[0]), int(parts[1]), int(parts[2])


def _bump_kind(old: str, new: str) -> str:
    old_tuple, new_tuple = parse_version(old), parse_version(new)
    if new_tuple <= old_tuple:
        return "none"
    if new_tuple[0] != old_tuple[0]:
        return "major"
    if new_tuple[1] != old_tuple[1]:
        return "minor"
    return "patch"


def compare_contracts(old: DataContract, new: DataContract) -> CompatibilityReport:
    """Classify the change from ``old`` to ``new``."""
    if old.name != new.name:
        raise ContractError(
            f"cannot compare contracts with different names: {old.name!r} vs {new.name!r}"
        )

    breaking: list[str] = []
    additive: list[str] = []

    old_fields = {spec.name: spec for spec in old.fields}
    new_fields = {spec.name: spec for spec in new.fields}

    for name, spec in old_fields.items():
        if name not in new_fields:
            breaking.append(f"field removed: {name}")
            continue
        updated = new_fields[name]
        if updated.dtype != spec.dtype:
            breaking.append(
                f"dtype changed: {name} ({spec.dtype} -> {updated.dtype})"
            )
        if spec.nullable and not updated.nullable:
            breaking.append(f"nullability tightened: {name}")
        if updated.required and not spec.required:
            additive.append(f"field became required: {name}")

    for name, spec in new_fields.items():
        if name in old_fields:
            continue
        if spec.required and not spec.nullable:
            breaking.append(f"required field added: {name}")
        else:
            additive.append(f"optional field added: {name}")

    bump = _bump_kind(old.version, new.version)
    if not breaking and not additive:
        level = CompatibilityLevel.IDENTICAL
    elif breaking:
        level = CompatibilityLevel.BREAKING
    else:
        level = CompatibilityLevel.COMPATIBLE

    return CompatibilityReport(
        level=level,
        breaking_changes=breaking,
        additive_changes=additive,
        version_bump=bump,
    )


_PANDAS_DTYPES = {
    "float": "number",
    "int": "integer",
    "str": "string",
    "datetime": "datetime",
    "bool": "boolean",
}


def _dtype_matches(series: pd.Series, dtype: str) -> bool:
    kind = _PANDAS_DTYPES.get(dtype)
    if kind is None:
        return True
    if kind == "number":
        return bool(pd.api.types.is_numeric_dtype(series))
    if kind == "integer":
        return bool(pd.api.types.is_integer_dtype(series))
    if kind == "string":
        return bool(pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series))
    if kind == "datetime":
        return bool(pd.api.types.is_datetime64_any_dtype(series))
    if kind == "boolean":
        return bool(pd.api.types.is_bool_dtype(series))
    return True


def validate_frame(frame: pd.DataFrame, contract: DataContract) -> list[str]:
    """Return a list of violations of ``frame`` against ``contract``."""
    problems: list[str] = []
    for spec in contract.fields:
        if spec.name not in frame.columns:
            if spec.required:
                problems.append(f"missing required column: {spec.name}")
            continue
        series = frame[spec.name]
        if not _dtype_matches(series, spec.dtype):
            problems.append(
                f"dtype mismatch for {spec.name}: expected {spec.dtype}, "
                f"got {series.dtype}"
            )
        if not spec.nullable and bool(series.isna().any()):
            problems.append(f"null values in non-nullable column: {spec.name}")
    return problems


def contract_from_frame(
    name: str,
    version: str,
    frame: pd.DataFrame,
    *,
    description: str = "",
) -> DataContract:
    """Infer a contract from an existing frame (dtypes + nullability)."""
    fields: list[FieldSpec] = []
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_bool_dtype(series):
            dtype = "bool"
        elif pd.api.types.is_integer_dtype(series):
            dtype = "int"
        elif pd.api.types.is_numeric_dtype(series):
            dtype = "float"
        elif pd.api.types.is_datetime64_any_dtype(series):
            dtype = "datetime"
        else:
            dtype = "str"
        fields.append(
            FieldSpec(
                name=str(column),
                dtype=dtype,
                required=True,
                nullable=bool(series.isna().any()),
            )
        )
    return DataContract(
        name=name, version=version, fields=tuple(fields), description=description
    )


class ContractRegistry:
    """Keeps the version history of contracts and guards compatibility."""

    def __init__(self) -> None:
        self._contracts: dict[str, list[DataContract]] = {}

    def register(
        self, contract: DataContract, *, allow_breaking: bool = False
    ) -> CompatibilityReport:
        """Register a contract, refusing breaking changes and regressions."""
        history = self._contracts.setdefault(contract.name, [])
        if not history:
            history.append(contract)
            return CompatibilityReport(level=CompatibilityLevel.IDENTICAL)

        latest = history[-1]
        if parse_version(contract.version) <= parse_version(latest.version):
            raise ContractError(
                f"version regression for {contract.name!r}: "
                f"{contract.version} <= {latest.version}"
            )

        report = compare_contracts(latest, contract)
        if report.level is CompatibilityLevel.BREAKING and not allow_breaking:
            raise ContractViolation(
                f"breaking change for {contract.name!r} {latest.version} -> "
                f"{contract.version}: " + "; ".join(report.breaking_changes)
            )
        history.append(contract)
        return report

    def latest(self, name: str) -> DataContract | None:
        history = self._contracts.get(name)
        return history[-1] if history else None

    def history(self, name: str) -> list[str]:
        return [contract.version for contract in self._contracts.get(name, [])]

    def get(self, name: str, version: str | None = None) -> DataContract:
        history = self._contracts.get(name)
        if not history:
            raise UnknownContractError(f"unknown contract: {name!r}")
        if version is None:
            return history[-1]
        for contract in history:
            if contract.version == version:
                return contract
        raise UnknownContractError(
            f"unknown version {version!r} for contract {name!r}; "
            f"known: {[c.version for c in history]}"
        )

    def names(self) -> list[str]:
        return sorted(self._contracts)


def _ohlcv_contract() -> DataContract:
    return DataContract(
        name="bars.ohlcv",
        version="1.0.0",
        description="日频 OHLCV 行情（index=date）",
        fields=(
            FieldSpec("open", "float"),
            FieldSpec("high", "float"),
            FieldSpec("low", "float"),
            FieldSpec("close", "float"),
            FieldSpec("volume", "float"),
        ),
    )


def _factor_panel_contract() -> DataContract:
    return DataContract(
        name="factor.panel",
        version="1.0.0",
        description="因子宽表（index=date, columns=symbol，float 值）",
        fields=(FieldSpec("value", "float", required=False, description="宽表值列语义"),),
    )


DEFAULT_REGISTRY = ContractRegistry()
DEFAULT_REGISTRY.register(_ohlcv_contract())
DEFAULT_REGISTRY.register(_factor_panel_contract())


def get_contract(name: str, version: str | None = None) -> DataContract:
    """Look up a contract in :data:`DEFAULT_REGISTRY`."""
    return DEFAULT_REGISTRY.get(name, version)


def register_contract(
    contract: DataContract, *, allow_breaking: bool = False
) -> CompatibilityReport:
    """Register a contract in :data:`DEFAULT_REGISTRY`."""
    return DEFAULT_REGISTRY.register(contract, allow_breaking=allow_breaking)


__all__ = [
    "ContractError",
    "ContractViolation",
    "UnknownContractError",
    "CompatibilityLevel",
    "FieldSpec",
    "DataContract",
    "CompatibilityReport",
    "ContractRegistry",
    "DEFAULT_REGISTRY",
    "parse_version",
    "compare_contracts",
    "validate_frame",
    "contract_from_frame",
    "get_contract",
    "register_contract",
]
