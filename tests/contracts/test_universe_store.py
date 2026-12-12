"""UniverseStore persistence and version contracts."""
from __future__ import annotations

from pathlib import Path

import pytest

from quant.store.universe_store import UniverseStore


def _write_members_csv(path: Path, rows: list[tuple[str, str | None]]) -> Path:
    lines = ["code,name"]
    lines.extend(code if name is None else f"{code},{name}" for code, name in rows)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_reimporting_members_counts_only_new_rows(tmp_path: Path) -> None:
    store = UniverseStore(str(tmp_path / "universe.db"))
    csv_path = _write_members_csv(
        tmp_path / "members.csv",
        [("000001", "Ping An"), ("000002", "Vanke")],
    )

    first_import = store.import_from_csv(
        universe_id="CSI300",
        universe_version="2018-Q1",
        csv_path=csv_path,
    )
    second_import = store.import_from_csv(
        universe_id="CSI300",
        universe_version="2018-Q1",
        csv_path=csv_path,
    )

    assert first_import == 2
    assert second_import == 0
    assert store.get_members("CSI300", "2018-Q1", "2018-02-01") == [
        "000001",
        "000002",
    ]


def test_list_universes_returns_latest_version_per_universe(tmp_path: Path) -> None:
    store = UniverseStore(str(tmp_path / "universe.db"))
    csv_path = _write_members_csv(tmp_path / "members.csv", [("000001", None)])
    store.import_from_csv(
        universe_id="CSI300",
        universe_version="2018-Q1",
        csv_path=csv_path,
    )
    store.import_from_csv(
        universe_id="CSI300",
        universe_version="2018-Q2",
        csv_path=csv_path,
    )

    assert store.list_universes() == [("CSI300", "2018-Q2")]


def test_member_effective_and_remove_dates_bound_membership(tmp_path: Path) -> None:
    store = UniverseStore(str(tmp_path / "universe.db"))
    csv_path = _write_members_csv(tmp_path / "members.csv", [("000001", None)])
    store.import_from_csv(
        universe_id="CSI300",
        universe_version="2018-Q1",
        csv_path=csv_path,
        effective_date="2018-01-01",
    )
    assert store.get_members("CSI300", "2018-Q1", "2017-12-31") == []
    assert store.get_members("CSI300", "2018-Q1", "2018-01-01") == ["000001"]

    assert store.remove_member(
        universe_id="CSI300",
        universe_version="2018-Q1",
        code="000001",
        remove_date="2019-01-01",
    )
    assert store.get_members("CSI300", "2018-Q1", "2018-12-31") == ["000001"]
    assert store.get_members("CSI300", "2018-Q1", "2019-01-01") == []
    assert not store.remove_member(
        universe_id="CSI300",
        universe_version="2018-Q1",
        code="000001",
        remove_date="2019-01-02",
    )


def test_version_queries_are_scoped_to_one_universe(tmp_path: Path) -> None:
    store = UniverseStore(str(tmp_path / "universe.db"))
    csv_path = _write_members_csv(
        tmp_path / "members.csv", [("000001", None), ("600000", None)]
    )
    store.import_from_csv(
        universe_id="CSI300", universe_version="2018-Q2", csv_path=csv_path
    )
    store.import_from_csv(
        universe_id="CSI500", universe_version="2018-Q1", csv_path=csv_path
    )

    assert store.get_universe_versions("CSI300") == ["2018-Q2"]
    assert store.get_members("CSI500", "2018-Q2", "2018-02-01") == []


def test_missing_csv_is_rejected(tmp_path: Path) -> None:
    store = UniverseStore(str(tmp_path / "universe.db"))
    missing_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError, match="Universe"):
        store.import_from_csv(
            universe_id="CSI300",
            universe_version="2018-Q1",
            csv_path=missing_path,
        )

    assert store.get_members("CSI300", "2018-Q1", "2018-02-01") == []


def test_blank_codes_are_skipped(tmp_path: Path) -> None:
    store = UniverseStore(str(tmp_path / "universe.db"))
    csv_path = _write_members_csv(
        tmp_path / "members.csv", [("000001", None), (" ", "Blank")]
    )

    imported = store.import_from_csv(
        universe_id="CSI300",
        universe_version="2018-Q1",
        csv_path=csv_path,
    )

    assert imported == 1
    assert store.get_members("CSI300", "2018-Q1", "2018-02-01") == ["000001"]
