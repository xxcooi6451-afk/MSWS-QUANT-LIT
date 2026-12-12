"""Sector database discovery contracts."""

from __future__ import annotations

from quant.store import sector_db


def test_concept_db_env_paths_use_priority_and_existing_files(
    tmp_path,
    monkeypatch,
):
    preferred = tmp_path / "preferred.db"
    fallback = tmp_path / "fallback.db"
    preferred.write_bytes(b"")
    fallback.write_bytes(b"")
    monkeypatch.setenv("VIBE_TDX_CONCEPT_DB", str(preferred))
    monkeypatch.setenv("VIBE_CONCEPT_DB_PATH", str(fallback))

    assert sector_db._concept_db_path() == preferred

    preferred.unlink()
    assert sector_db._concept_db_path() == fallback
