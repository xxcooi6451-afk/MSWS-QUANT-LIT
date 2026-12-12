"""通达信概念库 CLI 的时点概率契约。"""
from __future__ import annotations

import json
from unittest.mock import patch

from quant.data.tdx_concept_store import TdxConceptStore
from scripts.tdx_build_concept_db import main


def _build_history(db_path) -> tuple[str, str]:
    with TdxConceptStore(db_path) as store:
        store.conn.execute(
            "INSERT INTO stock(code, market, name, board, updated_at) "
            "VALUES ('000001', 'sz', '平安银行', '', 't')"
        )
        store.conn.execute(
            "INSERT INTO concept"
            "(concept_id, name, kind, source, member_count, updated_at) "
            "VALUES ('GN:银行', '银行', 'GN', 'test', 1, 't')"
        )
        store.conn.execute(
            "INSERT INTO stock_concept(code, concept_id) "
            "VALUES ('000001', 'GN:银行')"
        )
        store.conn.commit()
        with patch(
            "quant.data.tdx_concept_store._now",
            return_value="2026-10-20T15:00:00Z",
        ):
            first = store.capture_current_snapshot(
                source_snapshot_at="2026-10-20T15:00:00Z"
            )
        store.conn.execute(
            "UPDATE concept SET name='银行新' WHERE concept_id='GN:银行'"
        )
        store.conn.commit()
        with patch(
            "quant.data.tdx_concept_store._now",
            return_value="2026-10-21T15:00:00Z",
        ):
            second = store.capture_current_snapshot(
                source_snapshot_at="2026-10-21T15:00:00Z"
            )
        store.conn.execute(
            "INSERT INTO zt_event(date, code, name, market, lbts, source) "
            "VALUES ('2026-10-20', '000001', '', 'sz', 1, 'test')"
        )
        store.conn.commit()
    return first["snapshot_id"], second["snapshot_id"]


def test_query_code_uses_the_same_point_in_time_membership_as_probability(
    tmp_path, capsys
):
    db_path = tmp_path / "concept.db"
    _, second_snapshot = _build_history(db_path)

    assert main([
        "--db", str(db_path),
        "--query-code", "000001",
        "--from-date", "2026-10-20",
        "--to-date", "2026-10-21",
    ]) == 0

    output = capsys.readouterr().out
    assert "membership=point_in_time" in output
    assert "as_of=2026-10-21" in output
    probability = json.loads(output[output.index("{\n"):])
    assert probability["membership_snapshot"]["snapshot_id"] == second_snapshot
    assert probability["concepts"][0]["name"] == "银行新"


def test_query_code_reports_missing_snapshot_without_current_fallback(
    tmp_path, capsys
):
    db_path = tmp_path / "missing.db"
    _build_history(db_path)
    with TdxConceptStore(db_path) as store:
        store.conn.execute(
            "INSERT INTO zt_event(date, code, name, market, lbts, source) "
            "VALUES ('2026-10-19', '000001', '', 'sz', 1, 'test')"
        )
        store.conn.commit()

    assert main([
        "--db", str(db_path),
        "--query-code", "000001",
        "--from-date", "2026-10-19",
        "--to-date", "2026-10-21",
    ]) == 2

    output = capsys.readouterr().out
    assert "2026-10-19" in output
    assert "historical membership is unknown" in output
