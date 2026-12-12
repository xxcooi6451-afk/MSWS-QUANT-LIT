"""涨停概念重合度 CLI 的历史成分披露与拒绝语义。"""
from __future__ import annotations

from quant.data.tdx_concept_store import TdxConceptStore
from scripts.tdx_zt_concept_overlap import main, write_summary


def test_overlap_cli_rejects_missing_snapshot_cleanly(tmp_path, capsys):
    db_path = tmp_path / "concept.db"
    with TdxConceptStore(db_path) as store:
        store.conn.execute(
            "INSERT INTO concept"
            "(concept_id, name, kind, source, member_count, updated_at) "
            "VALUES ('GN:银行', '银行', 'GN', 'test', 1, 't')"
        )
        store.conn.execute(
            "INSERT INTO stock_concept(code, concept_id) "
            "VALUES ('000001', 'GN:银行')"
        )
        store.conn.execute(
            "INSERT INTO zt_event(date, code, name, market, lbts, source) "
            "VALUES ('2026-10-20', '000001', '', 'sz', 1, 'test')"
        )
        store.conn.commit()
        store.capture_current_snapshot(
            source_snapshot_at="2026-10-21T15:00:00Z"
        )

    assert main([
        "--db", str(db_path),
        "--from-date", "2026-10-20",
        "--to-date", "2026-10-20",
        "--out", str(tmp_path / "out"),
        "--min-members", "1",
    ]) == 2

    output = capsys.readouterr().out
    assert "2026-10-20" in output
    assert "historical membership is unknown" in output


def test_overlap_summary_discloses_daily_membership_snapshots(tmp_path):
    output = tmp_path / "summary.md"
    write_summary(output, {
        "start": "2026-10-20",
        "end": "2026-10-20",
        "trade_days": 1,
        "membership_mode": "point_in_time",
        "membership_snapshots": [{
            "date": "2026-10-20",
            "snapshot_id": "tdx-test-snapshot",
            "source_snapshot_at": "2026-10-20T15:00:00.000000Z",
        }],
        "daily_leaders": [],
        "period_rank": [],
    })

    text = output.read_text(encoding="utf-8")
    assert "point_in_time" in text
    assert "tdx-test-snapshot" in text
    assert "2026-10-20T15:00:00.000000Z" in text
