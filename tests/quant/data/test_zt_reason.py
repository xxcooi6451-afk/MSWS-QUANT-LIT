"""zt_reason 旁路表：幂等写入与查询。"""

from __future__ import annotations

from quant.data.tdx_concept_store import TdxConceptStore


def test_upsert_and_query_zt_reason(tmp_path):
    db = tmp_path / "c.db"
    store = TdxConceptStore(db)
    try:
        store.upsert_zt_reason(
            "2026-11-17", "000521", reason="冰箱出口", theme="家电出海", source="manual"
        )
        store.upsert_zt_reason(
            "2026-11-17",
            "000521",
            reason="冰箱出口加码",
            theme="家电出海",
            source="manual",
        )
        store.conn.commit()
        assert store.count_zt_reasons("2026-11-17") == 1
        row = store.reason_of("2026-11-17", "000521")
        assert row is not None
        assert row["theme"] == "家电出海"
        assert "加码" in row["reason"]
        rows = store.reasons_on("2026-11-17")
        assert len(rows) == 1
    finally:
        store.close()


def test_ingest_zt_reason_csv(tmp_path):
    csv_path = tmp_path / "zt_reason_20261117.csv"
    csv_path.write_text(
        "date,code,reason,theme,source\n"
        "2026-11-17,000521,冰箱,家电,file\n"
        "2026-11-17,000707,算力租赁,算力,file\n",
        encoding="utf-8-sig",
    )
    store = TdxConceptStore(tmp_path / "c.db")
    try:
        n = store.ingest_zt_reason_csv(csv_path)
        assert n == 2
        assert store.count_zt_reasons("2026-11-17") == 2
    finally:
        store.close()
