"""个股↔概念 SQLite 库契约。"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from quant.data.tdx_concept_store import ConceptSnapshotNotFound, TdxConceptStore


def _set_current_members(store, members, *, concept_name="银行"):
    store.conn.execute("DELETE FROM stock_concept")
    store.conn.execute("DELETE FROM concept")
    store.conn.execute("DELETE FROM stock")
    store.conn.execute(
        "INSERT INTO concept(concept_id, name, kind, source, member_count, updated_at) "
        "VALUES ('GN:银行', ?, 'GN', 'test', ?, 't')",
        (concept_name, len(members)),
    )
    for code in members:
        store.conn.execute(
            "INSERT INTO stock(code, market, name, board, updated_at) "
            "VALUES (?, 'sz', ?, '', 't')",
            (code, f"股票{code}"),
        )
        store.conn.execute(
            "INSERT INTO stock_concept(code, concept_id) VALUES (?, 'GN:银行')",
            (code,),
        )
    store.conn.commit()


def _capture_at(store, source_snapshot_at):
    with patch(
        "quant.data.tdx_concept_store._now",
        return_value=source_snapshot_at,
    ):
        return store.capture_current_snapshot(
            source_snapshot_at=source_snapshot_at
        )


def test_point_in_time_membership_is_immutable_and_idempotent(tmp_path):
    with TdxConceptStore(tmp_path / "pit.db") as store:
        _set_current_members(store, ["000001", "000002"])
        first = _capture_at(store, "2026-10-20T15:00:00Z")
        _set_current_members(store, ["000001", "000003"], concept_name="银行新")
        second = _capture_at(store, "2026-10-21T15:00:00Z")
        repeated = _capture_at(store, "2026-10-21T16:00:00Z")

        assert first["snapshot_id"] != second["snapshot_id"]
        assert repeated["snapshot_id"] == second["snapshot_id"]
        assert repeated["created"] is False
        assert store.conn.execute(
            "SELECT COUNT(*) FROM concept_snapshot"
        ).fetchone()[0] == 2

        old_concepts = store.concepts_of_at("000002", "2026-10-20")
        assert [item["name"] for item in old_concepts] == ["银行"]
        assert old_concepts[0]["snapshot_id"] == first["snapshot_id"]
        assert [item["code"] for item in store.members_of_at(
            "GN:银行", "2026-10-20"
        )] == ["000001", "000002"]

        new_concepts = store.concepts_of_at("000003", "2026-10-21")
        assert [item["name"] for item in new_concepts] == ["银行新"]
        assert store.concepts_of_at("000002", "2026-10-21") == []


def test_point_in_time_membership_does_not_fall_back_to_current(tmp_path):
    with TdxConceptStore(tmp_path / "pit-unknown.db") as store:
        _set_current_members(store, ["000001"])
        _capture_at(store, "2026-10-20T15:00:00Z")

        with pytest.raises(ConceptSnapshotNotFound, match="2026-10-19"):
            store.concepts_of_at("000001", "2026-10-19")
        with pytest.raises(ConceptSnapshotNotFound, match="2026-10-19"):
            store.members_of_at("GN:银行", "2026-10-19")


def test_current_concepts_accept_generator_kinds(tmp_path):
    with TdxConceptStore(tmp_path / "current-generator.db") as store:
        _set_current_members(store, ["000001"])
        rows = store.concepts_of(
            "000001", kinds=(kind for kind in ("GN",))
        )
        assert [row["concept_id"] for row in rows] == ["GN:银行"]


def test_point_in_time_concepts_accept_generator_kinds(tmp_path):
    with TdxConceptStore(tmp_path / "pit-generator.db") as store:
        _set_current_members(store, ["000001"])
        _capture_at(store, "2026-10-20T15:00:00Z")
        rows = store.concepts_of_at(
            "000001", "2026-10-20", kinds=(kind for kind in ("GN",))
        )
        assert [row["concept_id"] for row in rows] == ["GN:银行"]


def test_point_in_time_membership_rejects_late_recorded_observation(tmp_path):
    with TdxConceptStore(tmp_path / "pit-availability.db") as store:
        _set_current_members(store, ["000001", "000002"])
        available = _capture_at(store, "2026-11-22T06:01:59Z")
        store.conn.execute(
            "INSERT INTO concept_snapshot_observation"
            "(snapshot_id, source_snapshot_at, recorded_at, source) "
            "VALUES (?, '2026-11-18T13:21:06.000000Z', "
            "'2026-11-24T03:56:10.000000Z', 'tdx')",
            (available["snapshot_id"],),
        )
        store.conn.commit()

        with pytest.raises(ConceptSnapshotNotFound, match="2026-11-19"):
            store.snapshot_at("2026-11-19")

        current = store.snapshot_at("2026-11-23")
        assert current["snapshot_id"] == available["snapshot_id"]
        assert current["source_snapshot_at"] == (
            "2026-11-22T06:01:59.000000Z"
        )


def test_point_in_time_membership_handles_non_consecutive_identical_content(tmp_path):
    with TdxConceptStore(tmp_path / "pit-restored.db") as store:
        _set_current_members(store, ["000001", "000002"])
        first = _capture_at(store, "2026-10-20T15:00:00Z")
        _set_current_members(store, ["000001", "000003"], concept_name="银行新")
        _capture_at(store, "2026-10-21T15:00:00Z")
        _set_current_members(store, ["000001", "000002"])
        restored = _capture_at(store, "2026-10-22T15:00:00Z")

        assert restored["snapshot_id"] == first["snapshot_id"]
        assert restored["created"] is False
        current = store.snapshot_at("2026-10-22")
        assert current["snapshot_id"] == first["snapshot_id"]
        assert current["source_snapshot_at"] == "2026-10-22T15:00:00.000000Z"
        assert [item["code"] for item in store.members_of_at(
            "GN:银行", "2026-10-22"
        )] == ["000001", "000002"]
        assert store.concepts_of_at("000003", "2026-10-22") == []
        assert store.concepts_of_at("000002", "2026-10-21") == []


def test_rebuild_automatically_captures_full_snapshot(tmp_path):
    cache = tmp_path / "tdx" / "T0002" / "hq_cache"
    cache.mkdir(parents=True)
    (cache / "infoharbor_ex.code").write_text(
        "000001|平安银行\n", encoding="gbk"
    )
    (cache / "infoharbor_block.dat").write_text(
        "#GN_银行\n0#000001\n", encoding="gbk"
    )

    with TdxConceptStore(tmp_path / "rebuild.db") as store:
        stats = store.rebuild_from_tdx(tmp_path / "tdx")

        assert stats["snapshot_id"].startswith("tdx-")
        assert stats["snapshot_created"] is True
        concepts = store.concepts_of_at("000001", "2099-01-01")
        assert [item["concept_id"] for item in concepts] == ["GN:银行"]


@pytest.mark.skipif(
    not Path(r"D:\tdx\T0002\hq_cache\infoharbor_block.dat").is_file(),
    reason="tdx infoharbor_block missing",
)
def test_rebuild_and_query(tmp_path):
    db = tmp_path / "tdx_concept.db"
    with TdxConceptStore(db) as store:
        stats = store.rebuild_from_tdx(r"D:\tdx")
        assert stats["stocks"] > 1000
        assert stats["concepts"] > 100
        assert stats["memberships"] > 1000
        # 茅台应有若干 GN
        concepts = store.concepts_of("600519", kinds=["GN"])
        assert isinstance(concepts, list)
        # 成分反查
        if concepts:
            members = store.members_of(concepts[0]["concept_id"])
            assert any(m["code"] == "600519" for m in members)


def test_ingest_zt_and_probability(tmp_path):
    db = tmp_path / "c.db"
    with TdxConceptStore(db) as store:
        store.conn.execute(
            "INSERT INTO stock(code, market, name, board, updated_at) "
            "VALUES ('000001','sz','平安银行','','t')"
        )
        store.conn.execute(
            "INSERT INTO concept"
            "(concept_id, name, kind, source, member_count, updated_at) "
            "VALUES ('GN:银行','银行','GN','test',2,'t')"
        )
        store.conn.execute(
            "INSERT INTO stock_concept(code, concept_id) VALUES ('000001','GN:银行')"
        )
        store.conn.execute(
            "INSERT INTO stock_concept(code, concept_id) VALUES ('600000','GN:银行')"
        )
        store.conn.execute(
            "INSERT INTO stock(code, market, name, board, updated_at) "
            "VALUES ('600000','sh','浦发','','t')"
        )
        store.conn.commit()
        # fake zt csv
        csv_path = tmp_path / "zt.csv"
        csv_path.write_text(
            "date,code,name,market,lbts,source\n"
            "2026-10-20,000001,平安银行,sz,1,lday\n"
            "2026-10-21,600000,浦发,sh,1,lday\n",
            encoding="utf-8",
        )
        assert store.ingest_zt_csv(csv_path) == 2
        rates = store.concept_zt_rates(
            start="2026-10-19", end="2026-10-22", kind="GN",
            min_members=1, max_members=100,
            membership_mode="current",
        )
        assert rates and rates[0].name == "银行"
        assert rates[0].zt_days == 2
        prob = store.stock_zt_probability(
            "000001", start="2026-10-19", end="2026-10-22", kind="GN",
            membership_mode="current",
        )
        assert prob["own_zt_days"] == 1
        assert prob["concepts"][0]["name"] == "银行"


def test_zt_concept_overlap_ranks_shared_concept(tmp_path):
    """两只涨停股共挂概念A，仅一只挂概念B → A 重合度更高。"""
    db = tmp_path / "ov.db"
    with TdxConceptStore(db) as store:
        for code, name in (("000001", "甲"), ("000002", "乙")):
            store.conn.execute(
                "INSERT INTO stock(code, market, name, board, updated_at) "
                "VALUES (?, 'sz', ?, '', 't')",
                (code, name),
            )
        store.conn.execute(
            "INSERT INTO concept"
            "(concept_id, name, kind, source, member_count, updated_at) "
            "VALUES ('GN:共有','共有','GN','t',10,'t')"
        )
        store.conn.execute(
            "INSERT INTO concept"
            "(concept_id, name, kind, source, member_count, updated_at) "
            "VALUES ('GN:独有','独有','GN','t',10,'t')"
        )
        for code in ("000001", "000002"):
            store.conn.execute(
                "INSERT INTO stock_concept(code, concept_id) VALUES (?, 'GN:共有')",
                (code,),
            )
        store.conn.execute(
            "INSERT INTO stock_concept(code, concept_id) VALUES ('000001', 'GN:独有')"
        )
        for code in ("000001", "000002"):
            store.conn.execute(
                "INSERT INTO zt_event(date, code, name, market, lbts, source) "
                "VALUES ('2026-10-20', ?, '', 'sz', 1, 't')",
                (code,),
            )
        store.conn.commit()
        ranked = store.zt_concept_overlap(
            "2026-10-20", kind="GN", min_members=1, max_members=100,
            membership_mode="current",
        )
        assert ranked[0]["name"] == "共有"
        assert ranked[0]["overlap_count"] == 2
        assert ranked[0]["overlap_ratio"] == 1.0
        assert ranked[1]["name"] == "独有"
        assert ranked[1]["overlap_count"] == 1


def test_probability_queries_use_snapshots_for_every_event_date(tmp_path):
    with TdxConceptStore(tmp_path / "pit-probability.db") as store:
        _set_current_members(store, ["000001", "000002"])
        first = _capture_at(store, "2026-10-20T15:00:00Z")
        _set_current_members(
            store, ["000001", "000003"], concept_name="银行新"
        )
        second = _capture_at(store, "2026-10-21T15:00:00Z")
        _set_current_members(
            store, ["000001", "000004"], concept_name="当前银行"
        )
        store.conn.executemany(
            "INSERT INTO zt_event(date, code, name, market, lbts, source) "
            "VALUES (?, ?, '', 'sz', 1, 'test')",
            [("2026-10-20", "000002"), ("2026-10-21", "000003")],
        )
        store.conn.commit()

        old_overlap = store.zt_concept_overlap(
            "2026-10-20", min_members=1, max_members=100
        )
        assert old_overlap[0]["name"] == "银行"
        assert old_overlap[0]["snapshot_id"] == first["snapshot_id"]
        assert old_overlap[0]["membership_mode"] == "point_in_time"

        ranged = store.zt_concept_overlap_range(
            "2026-10-20", "2026-10-21", min_members=1, max_members=100
        )
        assert [row["name"] for row in ranged["daily_top"]] == ["银行", "银行新"]
        assert [row["snapshot_id"] for row in ranged["daily_top"]] == [
            first["snapshot_id"], second["snapshot_id"]
        ]
        assert ranged["membership_mode"] == "point_in_time"
        assert len(ranged["membership_snapshots"]) == 2

        rates = store.concept_zt_rates(
            start="2026-10-20",
            end="2026-10-21",
            min_members=1,
            max_members=100,
        )
        assert len(rates) == 1
        assert rates[0].name == "银行新"
        assert rates[0].zt_days == 2
        assert rates[0].snapshot_ids == (
            first["snapshot_id"], second["snapshot_id"]
        )

        probability = store.stock_zt_probability(
            "000001", start="2026-10-20", end="2026-10-21"
        )
        assert probability["membership_mode"] == "point_in_time"
        assert probability["membership_snapshot"]["snapshot_id"] == (
            second["snapshot_id"]
        )
        assert probability["concepts"][0]["name"] == "银行新"
        assert probability["concepts"][0]["zt_days"] == 2
        assert len(probability["window_snapshots"]) == 2


def test_probability_queries_reject_any_missing_historical_snapshot(tmp_path):
    with TdxConceptStore(tmp_path / "pit-probability-missing.db") as store:
        _set_current_members(store, ["000001"])
        _capture_at(store, "2026-10-21T15:00:00Z")
        store.conn.executemany(
            "INSERT INTO zt_event(date, code, name, market, lbts, source) "
            "VALUES (?, '000001', '', 'sz', 1, 'test')",
            [("2026-10-20",), ("2026-10-21",)],
        )
        store.conn.commit()

        with pytest.raises(ConceptSnapshotNotFound, match="2026-10-20"):
            store.zt_concept_overlap(
                "2026-10-20", min_members=1, max_members=100
            )
        with pytest.raises(ConceptSnapshotNotFound, match="2026-10-20"):
            store.zt_concept_overlap_range(
                "2026-10-20", "2026-10-21", min_members=1, max_members=100
            )
        with pytest.raises(ConceptSnapshotNotFound, match="2026-10-20"):
            store.concept_zt_rates(
                start="2026-10-20",
                end="2026-10-21",
                min_members=1,
                max_members=100,
            )
        with pytest.raises(ConceptSnapshotNotFound, match="2026-10-20"):
            store.stock_zt_probability(
                "000001", start="2026-10-20", end="2026-10-21"
            )
