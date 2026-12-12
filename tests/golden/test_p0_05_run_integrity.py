"""P0-R2 §8 DoD 补测 + P0-05 端到端（run 入库 / 复现 / Integrity Gate）。"""
import json
import os
import sqlite3
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "deploy"))
sys.path.insert(0, os.path.join(ROOT, "tests", "golden"))

import core  # noqa: E402
from run_golden import (  # noqa: E402
    DATASET,
    SCENARIO,
    load_bars,
    parameter_hash,
    sha256_file,
)

from quant.events import check_partial_order  # noqa: E402
from quant.exceptions import DataLookAheadError, LookAheadViolation  # noqa: E402
from quant.run_service import evaluate_run, reproduce, submit_run  # noqa: E402
from quant.store.pit_store import PITDatasetView  # noqa: E402
from quant.store.run_store import RunStore, load_payload  # noqa: E402

PIT_DDL = """
CREATE TABLE pit_record (
    entity_id TEXT, attribute TEXT, value REAL, observation_time TEXT,
    announcement_time TEXT, available_time TEXT NOT NULL,
    ingestion_time TEXT, source_id TEXT, version INT,
    PRIMARY KEY (entity_id, attribute, observation_time, version))
"""


def _pit_query(conn, entity_id, observation_time, as_of):
    return conn.execute(
        "SELECT * FROM pit_record WHERE entity_id=?"
        " AND observation_time=? AND available_time<=?"
        " ORDER BY available_time DESC, announcement_time DESC,"
        " version DESC, ingestion_time DESC LIMIT 1",
        (entity_id, observation_time, as_of)).fetchone()


def test_pit_revision():
    conn = sqlite3.connect(":memory:")
    conn.execute(PIT_DDL)
    conn.execute("INSERT INTO pit_record VALUES ('e','r',10.0,'2018-03-31',"
                 "'2018-04-20','2018-04-20T08:00:00','2018-04-20T08:01:00','src',1)")
    conn.execute("INSERT INTO pit_record VALUES ('e','r',12.0,'2018-03-31',"
                 "'2018-04-20','2018-07-15T08:00:00','2018-07-15T08:01:00','src',2)")
    row = _pit_query(conn, "e", "2018-03-31", "2018-05-01T00:00:00")
    assert row[2] == 10.0
    row = _pit_query(conn, "e", "2018-03-31", "2018-08-01T00:00:00")
    assert row[2] == 12.0
    conn.close()


def test_pit_as_of():
    conn = sqlite3.connect(":memory:")
    conn.execute(PIT_DDL)
    conn.execute("INSERT INTO pit_record VALUES ('e','r',10.0,'2018-03-31',"
                 "'2018-04-20','2018-04-20T08:00:00','2018-04-20T08:01:00','src',1)")
    assert _pit_query(conn, "e", "2018-03-31", "2018-04-19T23:59:59") is None
    assert _pit_query(conn, "e", "2018-03-31", "2018-04-20T08:00:00") is not None
    conn.close()


def test_universe_delisting():
    members = [
        {"code": "A", "listing_date": "2010-01-01", "delisting_date": "2018-06-30"},
        {"code": "B", "listing_date": "2010-01-01", "delisting_date": None},
        {"code": "C", "listing_date": "2019-02-01", "delisting_date": None},
    ]

    def get_members(date):
        return [m["code"] for m in members
                if m["listing_date"] <= date
                and (m["delisting_date"] is None or m["delisting_date"] > date)]

    assert set(get_members("2018-01-01")) == {"A", "B"}
    assert set(get_members("2018-12-31")) == {"B"}
    assert set(get_members("2019-03-01")) == {"B", "C"}


def test_lookahead_rejects_same_bar():
    with pytest.raises(LookAheadViolation):
        check_partial_order("2026-01-05T15:00:00", "2026-01-05T15:00:00",
                            "2026-01-05T15:00:00", "2026-01-05T15:00:00")
    view = PITDatasetView([])
    with pytest.raises(DataLookAheadError):
        view.check_as_of("2026-01-06", "2026-01-05T15:00:00")


def _meta(db_path):
    return {
        "strategy_id": "ma_cross", "strategy_version": "1.0.0",
        "snapshot_id": "SNAP-GOLDEN-SH600519-2018",
        "universe_id": "UNIV-ALL-A",
        "universe_version": "UNIV-2026Q1",
        "parameter_hash": parameter_hash(SCENARIO),
        "dataset_sha256": sha256_file(DATASET),
    }


def _scn():
    sc = dict(SCENARIO)
    sc["random_seed"] = 0
    sc["execution_timing"] = "next_open"
    return sc


def test_reproducibility(tmp_path):
    store = RunStore(str(tmp_path / "runs.db"))
    bars = load_bars()
    sc = _scn()
    rid = submit_run(store, sc, bars, _meta(store.db_path), core.signals_ma)
    assert rid.startswith("BT-")
    errs = reproduce(store, rid, sc, bars)
    assert errs == []
    assert store.get_run(rid)["integrity_status"] != "NOT_REPRODUCIBLE"


def test_run_end_to_end_gate_verified(tmp_path):
    store = RunStore(str(tmp_path / "runs.db"))
    bars = load_bars()
    sc = _scn()
    rid = submit_run(store, sc, bars, _meta(store.db_path), core.signals_ma)
    assert reproduce(store, rid, sc, bars) == []
    result = evaluate_run(store, rid)
    assert result["verdict"] == "PASS"
    assert result["integrity_status"] == "VERIFIED"
    assert result["score"] == 100.0
    assert store.get_run(rid)["integrity_status"] == "VERIFIED"


def test_run_payload_matches_next_open_golden(tmp_path):
    store = RunStore(str(tmp_path / "runs.db"))
    bars = load_bars()
    rid = submit_run(store, _scn(), bars, _meta(store.db_path), core.signals_ma)
    payload = load_payload(store.db_path, rid)
    with open(os.path.join(ROOT, "tests", "golden", "expected", "next_open.json"),
              encoding="utf-8") as f:
        golden = json.load(f)
    assert payload["trades"] == golden["trades"]
    assert payload["equity_curve"] == golden["equity_curve"]


def test_tampered_payload_flagged_not_reproducible(tmp_path):
    store = RunStore(str(tmp_path / "runs.db"))
    bars = load_bars()
    sc = _scn()
    rid = submit_run(store, sc, bars, _meta(store.db_path), core.signals_ma)
    payload = load_payload(store.db_path, rid)
    payload["trades"][0]["price"] += 1.0
    from quant.store.run_store import save_payload
    save_payload(store.db_path, rid, payload)
    errs = reproduce(store, rid, sc, bars)
    assert errs
    assert store.get_run(rid)["integrity_status"] == "NOT_REPRODUCIBLE"
    result = evaluate_run(store, rid)
    assert result["verdict"] == "FAIL"


def test_gate_unknown_without_snapshot(tmp_path):
    # ACC §8：证据缺失（snapshot_id 无法确认）→ UNKNOWN ≠ PASS，转人工；
    # 不是 FAIL（无违规证据），也不得计软分项分数。
    store = RunStore(str(tmp_path / "runs.db"))
    bars = load_bars()
    meta = _meta(store.db_path)
    meta["snapshot_id"] = "UNKNOWN"
    rid = submit_run(store, _scn(), bars, meta, core.signals_ma)
    result = evaluate_run(store, rid)
    assert result["verdict"] == "UNKNOWN"
    assert result["integrity_status"] == "UNKNOWN"
    assert result["score"] is None
    # 落库规范化：UNKNOWN 内存 score=None，DB 落 0.0（db.py parse_score 前端兼容占位，
    # 与硬 FAIL 的 0.0 区分靠 integrity_status 字段）
    assert store.get_run(rid)["integrity_status"] == "UNKNOWN"
    assert store.get_run(rid)["integrity_score"] == 0.0
