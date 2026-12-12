"""IFC-R3 §2.1 / V2.1-P0 F06+F24：PIT 查询契约。

用 in-memory sqlite 冻结终版查询语义（与 PITStore.query 完全一致）：
WHERE available_time <= as_of
  AND (announcement_time IS NULL OR announcement_time = '' OR announcement_time <= as_of)
ORDER BY announcement_time DESC, version DESC, ingestion_time DESC
LIMIT 1
"""
import sqlite3

import pytest

DDL = """
CREATE TABLE pit_record (
    record_id TEXT PRIMARY KEY, entity_id TEXT NOT NULL,
    observation_time TEXT NOT NULL, announcement_time TEXT NOT NULL,
    available_time TEXT NOT NULL, ingestion_time TEXT NOT NULL,
    value_json TEXT NOT NULL, version INTEGER NOT NULL,
    supersedes TEXT, is_correction INTEGER DEFAULT 0,
    source_id TEXT, confidence REAL);
"""

QUERY = """
SELECT record_id FROM pit_record
WHERE entity_id = ? AND observation_time = ? AND available_time <= ?
  AND (announcement_time IS NULL OR announcement_time = '' OR announcement_time <= ?)
ORDER BY announcement_time DESC, version DESC, ingestion_time DESC
LIMIT 1
"""

ENTITY, OBS = "sh600519", "2018-06-30"

ROWS = [
    # record_id, available, announcement, version, ingestion —— V1 最早可用
    ("v1", "2018-08-20T08:00:00", "2018-08-19T18:00:00", 1, "2018-08-20T08:00:01"),
    # V2 修正：公告时间不变，available 更晚
    ("v2", "2018-08-21T08:00:00", "2018-08-19T18:00:00", 2, "2018-08-21T08:00:01"),
    # V3 再修正
    ("v3", "2018-08-22T08:00:00", "2018-08-19T18:00:00", 3, "2018-08-22T08:00:01"),
]


def _db():
    conn = sqlite3.connect(":memory:")
    conn.execute(DDL)
    for rid, avail, ann, ver, ing in ROWS:
        conn.execute(
            "INSERT INTO pit_record VALUES (?,?,?,?,?,?,?,?,NULL,0,'src',1.0)",
            (rid, ENTITY, OBS, ann, avail, ing, "{}", ver))
    return conn


def test_as_of_sees_only_available_records():
    conn = _db()
    # as_of 在 v1 可用后、v2 可用前 → 只能看到 v1（version 最大但不可用 ≠ 可见）
    as_of = "2018-08-20T12:00:00"
    row = conn.execute(QUERY, (ENTITY, OBS, as_of, as_of)).fetchone()
    assert row[0] == "v1"


def test_as_of_after_correction_sees_latest_available():
    conn = _db()
    as_of = "2018-08-22T09:00:00"
    row = conn.execute(QUERY, (ENTITY, OBS, as_of, as_of)).fetchone()
    assert row[0] == "v3"


def test_as_of_before_any_available_returns_none():
    conn = _db()
    as_of = "2018-08-19T23:59:59"
    row = conn.execute(QUERY, (ENTITY, OBS, as_of, as_of)).fetchone()
    assert row is None


def test_announcement_alone_does_not_make_record_visible():
    """公告发生但 available 未到的记录不得进入决策（铁律2）。"""
    conn = _db()
    # 公告 8-19 已发生，但 available 最早 8-20：8-20 00:00 查询应无结果
    as_of = "2018-08-20T00:00:00"
    row = conn.execute(QUERY, (ENTITY, OBS, as_of, as_of)).fetchone()
    assert row is None


def test_pit_view_lookahead_raises():
    """PITDatasetView.as_of > simulation_time 必须抛 DataLookAheadError（IFC §2.2）。

    PITDatasetView 已实现于 quant/store/pit_store.py。
    """
    from quant.exceptions import DataLookAheadError  # noqa: E402
    from quant.store.pit_store import PITDatasetView  # noqa: E402

    view = PITDatasetView([])
    # as_of="2026-01-06" > simulation_time="2026-01-05T15:00:00"
    # 字符串比较在此有效：date-only 与 datetime 混用仍遵守时间偏序
    with pytest.raises(DataLookAheadError):
        view.check_as_of("2026-01-06", "2026-01-05T15:00:00")


# ── F24 六用例（任务书 §17 / §4.2，PITStore 实测） ────────────────────────────

import json as _json  # noqa: E402

from quant.common.errors import DataLookAheadError as _LookAhead  # noqa: E402
from quant.common.errors import PITViolation as _PITViolation  # noqa: E402
from quant.db import init_all as _init_all  # noqa: E402
from quant.store.pit_store import PITRecord as _Rec  # noqa: E402
from quant.store.pit_store import PITStore as _Store  # noqa: E402
from quant.store.pit_store import pit_query  # noqa: E402


def _store(tmp_path):
    db = str(tmp_path / "pit.db")
    _init_all(db)
    return _Store(db)


def _rec(rid, *, ann="2018-08-19T18:00:00", avail="2018-08-20T08:00:00",
         version=1, ing="2018-08-20T08:00:01", supersedes=None):
    return _Rec(
        record_id=rid, entity_id="sh600519",
        observation_time="2018-06-30", announcement_time=ann,
        available_time=avail, ingestion_time=ing,
        value_json=_json.dumps({"v": version}), version=version,
        supersedes=supersedes, source_id="src", confidence=1.0)


def test_announcement_after_as_of_not_visible(tmp_path):
    """双条件①：available <= as_of 但 announcement > as_of → 不可见。"""
    s = _store(tmp_path)
    s.insert(_rec("late_ann", ann="2018-08-25T18:00:00", avail="2018-08-20T08:00:00"))
    assert s.query("sh600519", "2018-06-30", "2018-08-22T09:00:00",
                   "2018-08-22T09:00:00") is None


def test_announcement_visible_once_both_conditions_hold(tmp_path):
    """双条件②：available 与 announcement 都 <= as_of → 可见。"""
    s = _store(tmp_path)
    s.insert(_rec("ok", ann="2018-08-19T18:00:00", avail="2018-08-20T08:00:00"))
    rec = s.query("sh600519", "2018-06-30", "2018-08-20T08:00:00",
                  "2018-08-20T08:00:00")
    assert rec is not None and rec.record_id == "ok"


def test_same_announcement_version_tiebreak(tmp_path):
    """同公告时间：version 大者胜（即便其 available_time 更早）。"""
    s = _store(tmp_path)
    # v_early 可用更早但 version 小；v_late 可用晚但同为已见公告、version 大
    s.insert(_rec("v_early", avail="2018-08-21T08:00:00", version=1))
    s.insert(_rec("v_late", avail="2018-08-22T08:00:00", version=2))
    rec = s.query("sh600519", "2018-06-30", "2018-08-23T09:00:00",
                  "2018-08-23T09:00:00")
    assert rec is not None and rec.record_id == "v_late" and rec.version == 2


def test_ingestion_is_only_a_stable_tiebreak(tmp_path):
    """announcement/version 完全相同时按 ingestion 稳定 tie-break（禁乱序）。"""
    s = _store(tmp_path)
    s.insert(_rec("ingA", version=2, ing="2018-08-22T08:00:01"))
    s.insert(_rec("ingB", version=2, ing="2018-08-22T08:00:05"))
    rec = s.query("sh600519", "2018-06-30", "2018-08-23T09:00:00",
                  "2018-08-23T09:00:00")
    assert rec is not None and rec.record_id == "ingB"


def test_as_of_beyond_simulation_time_fails_hard(tmp_path):
    """as_of > simulation_time → PITViolation（DataLookAheadError 为子类）。"""
    s = _store(tmp_path)
    s.insert(_rec("x"))
    with pytest.raises(_PITViolation):
        s.query("sh600519", "2018-06-30", "2020-01-01", "2018-09-01T00:00:00")
    with pytest.raises(_LookAhead):
        s.get_latest("sh600519", "2020-01-01", "2018-09-01T00:00:00")


def test_supersedes_does_not_penetrate_as_of(tmp_path):
    """修订记录 announcement > as_of 时旧版仍可见：supersedes 不穿透 as_of。"""
    s = _store(tmp_path)
    s.insert(_rec("orig", ann="2018-08-19T18:00:00", avail="2018-08-20T08:00:00"))
    s.insert(_rec("fix", ann="2018-08-30T10:00:00", avail="2018-08-30T11:00:00",
                  version=2, supersedes="orig"))
    # as_of 在修订公告前：仍看到 orig
    rec = s.query("sh600519", "2018-06-30", "2018-08-25T09:00:00",
                  "2018-08-25T09:00:00")
    assert rec is not None and rec.record_id == "orig"
    # as_of 在修订公告后：看到 fix
    rec2 = s.query("sh600519", "2018-06-30", "2018-09-01T09:00:00",
                   "2018-09-01T09:00:00")
    assert rec2 is not None and rec2.record_id == "fix"


def test_module_level_pit_query_matches_store(tmp_path):
    """模块级 pit_query 与 PITStore.query 语义一致（任务书 §4.2 稳定接口）。"""
    s = _store(tmp_path)
    s.insert(_rec("mq"))
    rec = pit_query("sh600519", "2018-06-30", "2018-08-20T08:00:00", store=s)
    assert rec is not None and rec.record_id == "mq"
    # 缺 store 与 db_path → PITViolation（禁隐式全局库）
    with pytest.raises(_PITViolation):
        pit_query("sh600519", "2018-06-30", "2018-08-20T08:00:00")
