"""P1 契约测试：存量 pit_record.available_time 一次性回填脚本。

场景：有公告缺 available → 派生补齐；REALTIME 双空 → 不动；
已有显式 available → 不动；dry-run 不写库；派生失败拒绝半写入。
"""
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from backfill_pit_available_time import backfill  # noqa: E402

_DDL = """
CREATE TABLE pit_record (
    record_id TEXT PRIMARY KEY, entity_id TEXT NOT NULL,
    observation_time TEXT NOT NULL, announcement_time TEXT NOT NULL,
    available_time TEXT NOT NULL, ingestion_time TEXT NOT NULL,
    value_json TEXT NOT NULL, version INTEGER NOT NULL)
"""
# 2024-05-17 周五；2024-05-16 周四；2024-05-20 周一（2024 年真实口径）
_ROWS = [
    # (id, entity, obs, ann, avail, expect_after)
    ("r_intraday", "A", "2024-03-31", "2024-05-16 10:00:00", "", "2024-05-16 15:00:00"),
    ("r_afterclose", "B", "2024-03-31", "2024-05-17 18:00:00", "", "2024-05-20 09:00:00"),
    ("r_realtime", "C", "2024-05-20 09:31:00", "", "", ""),          # REALTIME：不动
    ("r_explicit", "D", "2024-03-31", "2024-05-16 10:00:00",
     "2024-05-16 15:00:00", "2024-05-16 15:00:00"),                 # 已有显式值：不动
]


@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "pit.db"
    conn = sqlite3.connect(str(path))
    conn.execute(_DDL)
    conn.executemany(
        "INSERT INTO pit_record VALUES (?,?,?,?,?, '2024-05-01 00:00:00','\"X\"',1)",
        [r[:5] for r in _ROWS])
    conn.commit()
    conn.close()
    return path


def _avail(path, record_id):
    conn = sqlite3.connect(str(path))
    v = conn.execute("SELECT available_time FROM pit_record WHERE record_id=?",
                     (record_id,)).fetchone()[0]
    conn.close()
    return v


def test_backfill_derives_and_preserves(db):
    stats = backfill(db)
    assert stats["scanned"] == 2 and stats["updated"] == 2 and stats["failed"] == 0
    assert _avail(db, "r_intraday") == "2024-05-16 15:00:00"
    assert _avail(db, "r_afterclose") == "2024-05-20 09:00:00"
    assert _avail(db, "r_realtime") == ""                            # REALTIME 豁免
    assert _avail(db, "r_explicit") == "2024-05-16 15:00:00"         # 显式值不改写


def test_dry_run_writes_nothing(db):
    stats = backfill(db, dry_run=True)
    assert stats["scanned"] == 2 and stats["updated"] == 0
    assert _avail(db, "r_intraday") == ""
    assert _avail(db, "r_afterclose") == ""


def test_idempotent_second_run(db):
    backfill(db)
    stats = backfill(db)
    assert stats["scanned"] == 0 and stats["updated"] == 0


def test_bad_announcement_fails_without_partial_write(db):
    conn = sqlite3.connect(str(db))
    conn.execute(
        "INSERT INTO pit_record VALUES ('r_bad','E','2024-03-31','not-a-date','',"
        "'2024-05-01 00:00:00','\"X\"',1)")
    conn.commit()
    conn.close()
    stats = backfill(db)
    assert stats["failed"] == 1
    assert _avail(db, "r_intraday") == ""     # 有失败 → 整批不写入
    assert _avail(db, "r_bad") == ""
