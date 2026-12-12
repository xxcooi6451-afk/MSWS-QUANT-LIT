"""M1 快照管理：SnapshotManager.create → SnapshotStore 登记 契约测试。

覆盖：
  - create(db_path=...) 后 data_snapshot 表可查
  - snapshot_id 重复登记不报错（INSERT OR IGNORE，幂等）
  - 登记的 checksum 与 manifest 一致
  - list_all 返回全部登记记录
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from quant.data import SnapshotLoader, SnapshotManager
from quant.store import SnapshotStore


def _mk_source(tmp_path):
    src = tmp_path / "src"
    (src / "market").mkdir(parents=True, exist_ok=True)
    (src / "market" / "daily.csv").write_text(
        "date,open,high,low,close,volume\n"
        "2018-01-02,100,102,99,101,1000000\n",
        encoding="utf-8")
    return src


class TestSnapshotStoreRegistration:
    def test_create_registers_into_sqlite(self, tmp_path):
        db = tmp_path / "q.db"
        mgr = SnapshotManager(root=tmp_path / "snaps", db_path=str(db))
        snap = mgr.create(snapshot_id="SNAP-M1-001",
                          source_dir=_mk_source(tmp_path),
                          dataset_name="测试集", dataset_version="v1",
                          record_count=1)
        row = SnapshotStore(db).get("SNAP-M1-001")
        assert row is not None
        assert row["snapshot_id"] == "SNAP-M1-001"
        assert row["dataset_name"] == "测试集"
        assert row["checksum"] == snap.checksum
        assert row["record_count"] == 1

    def test_no_db_path_still_works(self, tmp_path):
        mgr = SnapshotManager(root=tmp_path / "snaps")
        mgr.create(snapshot_id="SNAP-M1-002",
                          source_dir=_mk_source(tmp_path))
        assert SnapshotStore(tmp_path / "q.db").get("SNAP-M1-002") is None

    def test_duplicate_register_is_idempotent(self, tmp_path):
        db = tmp_path / "q.db"
        mgr = SnapshotManager(root=tmp_path / "snaps", db_path=str(db))
        snap = mgr.create(snapshot_id="SNAP-M1-003",
                          source_dir=_mk_source(tmp_path))
        store = SnapshotStore(db)
        store.register(snap)   # 重复登记不能炸
        store.register(snap)
        assert store.get("SNAP-M1-003") is not None

    def test_duplicate_register_different_checksum_raises(self, tmp_path):
        """同 snapshot_id 不同 checksum 的重复登记必须抛 ValueError（不可修改语义）。"""
        db = tmp_path / "q.db"
        mgr = SnapshotManager(root=tmp_path / "snaps", db_path=str(db))
        snap = mgr.create(snapshot_id="SNAP-M1-004",
                          source_dir=_mk_source(tmp_path))
        store = SnapshotStore(db)
        store.register(snap)
        field_names = ("snapshot_id", "dataset_name", "dataset_version",
                       "source", "created_at", "effective_start",
                       "effective_end", "timezone", "checksum", "record_count")
        altered = SimpleNamespace(**{k: getattr(snap, k) for k in field_names})
        altered.checksum = "deadbeefdeadbeef" + snap.checksum[16:]
        with pytest.raises(ValueError, match="(?i)checksum"):
            store.register(altered)
        assert store.get("SNAP-M1-004")["checksum"] == snap.checksum

    def test_list_all_returns_registered(self, tmp_path):
        db = tmp_path / "q.db"
        mgr = SnapshotManager(root=tmp_path / "snaps", db_path=str(db))
        for sid in ("SNAP-M1-A", "SNAP-M1-B"):
            mgr.create(snapshot_id=sid, source_dir=_mk_source(tmp_path))
        rows = SnapshotStore(db).list_all()
        ids = {r["snapshot_id"] for r in rows}
        assert {"SNAP-M1-A", "SNAP-M1-B"} <= ids

    def test_verify_still_blocks_tamper(self, tmp_path):
        """登记后 SnapshotManager.verify 依然校验 checksum（M1 闭环）。"""
        db = tmp_path / "q.db"
        mgr = SnapshotManager(root=tmp_path / "snaps", db_path=str(db))
        mgr.create(snapshot_id="SNAP-M1-T", source_dir=_mk_source(tmp_path))
        (mgr.path("SNAP-M1-T") / "market" / "daily.csv").write_text(
            "tampered", encoding="utf-8")
        loader = SnapshotLoader(root=tmp_path / "snaps")
        with pytest.raises(Exception, match="(?i)checksum"):
            loader.load("SNAP-M1-T")
