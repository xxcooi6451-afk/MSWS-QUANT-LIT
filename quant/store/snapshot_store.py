"""data_snapshot 表的唯一写入/读取入口（IFC §6：DB 访问经 Store 白名单）。

P0 §2.2 规则：Snapshot 一次写入、永不修改；create 时登记 SQLite 元数据
（snapshot_id / dataset_name / dataset_version / source / created_at /
effective_start / effective_end / timezone / checksum / record_count）。
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from ..db import init_all


class SnapshotStore:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        init_all(self.db_path)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def register(self, snap: Any) -> None:
        """登记快照元数据（不可修改语义）。

        snapshot_id 已存在时：
          - 同 checksum → 幂等忽略（允许重复登记）；
          - 异 checksum  → 抛 ValueError（快照一次写入永不修改，重复登记
            不应携带不同的校验和，静默忽略会掩盖内容不一致）。
        """
        with self._conn() as conn:
            row = conn.execute(
                "SELECT checksum FROM data_snapshot WHERE snapshot_id = ?",
                (snap.snapshot_id,)).fetchone()
            if row is not None:
                if row["checksum"] == snap.checksum:
                    return
                raise ValueError(
                    f"快照 {snap.snapshot_id} 已登记为不同 checksum "
                    f"({snap.checksum[:8]}…)，违反不可修改语义，拒绝覆盖")
            conn.execute(
                """INSERT INTO data_snapshot
                (snapshot_id, dataset_name, dataset_version, source, created_at,
                 effective_start, effective_end, timezone, checksum, record_count)
                VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (snap.snapshot_id, snap.dataset_name, snap.dataset_version,
                 snap.source, snap.created_at, snap.effective_start,
                 snap.effective_end, snap.timezone, snap.checksum,
                 snap.record_count),
            )

    def get(self, snapshot_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM data_snapshot WHERE snapshot_id = ?",
                (snapshot_id,)).fetchone()
        return dict(row) if row else None

    def list_all(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM data_snapshot ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]
