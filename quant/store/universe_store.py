"""quant/store/universe_store.py

P1-A1：Universe 成员持久化 + 外部指数导入（IFC §3.2 / P0 §4 扩展）。

P0 状态：universe_member 表仅建不填（UniverseEngine 唯一成分来源）。
P1：支持从外部指数（CSI 300 / CSI 500 等）导入成分。

设计原则：
  - 写入：import_from_csv() → INSERT OR IGNORE（幂等）
  - 查询：UniverseEngine.get_members() 通过此 Store 获取成分
  - 历史：同一 universe_id + universe_version 对应某一时点快照
"""
import csv
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from ..db import init_all


@dataclass(frozen=True)
class UniverseMember:
    """成分成员记录。"""
    universe_id: str
    universe_version: str
    code: str
    effective_date: str      # 该成分在该日期起生效
    remove_date: str | None  # None = 当前仍有效


class UniverseStore:
    """Universe 成员持久化（SQLite）。

    PR-S3-WAL: __init__ 委托 init_all() —— 与 SnapshotStore 行为一致。
    """

    def __init__(self, db_path: str):
        self.db_path = db_path
        init_all(self.db_path)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def import_from_csv(self,
                        universe_id: str,
                        universe_version: str,
                        csv_path: str | Path,
                        effective_date: str = "2018-01-01") -> int:
        """从 CSV 导入成分（幂等：INSERT OR IGNORE）。

        CSV 格式：code,name（仅 code 列必需）
        Returns: 导入记录数

        用法示例：
            store.import_from_csv(
                universe_id="CSI300",
                universe_version="2018-Q1",
                csv_path="data/csi300_2018q1.csv",
                effective_date="2018-01-02")
        """
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Universe 成分 CSV 不存在: {path}")

        imported = 0
        conn = self._connect()
        try:
            conn.execute("BEGIN")
            with path.open(encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    code = row["code"].strip()
                    if not code:
                        continue
                    cursor = conn.execute(
                        "INSERT OR IGNORE INTO universe_member "
                        "(universe_id, universe_version, code, effective_date, remove_date) "
                        "VALUES (?,?,?,?,?)",
                        (universe_id, universe_version, code,
                         effective_date, None))
                    imported += cursor.rowcount
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        else:
            return imported
        finally:
            conn.close()

    def get_members(self,
                    universe_id: str,
                    universe_version: str,
                    date: str) -> list[str]:
        """查询某日期的成分列表（去重）。"""
        conn = self._connect()
        try:
            rows = conn.execute(
                """SELECT DISTINCT code FROM universe_member
                   WHERE universe_id = ?
                     AND universe_version = ?
                     AND effective_date <= ?
                     AND (remove_date IS NULL OR remove_date > ?)
                   ORDER BY code""",
                (universe_id, universe_version, date, date)).fetchall()
            return [str(r[0]) for r in rows]
        finally:
            conn.close()

    def get_universe_versions(self, universe_id: str) -> list[str]:
        """列举某 universe_id 的所有版本。"""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT DISTINCT universe_version FROM universe_member "
                "WHERE universe_id = ? ORDER BY universe_version",
                (universe_id,)).fetchall()
            return [str(r[0]) for r in rows]
        finally:
            conn.close()

    def list_universes(self) -> list[tuple[str, str]]:
        """列举所有 universe（id, latest_version）。"""
        conn = self._connect()
        try:
            rows = conn.execute(
                """SELECT universe_id, universe_version,
                          MAX(universe_version) as latest_version
                   FROM universe_member
                   GROUP BY universe_id
                   ORDER BY universe_id""").fetchall()
            return [(str(r[0]), str(r[1])) for r in rows]
        finally:
            conn.close()

    def remove_member(self, universe_id: str, universe_version: str,
                      code: str, remove_date: str) -> bool:
        """标记成分移除（软删除）。"""
        conn = self._connect()
        try:
            cur = conn.execute(
                """UPDATE universe_member SET remove_date=?
                   WHERE universe_id=? AND universe_version=?
                     AND code=? AND (remove_date IS NULL OR remove_date > ?)""",
                (remove_date, universe_id, universe_version, code, remove_date))
            conn.commit()
            return bool(cur.rowcount > 0)
        finally:
            conn.close()
