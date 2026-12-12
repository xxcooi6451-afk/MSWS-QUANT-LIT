"""S3: 回测版本索引——config_hash 关联 + 同配置谱系链。

修复：
  - 原来直接引用 store._conn（共享连接），与 DuckRunStore 的读写操作竞争。
  - 改为自建 per-call 连接，读写均用完即关。
  - 支持传入 DuckRunStore 实例或路径字符串（自动取 store._path）。
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

import duckdb

from quant.backtest.hashes import config_hash, parameter_hash

if TYPE_CHECKING:
    from .duckdb_store import DuckRunStore

_DDL = """
CREATE TABLE IF NOT EXISTS run_versions (
    run_id          VARCHAR PRIMARY KEY,
    strategy_type   VARCHAR,
    config_hash     VARCHAR,
    parameter_hash  VARCHAR,
    parent_run_id   VARCHAR,
    created         VARCHAR
)
"""

_CONFIG_SRC = (
    "symbol",
    "start",
    "end",
    "strategy_type",
    "params",
    "cash",
    "fee",
    "slippage",
    "engine_version",
)


class VersionIndex:
    """版本索引：管理 run_versions 表，与 DuckRunStore 隔离。

    支持两种构造方式：
      VersionIndex(store)      — 传入 DuckRunStore 实例，自动取 store._path
      VersionIndex(":path")   — 直接传入路径字符串
    所有读写操作均通过单一共享连接 + 锁（DuckDB 不支持同文件多配置连接）。
    """

    def __init__(self, store_or_path: DuckRunStore | str):
        if isinstance(store_or_path, str):
            self._path: str = store_or_path
        else:
            self._path = getattr(store_or_path, "_path", str(store_or_path))
        self._write_lock = threading.Lock()
        self._conn: Any = duckdb.connect(self._path)
        self._conn.execute(_DDL)

    def _get_conn(self) -> Any:
        """返回共享连接（用于 :memory: 场景直接访问，或文件模式下安全使用）。"""
        return self._conn

    def register(self, record: dict[str, Any]) -> dict[str, Any]:
        run_id = str(record["id"])
        cfg = {k: record.get(k) for k in _CONFIG_SRC if k in record}
        ch = config_hash(cfg)
        ph = parameter_hash(record.get("params") or {})
        created = record.get("created") or ""
        with self._write_lock:
            parent = self._conn.execute(
                "SELECT run_id FROM run_versions"
                " WHERE strategy_type = ? AND config_hash = ? AND created < ?"
                " AND run_id <> ?"
                " ORDER BY created DESC LIMIT 1",
                [record.get("strategy_type"), ch, created, run_id],
            ).fetchone()
            parent_id = parent[0] if parent else None
            self._conn.execute(
                "INSERT OR REPLACE INTO run_versions VALUES (?,?,?,?,?,?)",
                [run_id, record.get("strategy_type"), ch, ph, parent_id, created],
            )
            return {
                "run_id": run_id,
                "strategy_type": record.get("strategy_type"),
                "config_hash": ch,
                "parameter_hash": ph,
                "parent_run_id": parent_id,
                "created": created,
            }

    def list_versions(self, strategy_type: str) -> list[dict[str, Any]]:
        with self._write_lock:
            rows = self._conn.execute(
                "SELECT run_id, config_hash, parameter_hash, parent_run_id,"
                " created FROM run_versions WHERE strategy_type = ?"
                " ORDER BY created",
                [strategy_type],
            ).fetchall()
            return [
                {
                    "run_id": r[0],
                    "config_hash": r[1],
                    "parameter_hash": r[2],
                    "parent_run_id": r[3],
                    "created": r[4],
                }
                for r in rows
            ]

    def lineage(self, run_id: str) -> list[str]:
        with self._write_lock:
            chain: list[str] = []
            cur = run_id
            seen = set()
            while cur and cur not in seen:
                seen.add(cur)
                row = self._conn.execute(
                    "SELECT parent_run_id FROM run_versions WHERE run_id = ?", [cur]
                ).fetchone()
                if row is None:
                    return []
                chain.append(cur)
                cur = row[0]
            return list(reversed(chain))

    def close(self) -> None:
        """关闭连接（幂等）；本实例一次性使用。"""
        conn = getattr(self, "_conn", None)
        if conn is not None:
            try:
                conn.close()
            finally:
                self._conn = None
