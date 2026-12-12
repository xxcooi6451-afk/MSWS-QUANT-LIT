"""M6: DuckDB 回测结果存储层（分析查询向，替代散 JSON 读取）。

修复：
  - 原来共用 self._conn，并发调用 insert_run 时 DuckDB 单写者模型冲突。
    改为单一共享连接（读写均用）+ 写锁序列化所有写操作。
  - DuckDB 的并发模型是单写者，读可并发但写必须串行。
    单一连接 + 锁是最安全的选择。
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import duckdb

_DDL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id          VARCHAR PRIMARY KEY,
    symbol          VARCHAR,
    start_date      VARCHAR,
    end_date        VARCHAR,
    strategy        VARCHAR,
    strategy_type   VARCHAR,
    engine_version  VARCHAR,
    data_source     VARCHAR,
    total_return    DOUBLE,
    sharpe          DOUBLE,
    max_drawdown    DOUBLE,
    win_rate        DOUBLE,
    created         VARCHAR,
    params_json     VARCHAR,
    metrics_json    VARCHAR,
    nav_json        VARCHAR,
    bench_json      VARCHAR,
    trades_json     VARCHAR
)
"""


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


class _ReadOnlyConnection:
    """Application-level guard for pooled SELECT-only handles."""

    def __init__(self, connection: Any):
        self._connection = connection

    def execute(self, query: str, parameters: list[Any] | None = None) -> Any:
        normalized = str(query).lstrip().upper()
        if not normalized.startswith("SELECT"):
            raise RuntimeError("read connection only allows SELECT statements")
        if parameters is None:
            return self._connection.execute(query)
        return self._connection.execute(query, parameters)

    @property
    def description(self) -> Any:
        return self._connection.description


class DuckRunStore:
    """DuckDB 嵌入式回测结果存储。

    单一共享连接（读写均通过）+ 写锁序列化所有写操作。
    适用于：测试（:memory:）、本地开发（文件路径）。
    并发写入时会串行化，但不会冲突或崩溃。
    """

    def __init__(self, path: str = ":memory:", max_read_connections: int = 2):
        self._path = path
        self._write_lock = threading.Lock()
        self._read_lock = threading.Lock()
        self._read_connections: list[Any] = []
        self._read_index = 0
        self._max_read_connections = max(0, int(max_read_connections))
        self._conn = duckdb.connect(path)
        self._conn.execute(_DDL)
        if path != ":memory:" and self._max_read_connections:
            self._read_connections = [
                duckdb.connect(path) for _ in range(self._max_read_connections)
            ]

    def _get_read_connection(self) -> Any:
        if self._path == ":memory:" or self._max_read_connections == 0:
            return self._conn
        with self._read_lock:
            if len(self._read_connections) < self._max_read_connections:
                # DuckDB requires all connections to one file to share the
                # same configuration; SELECT-only methods own these handles.
                conn = duckdb.connect(self._path)
                self._read_connections.append(conn)
                return _ReadOnlyConnection(conn)
            conn = self._read_connections[
                self._read_index % len(self._read_connections)]
            self._read_index += 1
            return _ReadOnlyConnection(conn)

    def pool_stats(self) -> dict[str, int]:
        with self._read_lock:
            return {
                "read_connections": len(self._read_connections),
                "max_read_connections": self._max_read_connections,
            }

    def close(self) -> None:
        with self._read_lock:
            connections = self._read_connections
            self._read_connections = []
        for conn in connections:
            conn.close()
        self._conn.close()

    def insert_run(self, record: dict[str, Any]) -> str:
        run_id = str(record["id"])
        metrics = record.get("metrics") or {}
        with self._write_lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [str(run_id), record.get("symbol"), record.get("start"),
                 record.get("end"), record.get("strategy"),
                 record.get("strategy_type"), record.get("engine_version"),
                 record.get("data_source"),
                 metrics.get("total_return"), metrics.get("sharpe"),
                 metrics.get("max_drawdown"), metrics.get("win_rate"),
                 record.get("created"), _dumps(record.get("params") or {}),
                 _dumps(metrics), _dumps(record.get("nav") or []),
                 _dumps(record.get("bench") or []),
                 _dumps(record.get("trades") or [])],
            )
        return str(run_id)

    _ALLOWED_ORDER = {"sharpe", "total_return", "max_drawdown",
                      "win_rate", "created", "start_date"}

    def list_runs(self, *, strategy_type: str | None = None, symbol: str | None = None,
                  start_after: str | None = None, order_by: str = "sharpe", desc: bool = True,
                  limit: int = 200, offset: int = 0) -> list[dict[str, Any]]:
        if order_by not in self._ALLOWED_ORDER:
            raise ValueError(f"非法排序字段: {order_by}")
        sql = ("SELECT run_id, symbol, start_date, end_date, strategy,"
               " strategy_type, engine_version, sharpe, total_return,"
               " max_drawdown, win_rate, created FROM runs WHERE 1=1")
        args: list[Any] = []
        if strategy_type:
            sql += " AND strategy_type = ?"
            args.append(strategy_type)
        if symbol:
            sql += " AND symbol = ?"
            args.append(symbol)
        if start_after:
            sql += " AND start_date >= ?"
            args.append(start_after)
        sql += f" ORDER BY {order_by} {'DESC' if desc else 'ASC'}"
        sql += " LIMIT ? OFFSET ?"
        args += [limit, offset]
        read_conn = self._get_read_connection()
        rows = read_conn.execute(sql, args).fetchall()
        cols = [d[0] for d in read_conn.description]
        out: list[dict[str, Any]] = []
        for row in rows:
            r = dict(zip(cols, row, strict=False))
            out.append({
                "id": r["run_id"], "symbol": r["symbol"],
                "start": r["start_date"], "end": r["end_date"],
                "strategy": r["strategy"],
                "strategy_type": r["strategy_type"],
                "engine_version": r["engine_version"],
                "created": r["created"],
                "metrics": {"sharpe": r["sharpe"],
                            "total_return": r["total_return"],
                            "max_drawdown": r["max_drawdown"],
                            "win_rate": r["win_rate"]},
            })
        return out

    def ingest_legacy_dir(self, runs_dir: str) -> tuple[int, int]:
        """导入 deploy/runs 风格目录下的 *.json（跳过 *.attribution.json 与损坏文件）。"""
        n, skipped = 0, 0
        for p in sorted(Path(runs_dir).glob("*.json")):
            if p.name.endswith(".attribution.json"):
                continue
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
                self.insert_run(rec)
                n += 1
            except Exception:
                skipped += 1
        return n, skipped

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        read_conn = self._get_read_connection()
        row = read_conn.execute(
            "SELECT * FROM runs WHERE run_id = ?", [run_id]).fetchone()
        if row is None:
            return None
        cols = [d[0] for d in read_conn.description]
        r = dict(zip(cols, row, strict=False))
        return {
            "id": r["run_id"], "symbol": r["symbol"],
            "start": r["start_date"], "end": r["end_date"],
            "strategy": r["strategy"], "strategy_type": r["strategy_type"],
            "engine_version": r["engine_version"],
            "data_source": r["data_source"],
            "created": r["created"],
            "params": json.loads(r["params_json"] or "{}"),
            "metrics": json.loads(r["metrics_json"] or "{}"),
            "nav": json.loads(r["nav_json"] or "[]"),
            "bench": json.loads(r["bench_json"] or "[]"),
            "trades": json.loads(r["trades_json"] or "[]"),
        }
