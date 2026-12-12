"""IFC-R3 §6：RunStore — BacktestRun 持久化层。

- DB 写入必经 Store 层（禁止引擎直连 sqlite3）
- DDL 集中于 quant/db.py（P1 换 PG 零改动）
- 时间戳统一 Asia/Shanghai（UTC+8）
- integrity_score 规范化 None → 0.0（前端兼容）
"""
import json
import platform
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..db import init_all, now_shanghai, parse_score


class RunStore:
    """BacktestRun 持久化 Store。

    PR-S3-WAL: __init__ 委托 init_all() —— 与 SnapshotStore 行为一致，
    确保 PRAGMA journal_mode=WAL / synchronous=NORMAL / busy_timeout=5000
    生效（参见 quant/db.py:init_all）。
    """

    def __init__(self, db_path: str | Path):
        self.db_path = db_path
        init_all(self.db_path)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Execute one write transaction with explicit failure handling."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.rollback()
                raise
            conn.commit()
        finally:
            conn.close()

    def insert_run(self, record: dict[str, Any]) -> str:
        with self.transaction() as conn:
            day = time.strftime("%Y%m%d")
            prefix = f"BT-{day}-"
            row = conn.execute(
                "SELECT run_id FROM backtest_run WHERE run_id LIKE ? "
                "ORDER BY run_id DESC LIMIT 1", (prefix + "%",)).fetchone()
            seq = int(row[0].rsplit("-", 1)[1]) + 1 if row else 1
            run_id = f"{prefix}{seq:04d}"

            conn.execute(
                "INSERT INTO backtest_run (run_id, strategy_id, strategy_version,"
                " snapshot_id, universe_id, universe_version, parameter_hash,"
                " config_hash, environment_hash, engine_version, execution_timing,"
                " code_commit, random_seed, start_date, end_date, status,"
                " integrity_status, integrity_score, python_version, created_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (run_id,
                 record.get("strategy_id"),
                 record.get("strategy_version"),
                 record.get("snapshot_id"),
                 record.get("universe_id"),
                 record.get("universe_version"),
                 record.get("parameter_hash"),
                 record.get("config_hash", ""),
                 record.get("environment_hash", ""),
                 record.get("engine_version"),
                 record.get("execution_timing"),
                 record.get("code_commit", "N/A"),
                 record.get("random_seed"),
                 record.get("start_date"),
                 record.get("end_date"),
                 record.get("status", "COMPLETED"),
                 record.get("integrity_status", "PENDING"),
                 parse_score(record.get("integrity_score")),
                 record.get("python_version", platform.python_version()),
                 now_shanghai()))
            return run_id

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM backtest_run WHERE run_id = ?", (run_id,)).fetchone()
            if row is None:
                return None
            result = dict(row)
            # integrity_score 规范化为 float（前端兼容）
            result["integrity_score"] = parse_score(result.get("integrity_score"))
            return result
        finally:
            conn.close()

    def update_integrity(
        self, run_id: str, integrity_status: str, integrity_score: Any,
        status: str | None = None, reasons: list[str] | None = None,
    ) -> None:
        """铁律3 审计修正条款：仅允许修正审计字段
        （integrity_status / integrity_score / integrity_reasons），
        reasons 非 None 时以 JSON 落库留痕。"""
        with self.transaction() as conn:
            score = parse_score(integrity_score)
            reasons_json = json.dumps(reasons, ensure_ascii=False) \
                if reasons is not None else None
            if status is not None and reasons is not None:
                conn.execute(
                    "UPDATE backtest_run SET integrity_status=?,"
                    " integrity_score=?, status=?, integrity_reasons=?"
                    " WHERE run_id=?",
                    (integrity_status, score, status, reasons_json, run_id))
            elif status is not None:
                conn.execute(
                    "UPDATE backtest_run SET integrity_status=?,"
                    " integrity_score=?, status=? WHERE run_id=?",
                    (integrity_status, score, status, run_id))
            elif reasons is not None:
                conn.execute(
                    "UPDATE backtest_run SET integrity_status=?,"
                    " integrity_score=?, integrity_reasons=? WHERE run_id=?",
                    (integrity_status, score, reasons_json, run_id))
            else:
                conn.execute(
                    "UPDATE backtest_run SET integrity_status=?,"
                    " integrity_score=? WHERE run_id=?",
                    (integrity_status, score, run_id))

    def list_runs(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        """分页列举 run（供 LegacyRunAdapter 并存查询用）。"""
        conn = self._connect()
        try:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM backtest_run ORDER BY created_at DESC"
                " LIMIT ? OFFSET ?", (limit, offset)).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


# ── sidecar payload（中间状态不落 DB，存 JSON 文件）──────────────────────────



def payload_sidecar_path(db_path: str | Path, run_id: str) -> str:
    path = Path(db_path).resolve().parent / "run_payloads" / f"{run_id}.json"
    return str(path)


def save_payload(db_path: str | Path, run_id: str, payload: Any) -> str:
    path = payload_sidecar_path(db_path, run_id)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    return path


def load_payload(db_path: str | Path, run_id: str) -> Any:
    path = payload_sidecar_path(db_path, run_id)
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)
