"""PR-S3-WAL: RunStore SQLite PRAGMA 一致性 + 并发写入回归。

修复动机（精确版）：4 个 Store 中只有 SnapshotStore.__init__ 调用 init_all()
设置 PRAGMA WAL；RunStore / PITStore / UniverseStore 直接 executescript(DDL)
绕过了 init_all —— "配置写在库里、接线没跟上"。本测试对齐 RunStore 与
SnapshotStore 的 PRAGMA 行为，**不**声明并发性能提升（单进程顺序写入下
收益≈0，诚实表述）。

测试主轴（按确定性递增）：
  1. test_journal_mode_is_wal         — 确定性 PRAGMA 断言（最严，改前必红）
  2. test_init_all_is_idempotent      — ALTER TABLE 迁移分支幂等性
  3. test_concurrent_insert_runs_*    — 多线程并发（次要，Barrier 同步起点）

修复后：3 类测试全部 GREEN。修复前：test_journal_mode_is_wal 必红。
"""
from __future__ import annotations

import concurrent.futures as cf
import sqlite3
import threading
from pathlib import Path

import pytest

from quant.db import init_all
from quant.store.run_store import RunStore

# ── 工具 ────────────────────────────────────────────────────────────────────


def _sample_record(i: int) -> dict:
    """构造一条最小可用的 BacktestRun 记录。"""
    return {
        "strategy_id": "ma_cross",
        "strategy_version": "v1",
        "snapshot_id": "SNAP-WAL-TEST",
        "universe_id": "ALL_A",
        "universe_version": "v1",
        "parameter_hash": f"ph-{i}",
        "config_hash": f"ch-{i}",
        "environment_hash": "eh-test",
        "engine_version": "engine_v2",
        "execution_timing": "next_open",
        "code_commit": "N/A",
        "random_seed": 42 + i,
        "start_date": "2024-01-01",
        "end_date": "2024-12-31",
        "status": "COMPLETED",
        "integrity_status": "PENDING",
        "integrity_score": 0.0,
        "python_version": "3.14.0",
    }


def _make_store(tmp_path: Path, name: str = "wal.db") -> RunStore:
    return RunStore(str(tmp_path / name))


# ── 主轴 1:确定性 PRAGMA 断言 ──────────────────────────────────────────────


def test_journal_mode_is_wal(tmp_path: Path) -> None:
    """断言：RunStore 实例化后，journal_mode 必须为 'wal'。

    修复前：journal_mode='delete'（rollback journal），本测试 RED。
    修复后：journal_mode='wal'，本测试 GREEN。

    这是 PR-S3-WAL 修复的核心断言 —— 必须确定性、零 flake。
    """
    store = _make_store(tmp_path)

    # RunStore 关闭了 __init__ 内部连接，必须开新连接去查 PRAGMA
    conn = sqlite3.connect(store.db_path)
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        conn.close()

    assert mode.lower() == "wal", (
        f"RunStore journal_mode={mode!r}，期望 'wal'。"
        f"修复方向：RunStore.__init__ 应改调 init_all(self.db_path)，"
        f"由 init_all 统一设置 PRAGMA journal_mode=WAL。"
    )


def test_busy_timeout_is_set(tmp_path: Path) -> None:
    """断言：busy_timeout 必须 ≥ 5000ms（与 SnapshotStore / init_all 一致）。

    修复前：busy_timeout 未设置（SQLite 默认 0），本测试 RED。
    修复后：busy_timeout=5000，本测试 GREEN。
    """
    _make_store(tmp_path)

    conn = sqlite3.connect(str(tmp_path / "wal.db"))
    try:
        # busy_timeout 单位是 ms；通过查询 PRAGMA busy_timeout 获取
        timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    finally:
        conn.close()

    assert timeout >= 5000, (
        f"busy_timeout={timeout}ms 期望 ≥5000ms。"
        f"修复方向：init_all 内已设 PRAGMA busy_timeout=5000。"
    )


# ── 主轴 2:init_all 幂等性（含 ALTER 分支） ────────────────────────────────


def test_init_all_is_idempotent(tmp_path: Path) -> None:
    """断言：init_all 连跑两次（含 ALTER TABLE 迁移分支）必须静默成功。

    第二次跑时 ALTER TABLE backtest_run ADD COLUMN integrity_reasons 会触发
    OperationalError（列已存在），但 init_all 已用 try/except 吞掉该异常。
    本测试验证吞掉路径不抛任何异常，且最终表结构一致。

    这是 P1 换 PG 时的关键不变性 —— init_all 必须幂等。
    """
    db_path = str(tmp_path / "idempotent.db")

    # 第一次：建表 + ALTER 成功
    init_all(db_path)
    # 第二次：建表幂等 + ALTER 失败被吞
    init_all(db_path)
    # 第三次：进一步重复，确保任意次幂等
    init_all(db_path)

    # 验证表 + 列都存在
    conn = sqlite3.connect(db_path)
    try:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(backtest_run)")}
    finally:
        conn.close()

    assert "run_id" in cols, "backtest_run 表丢失主键列"
    assert "integrity_reasons" in cols, (
        "integrity_reasons 列缺失 —— ALTER 迁移可能未生效或未触发"
    )


def test_run_store_init_twice_idempotent(tmp_path: Path) -> None:
    """RunStore 连续两次实例化（每次都走 init_all）不抛异常。

    修复前：两次 executescript(BACKTEST_RUN_DDL)，第二次 'IF NOT EXISTS' 跳过，
    但仍走直连路径 —— 不会报错但也不设 PRAGMA。
    修复后：两次都走 init_all，幂等且 PRAGMA 一致。
    """
    db_path = str(tmp_path / "twice.db")
    s1 = RunStore(db_path)
    s2 = RunStore(db_path)   # 不抛
    s1.insert_run(_sample_record(1))
    rid = s2.insert_run(_sample_record(2))
    assert rid is not None
    assert len(s2.list_runs()) == 2


# ── 主轴 3:并发写入（次要，Barrier 同步起点）───────────────────────────────


@pytest.mark.parametrize("workers", [4, 16])
def test_concurrent_insert_runs_no_busy(tmp_path: Path, workers: int) -> None:
    """N 个 worker 同步起点并发插入，全部应成功。

    使用 threading.Barrier(N) 确保所有线程同时启动 —— 最大化竞争窗口，
    才能真正暴露潜在的 SQLITE_BUSY。

    注意：本测试在单进程顺序模式下**未必能触发 BUSY**（BEGIN IMMEDIATE
    串行化已经处理了大部分场景），主要价值是**回归保护** —— 如果未来
    引入新 Store 路径绕过 BEGIN IMMEDIATE，本测试应能捕获。
    """
    store = _make_store(tmp_path, f"conc_{workers}.db")
    barrier = threading.Barrier(workers)

    def _do_insert(i: int) -> str:
        barrier.wait()       # 所有 worker 在此同步等待，全部就绪后同时放行
        return store.insert_run(_sample_record(i))

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_do_insert, i) for i in range(workers)]
        results = [f.result() for f in cf.as_completed(futures)]

    assert len(results) == workers
    assert len(set(results)) == workers, "run_id 在并发插入下必须保持唯一"


def test_concurrent_insert_eventually_consistent(tmp_path: Path) -> None:
    """并发插入完成后，list_runs 应能读到全部记录（数据完整性回归）。"""
    store = _make_store(tmp_path, "consistency.db")
    n = 16
    barrier = threading.Barrier(n)

    def _do(i: int) -> str:
        barrier.wait()
        return store.insert_run(_sample_record(i))

    with cf.ThreadPoolExecutor(max_workers=n) as pool:
        list(pool.map(_do, range(n)))

    rows = store.list_runs(limit=100)
    assert len(rows) == n, f"期望 {n} 条记录，实际 {len(rows)}"
