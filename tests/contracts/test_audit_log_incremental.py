"""R-5: 审计日志增量契约。

覆盖：
  - 日志保留 90 天清理（按 mtime）
  - 多线程并发写不丢行
  - 写入失败不抛出（健壮性）
  - 日志路径防越界（仅 audit-*.jsonl 文件名）
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from deploy.audit_log import _RETENTION_DAYS, AuditLogger, read_recent


def _write_rotated_audit_file(directory: Path, day_str: str, age_days: int) -> None:
    """写入一个指定日期的审计文件，并设置 mtime 为 N 天前。"""
    fp = directory / f"audit-{day_str}.jsonl"
    fp.write_text('{"path":"/api/test","status":200,"ms":1}\n', encoding="utf-8")
    old_time = time.time() - age_days * 86400
    os.utime(fp, (old_time, old_time))


class TestAuditRetention:
    """90 天保留策略契约。"""

    def test_cleanup_removes_old_files_only(self, tmp_path):
        """只删 mtime > RETENTION_DAYS 的 audit-*.jsonl；其他文件不动。"""
        # 1 个 100 天前（应删）、1 个 10 天前（保留）、1 个非 audit 文件（不动）
        _write_rotated_audit_file(tmp_path, "20240101", 100)
        _write_rotated_audit_file(tmp_path, "20250901", 10)
        keep_me = tmp_path / "other.txt"
        keep_me.write_text("don't touch", encoding="utf-8")
        # 让 other.txt 也设为 100 天前，验证不会被误删
        old = time.time() - 100 * 86400
        os.utime(keep_me, (old, old))

        AuditLogger(str(tmp_path))._cleanup_old()

        assert not (tmp_path / "audit-20240101.jsonl").exists(), "应清理 100 天前"
        assert (tmp_path / "audit-20250901.jsonl").exists(), "10 天前保留"
        assert keep_me.exists(), "非 audit-* 文件不动"

    def test_retention_default_90_days(self):
        """默认保留 90 天（环境变量覆盖前）。"""
        assert _RETENTION_DAYS == 90


class TestAuditConcurrency:
    """多线程并发写契约。"""

    def test_concurrent_writes_no_loss(self, tmp_path):
        """50 个线程 × 20 条 = 1000 行写入，最终读取 ≥ 1000 条。"""
        logger = AuditLogger(str(tmp_path))

        N_THREADS = 50
        N_PER_THREAD = 20

        def worker(tid):
            for i in range(N_PER_THREAD):
                logger.log(ts=time.time(), path=f"/api/t/{tid}/{i}",
                           method="GET", status=200, ms=1.0)

        threads = [threading.Thread(target=worker, args=(t,))
                   for t in range(N_THREADS)]
        for t in threads: t.start()
        for t in threads: t.join()

        # 读取今天文件并数行
        today = time.strftime('%Y%m%d')
        fp = tmp_path / f"audit-{today}.jsonl"
        lines = fp.read_text(encoding="utf-8").strip().split("\n") if fp.exists() else []
        # 注意：concurrent 写入时可能多个 event 在同一行（如果没 flush），但行数应 ≥ N_THREADS
        # 实际：每行一个 JSON 对象，行数 ≥ 1000 才算成功
        # 由于 _maybe_rotate 计数器共享，1000 次后 rotate 一次并清理，但清理目录里其它 audit- 文件
        # 这里 cleanup 是按 mtime 而不是按行数，所以行数应保持 1000
        assert len(lines) >= N_THREADS * N_PER_THREAD, \
            f"预期 ≥{N_THREADS * N_PER_THREAD} 行，实际 {len(lines)}"

    def test_write_failure_does_not_raise(self, tmp_path, monkeypatch):
        """写入失败不应抛出（健壮性：审计失败不应拖垮业务）。"""
        logger = AuditLogger(str(tmp_path))
        # 模拟 _file_for 返回一个不可写路径
        monkeypatch.setattr(logger, "_file_for",
                            lambda ts: "/nonexistent/path/audit.jsonl")
        # 不应抛
        try:
            logger.log(ts=time.time(), path="/api/x", status=200, ms=1.0)
        except Exception as e:
            raise AssertionError(f"写入失败不应抛，得到 {type(e).__name__}: {e}") from e


class TestReadRecent:
    """read_recent 读取契约。"""

    def test_read_filters_by_min_status(self, tmp_path):
        """只返回 status >= min_status 的行。"""
        # 写入混合状态
        today = time.strftime('%Y%m%d')
        fp = tmp_path / f"audit-{today}.jsonl"
        with open(fp, "w", encoding="utf-8") as f:
            f.write(json.dumps({"path": "/api/a", "status": 200, "ms": 1, "ts": time.time()}) + "\n")
            f.write(json.dumps({"path": "/api/b", "status": 404, "ms": 1, "ts": time.time()}) + "\n")
            f.write(json.dumps({"path": "/api/c", "status": 500, "ms": 1, "ts": time.time()}) + "\n")

        rows = read_recent(str(tmp_path), limit=10, min_status=400)
        paths = sorted([r["path"] for r in rows])
        assert paths == ["/api/b", "/api/c"], f"应只返回 4xx/5xx，得到 {paths}"

    def test_read_skips_garbage_lines(self, tmp_path):
        """坏行（解析失败）静默跳过，不阻断其他行。"""
        today = time.strftime('%Y%m%d')
        fp = tmp_path / f"audit-{today}.jsonl"
        with open(fp, "w", encoding="utf-8") as f:
            f.write("{garbage\n")  # 坏行
            f.write(json.dumps({"path": "/api/ok", "status": 500, "ms": 1, "ts": time.time()}) + "\n")
            f.write("\n")  # 空行

        rows = read_recent(str(tmp_path), limit=10, min_status=400)
        assert len(rows) == 1
        assert rows[0]["path"] == "/api/ok"
