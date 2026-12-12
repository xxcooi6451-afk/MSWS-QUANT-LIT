"""契约：F8 _write_file_with_lock 跨进程文件锁护栏。

红线：
  1. _write_file_with_lock 必须存在并完成一次基本写入。
  2. 源码内必须引用 msvcrt（Windows）或 fcntl（POSIX）至少之一，
     否则多 worker 部署仍会有交错写入风险。
  3. 进程内并发（多线程同路径）写入必须保留所有字节，无截断。
"""
from __future__ import annotations

import importlib.util
import os
import re
import tempfile
import threading
import traceback
from pathlib import Path

import pytest

SVC_PATH = (
    Path(__file__).resolve().parents[2]
    / "TradingAgents-CN-main"
    / "app"
    / "services"
    / "simple_analysis_service.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "_test_f8_lock_target", SVC_PATH
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


@pytest.fixture(scope="module")
def svc_module():
    if not os.environ.get("RUN_REFERENCE_INTEGRATION"):
        pytest.skip(
            "Reference runtime contract needs the full TradingAgents dependencies; set RUN_REFERENCE_INTEGRATION=1 to enable."
        )
    return _load_module()


def test_f8_uses_cross_process_lock():
    """源码必须包含 msvcrt 或 fcntl 引用。"""
    src = SVC_PATH.read_text(encoding="utf-8")
    # 找 _write_file_with_lock 函数体起止
    start = src.find("def _write_file_with_lock(")
    assert start != -1, "_write_file_with_lock 未找到"
    # 下一个顶级 def 或模块结束
    rest = src[start + 1:]
    end_match = re.search(r"\n(?:def |async def |class )", rest)
    end = start + 1 + (end_match.start() if end_match else len(rest))
    body = src[start:end]
    has_msvcrt = "import msvcrt" in body or "msvcrt.locking" in body
    has_fcntl = "import fcntl" in body or "fcntl.flock" in body
    assert has_msvcrt or has_fcntl, (
        f"_write_file_with_lock 未引用 msvcrt 或 fcntl，多进程部署不安全。\n"
        f"函数体前 200 字符: {body[:200]!r}"
    )


def test_f8_basic_write_works(svc_module):
    """基本单进程写入必须能完成且内容完整。"""
    fn = svc_module.SimpleAnalysisService._write_file_with_lock
    with tempfile.TemporaryDirectory() as d:
        target = Path(d) / "out.md"
        content = "hello\nworld\n" + "x" * 1000
        fn(target, content)
        assert target.read_text(encoding="utf-8") == content


def test_f8_concurrent_threads_no_truncation(svc_module):
    """同进程多线程并发写同一文件，必须保留所有写入的字节。"""
    fn = svc_module.SimpleAnalysisService._write_file_with_lock
    n_threads = 8
    n_writes_per_thread = 20
    marker_prefix = "T"  # T0..T7 marker

    with tempfile.TemporaryDirectory() as d:
        target = Path(d) / "race.md"
        errors = []

        def worker(tid):
            for i in range(n_writes_per_thread):
                try:
                    payload = f"{marker_prefix}{tid}-WRITE-{i}\n" * 5
                    fn(target, payload)
                except Exception as e:
                    errors.append((tid, i, repr(e), traceback.format_exc()))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # 把第一次错误的完整 traceback 暴露出来便于诊断
        if errors:
            tid, i, repr_e, tb = errors[0]
            pytest.fail(
                f"first error: {repr_e}\n{tb}\n"
                f"total errors: {len(errors)} / {n_threads * n_writes_per_thread}"
            )

        final = target.read_text(encoding="utf-8")
        m = re.fullmatch(r"(T\d-WRITE-\d+\n){5}", final)
        assert m, f"最终内容被截断或不完整:\n{final[:200]!r}..."
