"""因子性能基准的报告与并行批处理回归测试。"""
from __future__ import annotations

import hashlib
import warnings
from types import SimpleNamespace

from scripts.run_factor_benchmark import (
    _markdown,
    _run_parallel_batches,
)


def _report():
    return {
        "environment": {
            "timestamp_utc": "2026-11-20T00:00:00+00:00",
            "platform": "test-platform",
            "python": "3.12",
            "numpy": "2.0",
            "pandas": "2.0",
        },
        "vectorized_core": {
            "n_dates": 3,
            "n_assets": 2,
            "n_factors": 4,
            "samples": [{}],
            "median_factors_per_sec": 10.0,
            "min_factors_per_sec": 8.0,
            "max_factors_per_sec": 12.0,
        },
        "expression": {
            "samples": [{"ok": 1, "n_expr": 1}],
            "median_factors_per_sec": 20.0,
            "min_factors_per_sec": 18.0,
            "max_factors_per_sec": 22.0,
            "errors": [],
        },
        "warmup": {
            "succeeded": 1,
            "expression_count": 1,
            "median_warmup_seconds": 0.1,
            "min_warmup_seconds": 0.08,
            "max_warmup_seconds": 0.12,
            "median_hot_repeat_seconds": 0.001,
            "hot_hit_rate": 1.0,
        },
    }


def test_markdown_base_output_is_stable():
    text = _markdown(_report())

    assert hashlib.sha256(text.encode()).hexdigest() == (
        "5a74b255d1d92f387b81376cfa4e992df5d067526b6699d6606d099691e9a849"
    )


def test_markdown_renders_parallel_diagnostics_and_blas_threads():
    report = _report()
    report["parallel"] = {
        "available": True,
        "n_jobs": 2,
        "median_warm_speedup": 3.2,
        "max_abs_icir_difference": 1e-8,
        "median_serial_cold_seconds": 2.0,
        "median_parallel_cold_seconds": 1.0,
        "median_cold_speedup": 2.0,
        "median_serial_warm_seconds": 1.6,
        "median_parallel_warm_seconds": 0.5,
        "samples": [{
            "worker_runtimes": [{
                "threadpools": [{"user_api": "blas", "num_threads": 1}],
            }],
            "diagnostics": {
                "serial_median_task_seconds": 0.2,
                "worker_median_task_seconds": 0.1,
                "parallel_wall_seconds": 0.3,
                "worker_pid_counts": {"100": 2},
            },
        }],
    }

    text = _markdown(report)

    assert "2 进程长驻池加速 ≥3 倍：**达到**" in text
    assert "worker 实测 BLAS 线程数：[1]" in text
    assert "### Worker 内耗时分诊" in text
    assert "worker 任务分布：{'100': 2}" in text


def test_markdown_distinguishes_unavailable_and_unmeasured_parallel():
    unavailable = _report()
    unavailable["parallel"] = {"available": False, "n_jobs": 4}

    assert "4 进程长驻池：**环境不可用" in _markdown(unavailable)
    assert "多进程加速：本次未测" in _markdown(_report())


def test_markdown_renders_errors_and_profile():
    report = _report()
    report["expression"]["errors"] = {"expr": "失败"}
    report["profile"] = {
        "measured_seconds_under_profiler": 1.25,
        "tracemalloc_current_bytes": 1024**2,
        "tracemalloc_peak_bytes": 2 * 1024**2,
        "rss_before_bytes": 3 * 1024**2,
        "rss_after_bytes": 4 * 1024**2,
    }

    text = _markdown(report)

    assert '"expr": "失败"' in text
    assert "cProfile 下批评估耗时：1.250 秒" in text
    assert "tracemalloc 当前 / 峰值：1.00 / 2.00 MiB" in text


def test_parallel_batches_keep_order_state_and_warnings():
    class FakeParallel:
        def __init__(self):
            self._process_pool = None

        def evaluate_batch(self, batch, n_jobs):
            assert n_jobs == 2
            warnings.warn("pool warning", UserWarning, stacklevel=2)
            self._process_pool = object()
            return {
                expression: SimpleNamespace(error=None)
                for expression in batch
            }

    results, times, states, caught = _run_parallel_batches(
        FakeParallel(), [["a", "b"], ["c"]], n_jobs=2
    )

    assert list(results) == ["a", "b", "c"]
    assert len(times) == 2
    assert states == [True, True]
    assert [str(item.message) for item in caught] == ["pool warning"] * 2
