"""可复现的因子评估性能基准。

默认测量单核完整指标、确定性表达式批评估和表达式缓存预热。历史数据保存在
``FACTOR_PERF_BENCHMARK.md``，本脚本只覆盖 ``FACTOR_PERF_LATEST.*``，避免把
审计记录误删。所有数字均来自当次运行，不写死优化前基线或提速倍数。
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import os
import platform
import pstats
import statistics
import sys
import time
import tracemalloc
import warnings
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_EXPRESSIONS = [
    "ts_mean(close, 20)",
    "ts_std(close, 10)",
    "ts_rank(close, 20)",
    "ts_corr(close, volume, 10)",
    "ts_rank(ts_corr(close, volume, 10), 20)",
    "ts_delta(close, 5) / ts_std(close, 20)",
    "ts_min(close, 10)",
    "ts_max(close, 10)",
]


def make_panel(n_dates: int, n_assets: int, seed: int = 7):
    """生成固定种子的面板；数据生成不计入评估耗时。"""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_dates, freq="D")
    cols = [f"S{i:03d}" for i in range(n_assets)]
    rets = rng.normal(0.0, 0.01, (n_dates, n_assets))
    close = pd.DataFrame(100 + np.cumsum(rets, axis=0), index=dates, columns=cols)
    panel = {
        "close": close,
        "open": close * (1 + rng.normal(0, 0.002, close.shape)),
        "high": close * (1 + np.abs(rng.normal(0, 0.003, close.shape))),
        "low": close * (1 - np.abs(rng.normal(0, 0.003, close.shape))),
        "volume": pd.DataFrame(
            np.abs(rng.normal(1e6, 2e5, close.shape)), index=dates, columns=cols
        ),
    }
    fwd = pd.DataFrame(rets, index=dates, columns=cols).shift(-1)
    return panel, fwd


def expression_set(count: int) -> list[str]:
    """返回确定、互不重复且当前求值器支持的表达式。"""
    expressions = list(DEFAULT_EXPRESSIONS)
    templates = [
        "ts_mean(close, {window})",
        "ts_std(close, {window})",
        "ts_rank(close, {window})",
        "ts_min(close, {window})",
        "ts_max(close, {window})",
        "ts_sum(volume, {window})",
        "ts_zscore(close, {window})",
        "ts_corr(close, volume, {window})",
    ]
    index = 0
    while len(expressions) < count:
        candidate = templates[index % len(templates)].format(window=3 + index % 47)
        index += 1
        if candidate not in expressions:
            expressions.append(candidate)
    return expressions[:count]


def _config(n_jobs: int = 1):
    from quant.services.advanced_mining import VectorizedConfig

    return VectorizedConfig(
        n_jobs=n_jobs,
        use_cache=True,
        use_disk_cache=False,
        min_periods=20,
    )


def bench_vectorized_core(n_dates=300, n_assets=80, n_factors=60):
    """测量完整指标核心，而非只测一个廉价算子。"""
    from quant.factors.mining.gp_v2.evaluation import fast_metrics as fm

    rng = np.random.default_rng(1)
    factor_values = rng.normal(0, 1, (n_dates, n_assets))
    returns_values = rng.normal(0, 0.01, (n_dates, n_assets))
    started = time.perf_counter()
    for _ in range(n_factors):
        fm.compute_icir(factor_values, returns_values, min_periods=20)
        fm.compute_stability(factor_values, returns_values, min_periods=20)
        fm.compute_decay(factor_values, returns_values, min_periods=20)
        fm.compute_turnover(factor_values, min_periods=10)
    elapsed = time.perf_counter() - started
    return {
        "n_dates": n_dates,
        "n_assets": n_assets,
        "n_factors": n_factors,
        "seconds": elapsed,
        "factors_per_sec": n_factors / elapsed,
        "ms_per_factor": elapsed / n_factors * 1000,
    }


def bench_expression_eval(
    n_dates=300,
    n_assets=80,
    n_expr=8,
    warmup_cache=False,
    n_jobs=1,
    panel_data=None,
):
    """执行一次表达式端到端评估，保留错误明细和真实缓存计数。"""
    from quant.services.advanced_mining import UnifiedEvaluator

    panel_data = panel_data or make_panel(n_dates, n_assets)
    panel, fwd = panel_data
    evaluator = UnifiedEvaluator(panel, fwd, _config(n_jobs))
    expressions = expression_set(n_expr)
    try:
        if warmup_cache:
            evaluator.warmup_cache(n_jobs=1)
        started = time.perf_counter()
        results = evaluator.evaluate_batch(expressions, n_jobs=n_jobs)
        elapsed = time.perf_counter() - started
        errors = {
            expression: metrics.error
            for expression, metrics in results.items()
            if metrics.error
        }
        return {
            "n_dates": n_dates,
            "n_assets": n_assets,
            "n_expr": n_expr,
            "n_jobs": n_jobs,
            "seconds": elapsed,
            "factors_per_sec": n_expr / elapsed,
            "ok": n_expr - len(errors),
            "errors": errors,
            "cache_stats": evaluator.cache_stats(),
            "process_pool_active": getattr(evaluator, "_process_pool", None)
            is not None,
        }
    finally:
        evaluator.close_process_pool()


def repeated_expression_benchmark(args, panel_data):
    samples = [
        bench_expression_eval(
            n_dates=args.dates,
            n_assets=args.assets,
            n_expr=args.factors,
            n_jobs=1,
            panel_data=panel_data,
        )
        for _ in range(args.repeat)
    ]
    errors = [sample["errors"] for sample in samples if sample["errors"]]
    rates = [sample["factors_per_sec"] for sample in samples]
    return {
        "samples": samples,
        "median_factors_per_sec": statistics.median(rates),
        "min_factors_per_sec": min(rates),
        "max_factors_per_sec": max(rates),
        "errors": errors,
    }


def repeated_core_benchmark(args):
    samples = [
        bench_vectorized_core(args.dates, args.assets, max(args.factors, 20))
        for _ in range(args.repeat)
    ]
    rates = [sample["factors_per_sec"] for sample in samples]
    return {
        "samples": samples,
        "n_dates": args.dates,
        "n_assets": args.assets,
        "n_factors": samples[0]["n_factors"],
        "median_factors_per_sec": statistics.median(rates),
        "min_factors_per_sec": min(rates),
        "max_factors_per_sec": max(rates),
    }


def _worker_runtime_probe(_):
    """在 worker 内读取实际线程配置，避免用父进程配置代替。"""
    import os

    from threadpoolctl import threadpool_info

    return {
        "pid": os.getpid(),
        "threadpools": [
            {
                "user_api": item.get("user_api"),
                "internal_api": item.get("internal_api"),
                "num_threads": item.get("num_threads"),
            }
            for item in threadpool_info()
        ],
    }


def _timed_process_metrics(expression: str):
    """测量 worker 内纯执行时间；任务结果仍走正式评估入口。"""
    import os

    from quant.services.advanced_mining.unified_evaluator import _process_metrics

    started = time.perf_counter()
    result = _process_metrics(expression)
    return {
        "pid": os.getpid(),
        "expression": expression,
        "seconds": time.perf_counter() - started,
        "result": result,
    }


def _run_parallel_batches(parallel, batches, n_jobs):
    """Evaluate fresh batches in one persistent pool and capture runtime state."""
    results = {}
    times = []
    pool_states = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for batch in batches:
            started = time.perf_counter()
            results.update(parallel.evaluate_batch(batch, n_jobs=n_jobs))
            times.append(time.perf_counter() - started)
            pool_states.append(getattr(parallel, "_process_pool", None) is not None)
    return results, times, pool_states, caught


def _inspect_worker_pool(pool, serial, n_jobs, n_expr, diagnose):
    """Collect optional IPC timings and actual worker BLAS configuration."""
    diagnostics = {}
    if diagnose:
        diagnostic_exprs = expression_set(n_expr * 3)[n_expr * 2:]
        serial_task_seconds = []
        for expression in diagnostic_exprs:
            started = time.perf_counter()
            serial.evaluate_batch([expression], n_jobs=1)
            serial_task_seconds.append(time.perf_counter() - started)
        started = time.perf_counter()
        timed_results = list(
            pool.map(_timed_process_metrics, diagnostic_exprs, chunksize=1)
        )
        diagnostics = {
            "serial_task_seconds": serial_task_seconds,
            "serial_median_task_seconds": statistics.median(serial_task_seconds),
            "worker_task_seconds": [item["seconds"] for item in timed_results],
            "worker_median_task_seconds": statistics.median(
                item["seconds"] for item in timed_results
            ),
            "parallel_wall_seconds": time.perf_counter() - started,
            "worker_pid_counts": {
                str(pid): sum(item["pid"] == pid for item in timed_results)
                for pid in {item["pid"] for item in timed_results}
            },
        }
    probes = pool.map(_worker_runtime_probe, range(n_jobs * 2))
    by_pid = {}
    for probe in probes:
        by_pid[probe["pid"]] = probe
    return list(by_pid.values()), diagnostics


def bench_parallel_once(panel_data, n_jobs: int, n_expr: int, diagnose=False):
    """同口径比较串行与长驻进程池，第二批使用全新表达式避免缓存作弊。"""
    from quant.services.advanced_mining import UnifiedEvaluator

    expressions = expression_set(n_expr * 2)
    batches = [expressions[:n_expr], expressions[n_expr:]]
    serial = UnifiedEvaluator(*panel_data, config=_config(1))
    parallel = UnifiedEvaluator(*panel_data, config=_config(n_jobs))
    serial_results = {}
    serial_times = []
    try:
        for batch in batches:
            started = time.perf_counter()
            serial_results.update(serial.evaluate_batch(batch, n_jobs=1))
            serial_times.append(time.perf_counter() - started)

        parallel_results, parallel_times, pool_states, caught = _run_parallel_batches(
            parallel, batches, n_jobs
        )
        worker_runtimes = []
        diagnostics = {}
        if all(pool_states):
            worker_runtimes, diagnostics = _inspect_worker_pool(
                parallel._process_pool, serial, n_jobs, n_expr, diagnose
            )

        differences = [
            abs(serial_results[expr].icir - parallel_results[expr].icir)
            for expr in expressions
            if not serial_results[expr].error and not parallel_results[expr].error
        ]
        errors = {
            expr: metrics.error
            for expr, metrics in parallel_results.items()
            if metrics.error
        }
        available = all(pool_states)
        return {
            "available": available,
            "n_jobs": n_jobs,
            "n_expr_per_batch": n_expr,
            "serial_cold_seconds": serial_times[0],
            "serial_warm_seconds": serial_times[1],
            "parallel_cold_seconds": parallel_times[0],
            "parallel_warm_seconds": parallel_times[1],
            "cold_speedup": serial_times[0] / parallel_times[0] if available else None,
            "warm_speedup": serial_times[1] / parallel_times[1] if available else None,
            "max_abs_icir_difference": max(differences, default=0.0),
            "errors": errors,
            "warnings": [str(item.message) for item in caught],
            "worker_runtimes": worker_runtimes,
            "diagnostics": diagnostics,
        }
    finally:
        serial.close_process_pool()
        parallel.close_process_pool()


def diagnose_ipc_sweep(panel_data, n_jobs=8, n_expr=16, chunksizes=(1, 2, 4, 8, 16)):
    """在同一个长驻池内测量 IPC 分块，不重复计入进程启动成本。"""
    from quant.services.advanced_mining import UnifiedEvaluator

    evaluator = UnifiedEvaluator(*panel_data, config=_config(n_jobs))
    try:
        pool = evaluator._get_process_pool(n_jobs)
        all_exprs = expression_set(n_expr * (len(chunksizes) + 1))
        # 先启动全部 worker，后续每组使用不同表达式，排除缓存命中。
        list(pool.map(_timed_process_metrics, all_exprs[:n_expr], chunksize=1))
        results = []
        for index, chunksize in enumerate(chunksizes, start=1):
            batch = all_exprs[index * n_expr:(index + 1) * n_expr]
            started = time.perf_counter()
            timed = list(pool.map(
                _timed_process_metrics, batch, chunksize=chunksize
            ))
            elapsed = time.perf_counter() - started
            results.append({
                "chunksize": chunksize,
                "seconds": elapsed,
                "factors_per_sec": n_expr / elapsed,
                "worker_median_task_seconds": statistics.median(
                    item["seconds"] for item in timed
                ),
                "worker_count": len({item["pid"] for item in timed}),
            })
        return results
    finally:
        evaluator.close_process_pool()


def repeated_parallel_benchmark(args, panel_data):
    samples = [
        bench_parallel_once(
            panel_data,
            args.parallel_jobs,
            args.parallel_factors,
            diagnose=args.diagnose_workers,
        )
        for _ in range(args.repeat)
    ]
    available = all(sample["available"] for sample in samples)
    result = {
        "available": available,
        "n_jobs": args.parallel_jobs,
        "samples": samples,
        "max_abs_icir_difference": max(
            sample["max_abs_icir_difference"] for sample in samples
        ),
        "errors": [sample["errors"] for sample in samples if sample["errors"]],
    }
    if available:
        for key in (
            "serial_cold_seconds",
            "serial_warm_seconds",
            "parallel_cold_seconds",
            "parallel_warm_seconds",
            "cold_speedup",
            "warm_speedup",
        ):
            result[f"median_{key}"] = statistics.median(
                sample[key] for sample in samples
            )
    return result


def bench_warmup(n_dates=300, n_assets=80, panel_data=None):
    """分别测量预热耗时和第二轮纯表达式读取，不混入指标计算。"""
    from quant.services.advanced_mining import UnifiedEvaluator

    panel_data = panel_data or make_panel(n_dates, n_assets)
    evaluator = UnifiedEvaluator(*panel_data, config=_config(1))
    started = time.perf_counter()
    warmed = evaluator.warmup_cache(n_jobs=1)
    warmup_seconds = time.perf_counter() - started
    after_warmup = evaluator.cache_stats()

    started = time.perf_counter()
    for expression in warmed:
        evaluator.evaluate_expression(expression)
    hot_seconds = time.perf_counter() - started
    after_hot = evaluator.cache_stats()
    hot_hits = after_hot["hits"] - after_warmup["hits"]
    return {
        "expression_count": len(warmed),
        "succeeded": sum(bool(value) for value in warmed.values()),
        "warmup_seconds": warmup_seconds,
        "hot_repeat_seconds": hot_seconds,
        "hot_hit_rate": hot_hits / len(warmed) if warmed else 0.0,
        "cache_stats": after_hot,
    }


def repeated_warmup_benchmark(args, panel_data):
    samples = [
        bench_warmup(args.dates, args.assets, panel_data) for _ in range(args.repeat)
    ]
    cold = [sample["warmup_seconds"] for sample in samples]
    hot = [sample["hot_repeat_seconds"] for sample in samples]
    return {
        "samples": samples,
        "expression_count": samples[0]["expression_count"],
        "succeeded": min(sample["succeeded"] for sample in samples),
        "median_warmup_seconds": statistics.median(cold),
        "min_warmup_seconds": min(cold),
        "max_warmup_seconds": max(cold),
        "median_hot_repeat_seconds": statistics.median(hot),
        "hot_hit_rate": min(sample["hot_hit_rate"] for sample in samples),
        "cache_stats": samples[-1]["cache_stats"],
    }


def profile_expression(panel_data, n_expr: int):
    """输出 cProfile 热点和 tracemalloc 的 Python 堆峰值。"""
    import psutil

    process = psutil.Process()
    rss_before = process.memory_info().rss
    tracemalloc.start()
    profiler = cProfile.Profile()
    profiler.enable()
    result = bench_expression_eval(n_expr=n_expr, panel_data=panel_data, n_jobs=1)
    profiler.disable()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = process.memory_info().rss
    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(40)
    return {
        "profile_text": stream.getvalue(),
        "tracemalloc_current_bytes": current,
        "tracemalloc_peak_bytes": peak,
        "rss_before_bytes": rss_before,
        "rss_after_bytes": rss_after,
        "measured_seconds_under_profiler": result["seconds"],
        "errors": result["errors"],
    }


def _environment():
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "logical_cpu_count": os.cpu_count(),
    }


def _markdown_warmup_and_goals(warmup, expression):
    return [
        "## 缓存预热",
        "",
        f"- 默认预热表达式：{warmup['succeeded']}/{warmup['expression_count']} 成功。",
        f"- 冷预热中位：{warmup['median_warmup_seconds'] * 1000:.1f} ms，"
        f"范围 {warmup['min_warmup_seconds'] * 1000:.1f}–"
        f"{warmup['max_warmup_seconds'] * 1000:.1f} ms。",
        "- 第二轮纯表达式读取中位："
        f"{warmup['median_hot_repeat_seconds'] * 1000:.1f} ms，"
        f"该轮命中率 {warmup['hot_hit_rate']:.1%}。",
        "- 命中率属于本重复扫描工作负载，不能外推为随机 GP 搜索的命中率。",
        "",
        "## 目标判定",
        "",
        f"- 单核 1000+ 因子/秒：**未达到**（当前完整表达式中位 "
        f"{expression['median_factors_per_sec']:.2f} 因子/秒）。",
        "- 50+ 表达式预热：**"
        f"{'达到' if warmup['expression_count'] >= 50 else '未达到'}**"
        f"（当前 {warmup['expression_count']} 个）。",
        "- 全部冷预热样本 <500 ms：**"
        f"{'达到' if warmup['max_warmup_seconds'] < 0.5 else '未达到'}**。",
        "",
    ]


def _markdown_worker_diagnostics(diagnostics):
    if not diagnostics:
        return []
    return [
        "### Worker 内耗时分诊",
        "",
        "- 串行单表达式中位："
        f"{diagnostics['serial_median_task_seconds']:.4f} 秒。",
        "- worker 内单表达式中位："
        f"{diagnostics['worker_median_task_seconds']:.4f} 秒。",
        "- 同批 worker 墙钟耗时："
        f"{diagnostics['parallel_wall_seconds']:.3f} 秒。",
        f"- worker 任务分布：{diagnostics['worker_pid_counts']}。",
        "",
    ]


def _markdown_parallel_available(parallel):
    achieved = "达到" if parallel["median_warm_speedup"] >= 3.0 else "未达到"
    blas_threads = sorted(
        {
            pool["num_threads"]
            for sample in parallel["samples"]
            for worker in sample["worker_runtimes"]
            for pool in worker["threadpools"]
            if pool["user_api"] == "blas"
        }
    )
    lines = [
        f"- {parallel['n_jobs']} 进程长驻池加速 ≥3 倍：**{achieved}**"
        f"（中位 {parallel['median_warm_speedup']:.2f} 倍）。",
        "- 并行/串行 ICIR 最大绝对差："
        f"{parallel['max_abs_icir_difference']:.3g}。",
        f"- worker 实测 BLAS 线程数：{blas_threads or '未知'}。",
        "",
        "## 进程池实测",
        "",
        "| 场景 | 串行中位耗时 | 并行中位耗时 | 加速比 |",
        "| --- | ---: | ---: | ---: |",
        f"| 含进程池启动 | {parallel['median_serial_cold_seconds']:.3f} 秒 | "
        f"{parallel['median_parallel_cold_seconds']:.3f} 秒 | "
        f"{parallel['median_cold_speedup']:.2f} 倍 |",
        "| 长驻池、全新表达式 | "
        f"{parallel['median_serial_warm_seconds']:.3f} 秒 | "
        f"{parallel['median_parallel_warm_seconds']:.3f} 秒 | "
        f"{parallel['median_warm_speedup']:.2f} 倍 |",
        "",
    ]
    diagnostics = parallel["samples"][0].get("diagnostics") or {}
    lines.extend(_markdown_worker_diagnostics(diagnostics))
    return lines


def _markdown_parallel(parallel):
    if parallel and parallel["available"]:
        return _markdown_parallel_available(parallel)
    if parallel:
        return [
            f"- {parallel['n_jobs']} 进程长驻池："
            "**环境不可用，未产生加速比结论**。",
            "",
        ]
    return [
        "- 多进程加速：本次未测；本机诊断与失败实验见 "
        "`FACTOR_PERF_PARALLEL_DIAGNOSTICS.md`，8 进程验收未达到。",
        "",
    ]


def _markdown_errors(errors):
    if not errors:
        return []
    return [
        "## 错误",
        "",
        "```json",
        json.dumps(errors, ensure_ascii=False, indent=2),
        "```",
        "",
    ]


def _markdown_profile(profile):
    return [
        "## 剖析",
        "",
        "- cProfile 下批评估耗时："
        f"{profile['measured_seconds_under_profiler']:.3f} 秒"
        "（含剖析器放大，不与非剖析吞吐混比）。",
        "- tracemalloc 当前 / 峰值："
        f"{profile['tracemalloc_current_bytes'] / 1024**2:.2f} / "
        f"{profile['tracemalloc_peak_bytes'] / 1024**2:.2f} MiB。",
        f"- 进程 RSS 前后：{profile['rss_before_bytes'] / 1024**2:.2f} / "
        f"{profile['rss_after_bytes'] / 1024**2:.2f} MiB（不是逐毫秒峰值）。",
        "- 当前环境未安装 py-spy / memory-profiler，未宣称已生成火焰图。",
        "- 热点明细见 `FACTOR_PERF_PROFILE.txt`。",
        "",
    ]


def _markdown(report):
    core = report["vectorized_core"]
    expression = report["expression"]
    lines = [
        "# 因子性能最新实测",
        "",
        "> 本文件由 `scripts/run_factor_benchmark.py` 生成；历史审计记录不会被覆盖。",
        "",
        "## 环境与口径",
        "",
        f"- 时间（UTC）：{report['environment']['timestamp_utc']}",
        f"- 平台：{report['environment']['platform']}",
        f"- Python / NumPy / pandas：{report['environment']['python']} / "
        f"{report['environment']['numpy']} / {report['environment']['pandas']}",
        f"- 面板：{core['n_dates']} 日 × {core['n_assets']} 标的",
        "- 表达式吞吐包含解析、面板求值、ICIR、稳定性、衰减和换手率。",
        "- tracemalloc 只代表 Python 堆，不等于 NumPy 全部 RSS；剖析耗时单独列示。",
        "",
        "## 实测结果",
        "",
        "| 场景 | 样本数 | 吞吐（中位） | 范围 | 成功/总数 |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| 完整指标核心 | {len(core['samples'])} | "
        f"{core['median_factors_per_sec']:.2f} 因子/秒 | "
        f"{core['min_factors_per_sec']:.2f}–{core['max_factors_per_sec']:.2f} | "
        f"{core['n_factors'] * len(core['samples'])}/"
        f"{core['n_factors'] * len(core['samples'])} |",
        f"| 表达式端到端（单核） | {len(expression['samples'])} | "
        f"{expression['median_factors_per_sec']:.2f} 因子/秒 | "
        f"{expression['min_factors_per_sec']:.2f}–"
        f"{expression['max_factors_per_sec']:.2f} | "
        f"{sum(s['ok'] for s in expression['samples'])}/"
        f"{sum(s['n_expr'] for s in expression['samples'])} |",
        "",
    ]
    lines.extend(_markdown_warmup_and_goals(report["warmup"], expression))
    lines.extend(_markdown_parallel(report.get("parallel")))
    lines.extend(_markdown_errors(expression["errors"]))
    if "profile" in report:
        lines.extend(_markdown_profile(report["profile"]))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dates", type=int, default=300)
    parser.add_argument("--assets", type=int, default=80)
    parser.add_argument("--factors", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--parallel-jobs", type=int, default=0)
    parser.add_argument("--parallel-factors", type=int, default=32)
    parser.add_argument("--diagnose-workers", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs" / "audit")
    args = parser.parse_args(argv)
    if min(args.dates, args.assets, args.factors, args.repeat) <= 0:
        parser.error("面板尺寸、因子数和重复次数必须为正整数")
    if args.parallel_jobs > 1 and args.parallel_factors < 8:
        parser.error("进程池基准每批至少需要 8 个表达式")

    panel_data = make_panel(args.dates, args.assets)
    report = {
        "environment": _environment(),
        "vectorized_core": repeated_core_benchmark(args),
        "expression": repeated_expression_benchmark(args, panel_data),
        "warmup": repeated_warmup_benchmark(args, panel_data),
    }
    if args.profile:
        report["profile"] = profile_expression(panel_data, args.factors)
    if args.parallel_jobs > 1:
        report["parallel"] = repeated_parallel_benchmark(args, panel_data)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "FACTOR_PERF_LATEST.json"
    markdown_path = args.output_dir / "FACTOR_PERF_LATEST.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    markdown_path.write_text(_markdown(report), encoding="utf-8")
    if "profile" in report:
        (args.output_dir / "FACTOR_PERF_PROFILE.txt").write_text(
            report["profile"]["profile_text"], encoding="utf-8"
        )

    print(
        json.dumps(
            {
                "核心吞吐": report["vectorized_core"]["median_factors_per_sec"],
                "表达式中位吞吐": report["expression"]["median_factors_per_sec"],
                "表达式错误": report["expression"]["errors"],
                "预热中位毫秒": report["warmup"]["median_warmup_seconds"] * 1000,
                "热轮命中率": report["warmup"]["hot_hit_rate"],
                "报告": str(markdown_path),
                "并行结果": report.get("parallel", {}).get(
                    "median_warm_speedup", "未测或不可用"
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
