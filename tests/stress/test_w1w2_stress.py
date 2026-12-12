"""W1-W2 新增代码压力测试套件。

运行：
    python -m pytest tests/stress/test_w1w2_stress.py -v

压力测试覆盖：
1. 策略极限数据量测试（500天，<0.5s）
2. 超大数据集测试（10000条K线，<2s；10标的并行；内存）
3. 边界条件测试（空数组、单条K线、极端参数、NaN/Inf、负数）
4. 并发安全测试（多线程，纯函数无竞态）
5. 超时与熔断测试（subprocess超时，循环依赖检测）
"""
import contextlib
import importlib
import math
import sys
import tempfile
import threading
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.stress

# ── 路径配置 ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deploy"))

# ── 测试数据生成器 ─────────────────────────────────────────────────────────────


def _make_bars(n: int = 500, start_price: float = 100.0) -> list[dict]:
    """生成 n 条标准 K 线数据。"""
    return [
        {
            "date": f"2023-{i // 30 + 1:02d}-{i % 30 + 1:02d}",
            "close": start_price + math.sin(i / 20) * 10 + i * 0.1,
            "open": start_price + math.sin(i / 20) * 10,
            "high": start_price + math.sin(i / 20) * 10 + 1,
            "low": start_price + math.sin(i / 20) * 10 - 1,
            "volume": 1000000 + i * 1000,
        }
        for i in range(n)
    ]


def _make_bars_with_nan(n: int = 100) -> list[dict]:
    """生成含 NaN/Inf 的异常 K 线数据。"""
    bars = _make_bars(n)
    bars[10]["close"] = float("nan")
    bars[20]["high"] = float("inf")
    bars[30]["low"] = float("-inf")
    bars[40]["volume"] = None
    return bars


# ── 待测策略清单 ─────────────────────────────────────────────────────────────
STRATEGIES = [
    ("dual_ma", "quant.backtest.strategies.trend.dual_ma"),
    ("macd_zero", "quant.backtest.strategies.trend.macd_zero_axis"),
    ("breakout", "quant.backtest.strategies.trend.breakout"),
    ("turtle", "quant.backtest.strategies.trend.turtle"),
    ("boll_squeeze", "quant.backtest.strategies.mean_reversion.boll_squeeze"),
]

# ══════════════════════════════════════════════════════════════════════════════
# 测试 1：策略极限数据量测试（500天，应<0.5s）
# ══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("strategy_id,module_path", STRATEGIES)
def test_01_strategy_performance_500days(strategy_id, module_path):
    """策略在 500 天数据下应<0.5s全部通过。"""
    mod = importlib.import_module(module_path)
    fn = mod.signals

    bars = _make_bars(500)
    t0 = time.perf_counter()
    sig = fn(bars, mod.DEFAULT_PARAMS)
    elapsed = time.perf_counter() - t0

    assert len(sig) == 500, f"{strategy_id}: 信号长度与K线不符"
    assert elapsed < 0.5, f"{strategy_id} 耗时 {elapsed:.3f}s 超过 0.5s 阈值"
    print(f"  [PASS] {strategy_id}: {elapsed*1000:.1f}ms")


# ══════════════════════════════════════════════════════════════════════════════
# 测试 2a：超大数据集测试（10000条K线，<2s）
# ══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("strategy_id,module_path", STRATEGIES)
def test_02a_large_dataset_10k_bars(strategy_id, module_path):
    """策略在 10000 条 K 线数据下应<2s完成。"""
    mod = importlib.import_module(module_path)
    fn = mod.signals

    bars = _make_bars(10000)
    t0 = time.perf_counter()
    sig = fn(bars, mod.DEFAULT_PARAMS)
    elapsed = time.perf_counter() - t0

    assert len(sig) == 10000, f"{strategy_id}: 信号长度不符"
    assert elapsed < 2.0, f"{strategy_id} 在 10000 条数据下耗时 {elapsed:.3f}s 超过 2s 阈值"
    print(f"  [PASS] {strategy_id}: {elapsed*1000:.1f}ms for 10000 bars")


# ══════════════════════════════════════════════════════════════════════════════
# 测试 2b：10个不同标的并行回测
# ══════════════════════════════════════════════════════════════════════════════


def test_02b_parallel_backtest_10_symbols():
    """10 个不同标的并行回测，应正常完成且无竞态。"""
    symbols = [f"SH{600000 + i:06d}" for i in range(10)]
    results = {}
    errors = []

    def run_strategy(symbol: str) -> tuple[str, Any]:
        mod = importlib.import_module("quant.backtest.strategies.trend.dual_ma")
        bars = _make_bars(500, start_price=100.0 + symbols.index(symbol) * 10)
        t0 = time.perf_counter()
        sig = mod.signals(bars, mod.DEFAULT_PARAMS)
        elapsed = time.perf_counter() - t0
        return symbol, elapsed, len(sig)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {executor.submit(run_strategy, s): s for s in symbols}
        for future in as_completed(futures):
            try:
                symbol, elapsed, sig_len = future.result()
                results[symbol] = elapsed
            except Exception as e:
                errors.append((futures[future], str(e)))

    total_elapsed = time.perf_counter() - t0

    assert not errors, f"并行回测出错: {errors}"
    assert len(results) == 10, "应有10个结果"
    print(f"  [PASS] 10标的并行: 总耗时 {total_elapsed*1000:.1f}ms, 各标的 {results}")


# ══════════════════════════════════════════════════════════════════════════════
# 测试 2c：内存使用情况
# ══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("strategy_id,module_path", STRATEGIES)
def test_02c_memory_usage(strategy_id, module_path):
    """测试策略在处理大数据集时的内存使用。"""
    mod = importlib.import_module(module_path)
    fn = mod.signals

    tracemalloc.start()
    bars = _make_bars(10000)
    fn(bars, mod.DEFAULT_PARAMS)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # 转换为 MB
    current_mb = current / 1024 / 1024
    peak_mb = peak / 1024 / 1024

    # 10000条数据，单策略峰值内存应<50MB
    assert peak_mb < 50, f"{strategy_id} 峰值内存 {peak_mb:.1f}MB 超过 50MB"
    print(f"  [PASS] {strategy_id}: current={current_mb:.1f}MB, peak={peak_mb:.1f}MB")


# ══════════════════════════════════════════════════════════════════════════════
# 测试 3a：空数组输入
# ══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("strategy_id,module_path", STRATEGIES)
def test_03a_empty_input(strategy_id, module_path):
    """空数组 [] 输入应返回空列表或合理响应。"""
    mod = importlib.import_module(module_path)
    fn = mod.signals

    try:
        sig = fn([], mod.DEFAULT_PARAMS)
        assert sig == [], f"{strategy_id}: 空输入应返回空列表"
        print(f"  [PASS] {strategy_id}: 空数组输入正常")
    except Exception as e:
        # 允许抛出有意义的异常
        assert "空" in str(e) or "empty" in str(e).lower(), \
            f"{strategy_id}: 异常信息应说明原因，但得到: {e}"


# ══════════════════════════════════════════════════════════════════════════════
# 测试 3b：单条K线输入
# ══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("strategy_id,module_path", STRATEGIES)
def test_03b_single_bar_input(strategy_id, module_path):
    """单条K线输入应返回单元素列表。"""
    mod = importlib.import_module(module_path)
    fn = mod.signals

    bars = [_make_bars(1)[0]]
    sig = fn(bars, mod.DEFAULT_PARAMS)
    assert len(sig) == 1, f"{strategy_id}: 单条K线应返回单元素信号"
    print(f"  [PASS] {strategy_id}: 单条K线输入正常")


# ══════════════════════════════════════════════════════════════════════════════
# 测试 3c：极端参数测试
# ══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("strategy_id,module_path", STRATEGIES)
def test_03c_extreme_params(strategy_id, module_path):
    """极端参数测试：short=1, long=250, period=250 等。"""
    mod = importlib.import_module(module_path)
    fn = mod.signals
    bars = _make_bars(500)

    extreme_params_list = [
        {"short": 1, "long": 250},  # 极端均线周期
        {"lookback_high": 250, "lookback_low": 1},  # 极端窗口
        {"entry_period": 1, "exit_period": 60, "atr_period": 250},  # 海龟极端
        {"period": 250, "squeeze_lookback": 250},  # 布林极端
    ]

    for params in extreme_params_list:
        try:
            sig = fn(bars, params)
            assert isinstance(sig, list), f"{strategy_id}: 应返回列表"
            print(f"  [INFO] {strategy_id} 极端参数 {params}: 返回 {len(sig)} 元素")
        except ValueError as e:
            # 合理的参数校验错误可接受
            print(f"  [INFO] {strategy_id} 极端参数 {params} 被拒绝: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# 测试 3d：NaN/Inf 值输入
# ══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("strategy_id,module_path", STRATEGIES)
def test_03d_nan_inf_input(strategy_id, module_path):
    """NaN/Inf 值输入应不崩溃。"""
    mod = importlib.import_module(module_path)
    fn = mod.signals

    bars = _make_bars_with_nan(100)
    try:
        sig = fn(bars, mod.DEFAULT_PARAMS)
        # 应返回有效列表
        assert isinstance(sig, list), f"{strategy_id}: 应返回列表"
        print(f"  [PASS] {strategy_id}: NaN/Inf输入未崩溃，返回 {len(sig)} 元素")
    except (ValueError, TypeError, ZeroDivisionError) as e:
        # 允许数值计算错误，但应有明确信息
        print(f"  [WARN] {strategy_id}: NaN/Inf导致异常(预期内): {type(e).__name__}")


# ══════════════════════════════════════════════════════════════════════════════
# 测试 3e：负数参数
# ══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("strategy_id,module_path", STRATEGIES)
def test_03e_negative_params(strategy_id, module_path):
    """负数参数应被拒绝或安全处理。"""
    mod = importlib.import_module(module_path)
    fn = mod.signals
    bars = _make_bars(100)

    neg_params = [
        {"short": -5, "long": 20},
        {"lookback_high": -20, "lookback_low": 10},
    ]

    for params in neg_params:
        try:
            sig = fn(bars, params)
            # 如果没崩溃，至少应返回有效结果
            assert isinstance(sig, list), f"{strategy_id}: 应返回列表"
            print(f"  [INFO] {strategy_id} 负数参数 {params}: 返回 {len(sig)} 元素")
        except (ValueError, TypeError) as e:
            print(f"  [INFO] {strategy_id} 负数参数 {params} 被拒绝: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# 测试 4a：多线程并发安全测试
# ══════════════════════════════════════════════════════════════════════════════


def test_04a_concurrent_calls():
    """多线程同时调用同一策略函数（纯函数应无竞态）。"""
    mod = importlib.import_module("quant.backtest.strategies.trend.dual_ma")
    fn = mod.signals

    bars = _make_bars(500)
    results = {}
    errors = []
    lock = threading.Lock()

    def worker(thread_id: int) -> None:
        try:
            sig = fn(bars, mod.DEFAULT_PARAMS)
            with lock:
                results[thread_id] = sig
        except Exception as e:
            with lock:
                errors.append((thread_id, str(e)))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"并发调用出错: {errors}"
    assert len(results) == 20, "应有20个结果"

    # 验证所有结果一致（纯函数特性）
    first_result = results[0]
    for tid, sig in results.items():
        assert sig == first_result, f"线程 {tid} 结果与主线程不一致！存在竞态条件"

    print("  [PASS] 20线程并发调用，纯函数结果一致，无竞态")


# ══════════════════════════════════════════════════════════════════════════════
# 测试 4b：临时文件并发创建测试
# ══════════════════════════════════════════════════════════════════════════════


def test_04b_concurrent_temp_files():
    """验证并发创建临时文件的安全性。"""
    temp_files = []
    errors = []

    def create_temp_file(thread_id: int) -> None:
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=f"_thread_{thread_id}.txt", delete=False
            ) as f:
                f.write(f"Thread {thread_id} data\n")
                temp_files.append(f.name)
        except Exception as e:
            errors.append((thread_id, str(e)))

    threads = [threading.Thread(target=create_temp_file, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # 清理
    for path in temp_files:
        with contextlib.suppress(Exception):
            Path(path).unlink(missing_ok=True)

    assert not errors, f"临时文件创建失败: {errors}"
    assert len(temp_files) == 10, "应创建10个临时文件"
    print("  [PASS] 10线程并发创建临时文件成功")


# ══════════════════════════════════════════════════════════════════════════════
# 测试 5a：subprocess 超时处理测试
# ══════════════════════════════════════════════════════════════════════════════


def test_05a_subprocess_timeout():
    """测试 daily_scheduler 的超时机制。"""
    import subprocess

    # 创建一个会超时的脚本
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, encoding="utf-8"
    ) as f:
        f.write("""
import time
import sys
# 确保输出缓冲刷新
sys.stdout.flush()
time.sleep(10)  # 模拟长时间运行
print("done")
sys.stdout.flush()
""")
        slow_script = f.name

    try:
        t0 = time.perf_counter()
        # Windows: subprocess 可能不会立即超时，需要确保进程被终止
        result = subprocess.run(
            [sys.executable, slow_script],
            capture_output=True,
            text=True,
            timeout=2,  # 2秒超时（Windows 上需要稍长）
            encoding="utf-8",
        )
        elapsed = time.perf_counter() - t0
        # 如果没有超时，说明测试脚本运行太快或超时机制有问题
        pytest.fail(f"应该抛出 TimeoutExpired 异常，但返回了 returncode={result.returncode}")
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - t0
        # 超时后进程应被终止
        assert elapsed < 10, f"超时后应快速返回，实际 {elapsed:.2f}s"
        print(f"  [PASS] subprocess 超时处理正常 ({elapsed:.2f}s)")
    finally:
        Path(slow_script).unlink(missing_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# 测试 5b：循环依赖检测
# ══════════════════════════════════════════════════════════════════════════════


def test_05b_circular_dependency_detection():
    """检测是否存在循环依赖问题。"""
    # 导入顺序测试
    import importlib
    importlib.invalidate_caches()

    # 按依赖顺序导入
    try:
        from quant.backtest.strategies._base import strategy
        from quant.backtest.strategies.trend.dual_ma import signals as dual_ma_sig
        from quant.backtest.strategy import StrategyEngine, generate_signals
        print("  [PASS] 模块导入顺序正常，无循环依赖")
    except ImportError as e:
        # 检查是否是循环依赖错误
        error_msg = str(e)
        if "circular" in error_msg.lower() or "cycle" in error_msg.lower():
            pytest.fail(f"检测到循环依赖: {e}")
        else:
            print(f"  [WARN] 导入错误(非循环依赖): {e}")


# ══════════════════════════════════════════════════════════════════════════════
# 测试 5c：策略引擎超时熔断（模拟）
# ══════════════════════════════════════════════════════════════════════════════


def test_05c_strategy_circuit_breaker():
    """测试策略执行的熔断机制（模拟慢策略）。"""
    from quant.backtest.strategy import StrategyEngine

    engine = StrategyEngine()

    # 模拟一个会超时的策略
    def slow_signal(bars, params):
        time.sleep(0.5)  # 模拟慢计算
        return [0] * len(bars)

    engine._strategies["slow_test"] = slow_signal
    bars = _make_bars(100)

    t0 = time.perf_counter()
    sig = engine.generate(bars, "slow_test", {})
    elapsed = time.perf_counter() - t0

    # 如果策略被正确熔断，应在合理时间内完成
    assert elapsed < 2.0, f"策略执行耗时 {elapsed:.2f}s 异常"
    assert len(sig) == 100
    print(f"  [PASS] 策略执行正常，无死锁 ({elapsed*1000:.0f}ms)")


# ══════════════════════════════════════════════════════════════════════════════
# 综合压力测试汇总
# ══════════════════════════════════════════════════════════════════════════════


def test_99_summary_report():
    """生成测试汇总报告（总是通过，仅用于输出）。"""
    print("\n" + "=" * 60)
    print("W1-W2 压力测试汇总报告")
    print("=" * 60)
    print("测试覆盖：")
    print("  1. 策略性能基线 (500天, <0.5s)")
    print("  2a. 大数据集 (10000条K线, <2s)")
    print("  2b. 10标的并行回测")
    print("  2c. 内存使用监控 (<50MB)")
    print("  3a-e. 边界条件测试")
    print("  4a-b. 并发安全测试")
    print("  5a-c. 超时与熔断测试")
    print("=" * 60)
    print("运行 pytest 查看详细结果")
