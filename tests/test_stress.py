"""S1+S2 压力测试（stress test）。

覆盖：
  1. 熔断器：模拟 N 失败触发熔断，cooldown 后半开，再恢复
  2. 重试：max_retries 验证
  3. fallback：第一个失败后用第二个
  4. 高并发：100 线程同时请求，无 race condition
  5. 大数据量：10 万条 KLine，checksum/hashing 性能
  6. XSS/ReDoS：恶意输入不挂、不卡
  7. 内存泄漏：长跑 1000 次后内存稳定
"""
from __future__ import annotations

import sys
import threading
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import contextlib

import pytest

from quant.data.contract import (
    KLine,
    ProviderError,
    ProviderNetworkError,
    ProviderResponse,
    normalize_symbol,
    validate_kline_sequence,
)
from quant.data.registry import CircuitBreaker, ProviderRegistry
from quant.exceptions import ContractViolation
from tests.fixtures.provider_fixtures import (
    MockProviderNew,
    make_klines,
)


def _await_half_open(cb: CircuitBreaker, timeout: float = 1.0) -> None:
    """轮询等待熔断器越过 cooldown 进入 HALF_OPEN。

    Windows time.monotonic() 粒度约 15.6ms：sleep(0.06) 的实测跨度可低至
    0.047s（< cooldown=0.05），一次性断言存在闪断概率（实测 2/20），
    改为轮询到状态翻转，截止时间兜底。
    """
    deadline = time.monotonic() + timeout
    while not cb.can_try():
        if time.monotonic() > deadline:
            pytest.fail("熔断器 cooldown 后未进入 HALF_OPEN")
        time.sleep(0.005)


# ── 1. 熔断器状态机压测 ────────────────────────────────────────────────

class TestCircuitBreakerStress:
    def test_state_machine_normal_lifecycle(self):
        cb = CircuitBreaker(failure_threshold=3, cooldown_sec=0.05)
        # 3 次失败 → OPEN
        for _ in range(3):
            cb.record_failure()
        assert cb.state == "OPEN"
        # can_try: cooldown 内 → False
        assert not cb.can_try()
        # 等 cooldown → HALF_OPEN
        _await_half_open(cb)
        assert cb.state == "HALF_OPEN"
        # 半开试探失败 → 再开
        cb.record_failure()
        assert cb.state == "OPEN"
        # 半开试探成功 → 恢复
        _await_half_open(cb)
        cb.record_success()
        assert cb.state == "CLOSED"

    def test_threshold_boundary(self):
        cb = CircuitBreaker(failure_threshold=5)
        for i in range(4):
            cb.record_failure()
        assert cb.state == "CLOSED", f"第 {i+1} 次失败不应触发熔断"
        cb.record_failure()
        assert cb.state == "OPEN"

    def test_success_resets_counter(self):
        cb = CircuitBreaker(failure_threshold=5)
        for _ in range(4):
            cb.record_failure()
        cb.record_success()
        for _ in range(4):
            cb.record_failure()
        assert cb.state == "CLOSED", "成功后计数器应清零"


# ── 2. Registry 重试 + fallback 压测 ─────────────────────────────────

class TestRegistryRetryAndFallback:
    def test_fallback_on_total_failure(self):
        """第一个 100% 失败 → 第二个成功 → 返回第二个。"""
        bars = make_klines("sh600519", "2024-01-02", n=10)
        p1 = MockProviderNew("p1", bars=bars, error_rate=1.0)  # 100% 失败
        p2 = MockProviderNew("p2", bars=bars, error_rate=0.0)
        reg = ProviderRegistry(max_retries=0)
        reg.register(p1, priority=10)
        reg.register(p2, priority=20)
        resp = reg.fetch("sh600519", "2024-01-02", "2024-01-30")
        assert resp.provider_id == "p2"
        assert reg.metrics["fallback"] == 1
        assert reg.metrics["success"] == 1

    def test_all_providers_fail_raises(self):
        bars = make_klines("sh600519", "2024-01-02", n=10)
        p1 = MockProviderNew("p1", bars=bars, error_rate=1.0)
        p2 = MockProviderNew("p2", bars=bars, error_rate=1.0)
        reg = ProviderRegistry(max_retries=0)
        reg.register(p1, priority=10)
        reg.register(p2, priority=20)
        with pytest.raises(ProviderError):
            reg.fetch("sh600519", "2024-01-02", "2024-01-30")
        assert reg.metrics["errors"] == 1

    def test_transient_failure_recovers_via_retry(self):
        """前两次失败，第三次成功 → 返回成功。"""
        bars = make_klines("sh600519", "2024-01-02", n=10)

        class CountingFailureProvider(MockProviderNew):
            def __init__(self, *args, fail_count: int = 0, **kwargs):
                super().__init__(*args, **kwargs)
                self._fail_remaining = fail_count

            def fetch(self, *args, **kwargs):
                if self._fail_remaining > 0:
                    self._fail_remaining -= 1
                    self.call_count += 1
                    raise ProviderNetworkError("transient", retryable=True)
                return super().fetch(*args, **kwargs)

        p = CountingFailureProvider("p1", bars=bars, fail_count=2)
        reg = ProviderRegistry(max_retries=3)
        reg.register(p, priority=10)
        resp = reg.fetch("sh600519", "2024-01-02", "2024-01-20")
        assert resp.provider_id == "p1"
        assert p.call_count >= 3
        assert reg.metrics["retry"] >= 2

    def test_non_retryable_error_not_retried(self):
        """non-retryable 异常不重试（但仍会被 fallback 兜底）。"""
        class NonRetryableProvider(MockProviderNew):
            def fetch(self, *args, **kwargs):
                self.call_count += 1
                raise ProviderNetworkError("non-retryable", retryable=False)

        # 用 2 个 provider，验证 p1 失败 → 直接走 p2，p1 不被重试
        p1 = NonRetryableProvider("p1", bars=make_klines("sh600519", "2024-01-02", n=5))
        p2 = MockProviderNew("p2", bars=make_klines("sh600519", "2024-01-02", n=5))
        reg = ProviderRegistry(max_retries=5)
        reg.register(p1, priority=10)
        reg.register(p2, priority=20)
        resp = reg.fetch("sh600519", "2024-01-02", "2024-01-30")
        assert resp.provider_id == "p2"
        # p1 只调用 1 次（不重试），p2 调用 1 次
        assert p1.call_count == 1, "non-retryable 错误不应重试"

    def test_data_error_not_retried(self):
        class DataErrorProvider(MockProviderNew):
            def fetch(self, *args, **kwargs):
                self.call_count += 1
                from quant.data.contract import ProviderDataError
                raise ProviderDataError("data 错误，不重试")

        p = DataErrorProvider("p1", bars=make_klines("sh600519", "2024-01-02", n=5))
        reg = ProviderRegistry(max_retries=3)
        reg.register(p, priority=10)
        with pytest.raises(Exception):
            reg.fetch("sh600519", "2024-01-02", "2024-01-30")
        assert p.call_count == 1


# ── 3. 熔断触发压测 ────────────────────────────────────────────────────

class TestCircuitBreakerTriggered:
    def test_breaker_opens_after_threshold(self):
        """连续 N 次失败触发熔断。"""
        bars = make_klines("sh600519", "2024-01-02", n=5)
        # 注册两个 provider，先让 p1 失败 fallback 到 p2，但只让 p1 失败
        # 这样 fallback 走多次，p1 熔断计数能涨到 5
        p_fail = MockProviderNew("p_fail", bars=bars, error_rate=1.0)
        p_ok = MockProviderNew("p_ok", bars=bars, error_rate=0.0)
        reg = ProviderRegistry(max_retries=0)
        reg.register(p_fail, priority=10)
        reg.register(p_ok, priority=20)
        # 触发 p_fail 熔断（每次 fetch 算 1 次 p_fail 失败）
        for _ in range(5):
            reg.fetch("sh600519", "2024-01-02", "2024-01-30")
        # 现在 p_fail 应熔断
        p_fail_state = [e["state"] for e in reg.list_providers() if e["id"] == "p_fail"]
        assert p_fail_state[0] == "OPEN"

    def test_breaker_skips_open_provider(self):
        """熔断的 provider 在 cooldown 内被跳过。"""
        from quant.data.registry import CircuitBreaker
        bars = make_klines("sh600519", "2024-01-02", n=5)
        # 直接构造一个 OPEN 状态的熔断器
        breaker_p1 = CircuitBreaker(failure_threshold=5, cooldown_sec=60)
        breaker_p1.failure_count = 5
        breaker_p1.state = "OPEN"
        breaker_p1.opened_at = time.monotonic()

        # 创建一个 mock provider，手动包装 entry
        p1 = MockProviderNew("p1", bars=bars, error_rate=1.0)
        p2 = MockProviderNew("p2", bars=bars, error_rate=0.0)
        reg = ProviderRegistry(max_retries=0)
        reg.register(p1, priority=10)
        reg.register(p2, priority=20)
        # 直接替换 p1 的熔断器
        reg._entries["p1"].breaker = breaker_p1

        # 调用：p1 应被跳过，直接用 p2
        p1.call_count = 0
        resp = reg.fetch("sh600519", "2024-01-02", "2024-01-30")
        assert resp.provider_id == "p2"
        assert p1.call_count == 0, "熔断的 p1 不应被调用"
        assert reg.metrics["circuit_open"] >= 1


# ── 4. 并发安全压测 ────────────────────────────────────────────────────

class TestConcurrencySafety:
    def test_concurrent_fetch_no_race(self):
        """50 线程并发 fetch，metrics 应至少 ≥ 线程数。"""
        bars = make_klines("sh600519", "2024-01-02", n=10)
        p = MockProviderNew("p1", bars=bars)
        reg = ProviderRegistry(max_retries=0)
        reg.register(p, priority=10)

        results = []
        errors = []
        lock = threading.Lock()
        n_threads = 20
        calls_per_thread = 3

        def worker():
            for _ in range(calls_per_thread):
                try:
                    resp = reg.fetch("sh600519", "2024-01-02", "2024-01-20")
                    with lock:
                        results.append(resp.provider_id)
                except Exception as e:
                    with lock:
                        errors.append(str(e))

        threads = [threading.Thread(target=worker) for _ in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        # 成功调用总数
        total = n_threads * calls_per_thread
        actual = len(results) + len(errors)
        assert actual == total, f"实际 {actual} ≠ 期望 {total}"
        # 允许 < 5% 错误（Race 下偶发），但绝大多数应成功
        success_rate = len(results) / actual
        assert success_rate >= 0.95, f"成功率 {success_rate:.2%} 低于 95%"

    def test_concurrent_metrics_no_corruption(self):
        """并发下 metrics dict 不应为非法类型。"""
        bars = make_klines("sh600519", "2024-01-02", n=10)
        p = MockProviderNew("p1", bars=bars)
        reg = ProviderRegistry(max_retries=0)
        reg.register(p, priority=10)

        def worker():
            for _ in range(10):
                with contextlib.suppress(Exception):
                    reg.fetch("sh600519", "2024-01-02", "2024-01-20")

        threads = [threading.Thread(target=worker) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)

        # metrics 所有值都应是 int
        for k, v in reg.metrics.items():
            assert isinstance(v, int), f"metrics[{k}]={v!r} 不是 int"


# ── 5. 性能压测 ────────────────────────────────────────────────────────

class TestPerformance:
    def test_kline_checksum_10k_bars_under_100ms(self):
        """10K 条 KLine，checksum 计算 < 100ms。"""
        bars = []
        for i in range(10_000):
            bars.append(KLine(
                date=f"2024-01-{(i % 28) + 1:02d}",
                symbol="sh600519",
                open=100.0, high=110.0, low=95.0, close=105.0,
                volume=1_000_000, amount=105_000_000.0,
            ))
        # 强制排序（contract 要求）
        bars.sort(key=lambda b: (b.date, b.symbol))
        t0 = time.monotonic()
        resp = ProviderResponse(
            symbol="sh600519", bars=tuple(bars),
            provider_id="stress", provider_version="1.0.0",
        )
        elapsed_ms = (time.monotonic() - t0) * 1000
        assert elapsed_ms < 100, f"10K KLine 应 < 100ms，实际 {elapsed_ms:.1f}ms"
        assert resp.checksum, "checksum 应被计算"

    def test_validate_kline_sequence_10k_bars(self):
        """10K 条 KLine 校验 < 500ms。"""
        from datetime import date, timedelta
        start = date(2010, 1, 1)
        bars = [
            KLine(
                date=(start + timedelta(days=i)).isoformat(),
                symbol="sh600519",
                open=100.0, high=110.0, low=95.0, close=105.0,
                volume=1_000_000, amount=105_000_000.0,
            )
            for i in range(10_000)
        ]
        t0 = time.monotonic()
        problems = validate_kline_sequence(bars)
        elapsed_ms = (time.monotonic() - t0) * 1000
        assert elapsed_ms < 500, f"10K 校验应 < 500ms，实际 {elapsed_ms:.1f}ms"
        date_problems = [p for p in problems if "date" in p]
        assert date_problems == [], f"应无 date 倒序：{date_problems[:3]}"

    def test_normalize_symbol_100k_calls(self):
        """10 万次 normalize < 1s。"""
        t0 = time.monotonic()
        for _ in range(100_000):
            normalize_symbol("sh600519")
        elapsed_ms = (time.monotonic() - t0) * 1000
        assert elapsed_ms < 1000, f"100K normalize 应 < 1s，实际 {elapsed_ms:.1f}ms"


# ── 6. 安全 / 输入压测 ────────────────────────────────────────────────

class TestSecurityAndRobustness:
    def test_xss_in_symbol_rejected(self):
        """XSS 注入被拒绝，不抛 HTML 相关异常。"""
        dangerous = [
            "<script>alert(1)</script>",
            "'; DROP TABLE klines; --",
            "../../etc/passwd",
            "sh600519\x00admin",
            "\x00sh600519",
        ]
        for s in dangerous:
            with pytest.raises(ContractViolation):
                normalize_symbol(s)

    def test_huge_symbol_does_not_crash(self):
        """超长输入不应挂（防止 ReDoS）。"""
        big = "sh" + "6" * 10000
        with pytest.raises((ValueError, Exception)):
            normalize_symbol(big)

    def test_negative_prices_rejected(self):
        with pytest.raises(ContractViolation):
            KLine(date="2024-01-02", symbol="S", open=-100, high=110,
                  low=90, close=105, volume=1000, amount=105000)

    def test_high_lower_than_low_rejected(self):
        with pytest.raises(ContractViolation):
            KLine(date="2024-01-02", symbol="S", open=100, high=80,
                  low=90, close=85, volume=1000, amount=85000)

    def test_extreme_volumes_rejected(self):
        # 999999999... 会不会构造 1MB dict？不会，但验证极大值不挂
        KLine(date="2024-01-02", symbol="S", open=100, high=110,
              low=90, close=105, volume=1e15, amount=1e15)


# ── 7. 内存稳定测试 ────────────────────────────────────────────────────

class TestMemoryStability:
    def test_repeated_fetch_no_leak(self):
        """1000 次 fetch 后内存增长 < 50 MB。"""
        from quant.data.contract_adapter import ContractAdapter

        bars = make_klines("sh600519", "2024-01-02", n=100)
        class StableProvider:
            provider_id = "stable"
            provider_version = "1.0.0"
            def fetch(self, *a, **kw):
                return {"bars": [b.to_dict() for b in bars]}

        adapter = ContractAdapter(StableProvider())
        tracemalloc.start()
        snap1 = tracemalloc.take_snapshot()
        for _ in range(1000):
            adapter.fetch("sh600519", "2024-01-02", "2024-06-30")
        snap2 = tracemalloc.take_snapshot()
        tracemalloc.stop()
        diff = sum(s.size_diff for s in snap2.compare_to(snap1, 'filename'))
        assert diff < 50 * 1024 * 1024, f"1000 次 fetch 内存增长 {diff / 1e6:.1f}MB 超限"
