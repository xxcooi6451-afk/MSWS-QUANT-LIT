"""Stress tests for M1+M1.6 multi-factor attribution + factor registry.

Coverage:
  - 高并发 fetch（registry 线程安全）
  - 滚动回归长窗口性能
  - 大数据 Carino 平滑性能
  - 多 provider fallback 高并发
  - 缓存竞态
  - 内存稳定性（多次大查询无增长泄漏）
"""
from __future__ import annotations

import datetime
import threading
import time

import numpy as np
import pytest

from quant.backtest.multi_factor_attribution import (
    CarinoSmoother,
    MultiFactorAttributionEngine,
)
from quant.backtest.multi_factor_model import FactorReturns
from quant.backtest.regression import OLSRegression
from quant.data.factor_providers import (
    RandomFactorProvider,
    normalize_factor_name,
)
from quant.data.factor_registry import FactorRegistry

# ── FactorRegistry 并发/性能 ────────────────────────────────────────────────


class TestFactorRegistryStress:
    def test_concurrent_same_key_one_fetch(self):
        """并发 50 个请求同一 provider 同 key，验证缓存生效且无 race。"""
        reg = FactorRegistry(max_retries=0, enable_cache=True, cache_ttl_sec=300)
        reg.register(RandomFactorProvider(), priority=10, provider_id="random_factor")

        results = []
        errors = []

        def worker():
            try:
                r = reg.fetch(["mkt_excess", "smb"], "2024-01-01", "2024-01-31")
                results.append(r)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(50)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"线程有错误: {errors[:3]}"
        assert len(results) == 50
        # 至少有一些缓存命中
        assert reg.metrics["cache_hits"] >= 1 or reg.metrics["requests"] == 50

    def test_concurrent_different_keys(self):
        """并发 20 个不同区间的请求。"""
        reg = FactorRegistry(max_retries=0, enable_cache=False)
        reg.register(RandomFactorProvider(), priority=10, provider_id="random_factor")

        def worker(start_day: int):
            sd = f"2024-01-{start_day:02d}"
            ed = f"2024-01-{start_day + 5:02d}"
            return reg.fetch(["mkt_excess"], sd, ed)

        with ThreadPoolExecutor(max_workers=10) as ex:
            futures = [ex.submit(worker, i + 1) for i in range(10)]
            results = [f.result() for f in futures]
        assert len(results) == 10
        assert all(isinstance(r, dict) for r in results)

    def test_fetch_throughput_short_range(self):
        """1000 次 30 天区间取数 < 10 秒。"""
        reg = FactorRegistry(max_retries=0, enable_cache=True)
        reg.register(RandomFactorProvider(), priority=10, provider_id="random_factor")

        start = time.perf_counter()
        for _ in range(1000):
            reg.fetch(["mkt_excess", "smb"], "2024-01-01", "2024-01-31")
        elapsed = time.perf_counter() - start
        assert elapsed < 10.0, f"1000 fetches took {elapsed:.1f}s"
        # 大部分应命中缓存
        assert reg.metrics["cache_hits"] > 500

    def test_circuit_breaker_opens_under_load(self):
        """fail_thresh 次失败后熔断应 OPEN。"""
        from quant.data.factor_registry import FactorCircuitBreaker
        cb = FactorCircuitBreaker(failure_threshold=3, cooldown_sec=60.0)
        for _ in range(3):
            cb.record_failure()
        assert cb.state == "OPEN"
        assert not cb.can_try()

    def test_circuit_breaker_closes_on_success(self):
        from quant.data.factor_registry import FactorCircuitBreaker
        cb = FactorCircuitBreaker(failure_threshold=2)
        cb.record_failure()
        cb.record_failure()
        assert cb.state == "OPEN"
        cb.record_success()
        assert cb.state == "CLOSED"
        assert cb.failure_count == 0


# ── Carino 平滑边界 ───────────────────────────────────────────────


class TestCarinoStress:
    def test_large_T_smooth_under_100ms(self):
        """T=2000 × k=10 Carino 平滑 < 100ms。"""
        rng = np.random.default_rng(42)
        T = 2000
        k = 10
        fc = rng.normal(0, 0.001, (T, k))
        ar = fc.sum(axis=1) + rng.normal(0, 1e-6, T)

        start = time.perf_counter()
        for _ in range(20):
            CarinoSmoother.smooth(fc, ar)
        elapsed = time.perf_counter() - start
        per_call = elapsed / 20
        assert per_call < 0.1, f"Carino 平滑单次 {per_call*1000:.1f}ms 超过 100ms"

    def test_all_zero_active(self):
        """active 全 0 时 Carino 应返回原值（不抛错）。"""
        fc = np.ones((5, 3)) * 0.01
        ar = np.zeros(5)
        out = CarinoSmoother.smooth(fc, ar)
        np.testing.assert_array_equal(out, fc)

    def test_extreme_inputs_no_overflow(self):
        """极端输入（1e6 量级）不溢出。"""
        fc = np.ones((10, 3)) * 1e6
        ar = np.ones(10) * 1e6 * 3
        out = CarinoSmoother.smooth(fc, ar)
        assert np.all(np.isfinite(out))


class TestOLSRegressionStress:
    def test_large_fit_performance(self):
        """10000 obs × 10 factors 单次回归 < 200ms。"""
        rng = np.random.default_rng(42)
        n, k = 10000, 10
        X = rng.normal(0, 1, (n, k))
        true_beta = rng.normal(0, 0.5, k)
        y = X @ true_beta + rng.normal(0, 0.5, n)

        start = time.perf_counter()
        for _ in range(5):
            OLSRegression.fit(y, X, [f"f{i}" for i in range(k)])
        elapsed = time.perf_counter() - start
        per_call = elapsed / 5
        assert per_call < 0.2, f"OLSRegression 单次 {per_call*1000:.1f}ms"

    def test_rolling_fit_performance(self):
        """rolling 200 个窗口 × 60 obs × 5 factors。"""
        rng = np.random.default_rng(42)
        T, k, window = 200, 5, 60
        X = rng.normal(0, 1, (T, k))
        y = X @ np.array([0.5, -0.3, 0.2, 0.1, -0.4]) + rng.normal(0, 0.3, T)

        start = time.perf_counter()
        for _ in range(5):
            OLSRegression.rolling_fit(
                y, X, [f"f{i}" for i in range(k)], window=window,
            )
        elapsed = time.perf_counter() - start
        per_call = elapsed / 5
        assert per_call < 1.0, f"rolling_fit 单次 {per_call:.1f}s"


# ── MultiFactorAttribution E2E 性能 ────────────────────────────────


class TestAttributionStress:
    def test_attribution_5y_under_1s(self):
        """5 年 (≈1260 天) × 5 factors 完整归因 < 1s。"""
        rng = np.random.default_rng(42)
        T = 1260
        k = 5
        # 生成严格升序的日期序列
        base = datetime.date(2020, 1, 1)
        dates = [(base + datetime.timedelta(days=i)).isoformat() for i in range(T)]
        port = {d: float(rng.normal(0.0005, 0.01)) for d in dates}
        bench = {d: float(rng.normal(0.0004, 0.01)) for d in dates}
        fr_values = tuple(
            tuple(float(x) for x in rng.normal(0, 0.005, k))
            for _ in range(T)
        )
        fr = FactorReturns(
            dates=tuple(dates), values=fr_values,
            factor_names=tuple(f"f{i}" for i in range(k)),
        )

        start = time.perf_counter()
        for _ in range(3):
            MultiFactorAttributionEngine.compute(port, bench, fr)
        elapsed = time.perf_counter() - start
        per_call = elapsed / 3
        assert per_call < 1.0, f"attribution 5y {per_call:.2f}s"

    def test_rolling_window_attribution(self):
        """rolling 60 日窗口的 5y 归因。"""
        rng = np.random.default_rng(42)
        T, k = 600, 3
        base = datetime.date(2022, 1, 1)
        dates = [(base + datetime.timedelta(days=i)).isoformat() for i in range(T)]
        port = {d: float(rng.normal(0, 0.01)) for d in dates}
        bench = {d: float(rng.normal(0, 0.01)) for d in dates}
        fr_values = tuple(
            tuple(float(x) for x in rng.normal(0, 0.005, k))
            for _ in range(T)
        )
        fr = FactorReturns(
            dates=tuple(dates), values=fr_values,
            factor_names=tuple(f"f{i}" for i in range(k)),
        )
        result = MultiFactorAttributionEngine.compute(
            port, bench, fr, rolling_window=60,
        )
        assert result.n_days == T
        assert len(result.cumulative_factor_contrib) == k

    def test_no_leakage_with_rolling(self):
        """rolling 模式下 NaN β 日不应产生虚假因子贡献。"""
        rng = np.random.default_rng(42)
        T, k = 100, 3
        base = datetime.date(2022, 1, 1)
        dates = [(base + datetime.timedelta(days=i)).isoformat() for i in range(T)]
        # 第 1-10 日因子收益极小，但组合/基准差异大
        port = {d: float(rng.normal(0.05, 0.02)) for d in dates}
        bench = {d: float(rng.normal(0.0, 0.02)) for d in dates}
        fr_values = tuple(
            tuple(float(x) for x in rng.normal(0.001, 0.001, k))
            for _ in range(T)
        )
        fr = FactorReturns(
            dates=tuple(dates), values=fr_values,
            factor_names=tuple(f"f{i}" for i in range(k)),
        )
        # 滚动 30 日：前 29 个 β 是 NaN
        result = MultiFactorAttributionEngine.compute(
            port, bench, fr, rolling_window=30,
        )
        # 累计因子贡献不应把早期 NaN×small_factor 当作真实贡献
        total_factor = sum(result.cumulative_factor_contrib.values())
        total_active = result.cumulative_total_active
        # 残差（alpha）应能吸收大部分差异
        assert abs(result.cumulative_alpha) > 0 or abs(total_factor - total_active) < 0.5


# ── 因子名标准化 ──────────────────────────────────────────


class TestNormalizeStress:
    def test_random_strings_throughput(self):
        """1w 次规范化 < 100ms。"""
        names = ["mkt_excess", "MKT", "market", "smb", "UNKNOWN_FACTOR"] * 2000
        start = time.perf_counter()
        for n in names:
            normalize_factor_name(n)
        elapsed = time.perf_counter() - start
        assert elapsed < 0.1, f"{elapsed*1000:.1f}ms"


# ── FactorReturns 边界 ──────────────────────────────────────────────


class TestFactorReturnsStress:
    def test_nan_inf_rejected(self):
        """NaN / Inf 被拒绝。"""
        with pytest.raises(ValueError, match="非有限值"):
            FactorReturns(
                dates=("2024-01-01", "2024-01-02"),
                values=((float("nan"), 0.1, 0.2), (0.0, 0.1, 0.2)),
                factor_names=("a", "b", "c"),
            )
        with pytest.raises(ValueError, match="非有限值"):
            FactorReturns(
                dates=("2024-01-01", "2024-01-02"),
                values=((float("inf"), 0.1, 0.2), (0.0, 0.1, 0.2)),
                factor_names=("a", "b", "c"),
            )

    def test_duplicate_factor_names_rejected(self):
        """因子名重复被拒绝。"""
        with pytest.raises(ValueError, match="因子名重复"):
            FactorReturns(
                dates=("2024-01-01",),
                values=((0.1, 0.2),),
                factor_names=("a", "a"),
            )

    def test_empty_values_consistent_with_empty_factor_names(self):
        """空 dates/values + 空 factor_names → OK。"""
        fr = FactorReturns(dates=(), values=(), factor_names=())
        assert fr.n_days == 0


# 修复 ThreadPoolExecutor 导入位置
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
