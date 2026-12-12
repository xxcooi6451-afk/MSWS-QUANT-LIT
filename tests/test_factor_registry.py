"""M1.6 因子数据获取层测试（单元 + 边界 + 集成 + 压测）。"""
from __future__ import annotations

import datetime
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from quant.backtest.multi_factor_attribution import MultiFactorAttributionEngine
from quant.data import factor_registry as factor_registry_module
from quant.data.factor_providers import (
    AkshareFactorProvider,
    CsvFactorProvider,
    ManualFactorProvider,
    RandomFactorProvider,
    TushareFactorProvider,
    normalize_factor_name,
)
from quant.data.factor_registry import (
    FactorCircuitBreaker,
    FactorProvider,
    FactorRegistry,
)

# ── 工具 ────────────────────────────────────────────────────────────────────

def _make_random_dict(start: str = "2024-01-02",
                      end: str = "2024-03-29",
                      factors: tuple = ("mkt_excess", "smb", "hml")) -> dict[str, dict[str, float]]:
    """构造手写因子数据（确定性）。"""
    rng = random.Random(42)
    result = {}
    d = datetime.date.fromisoformat(start)
    end_d = datetime.date.fromisoformat(end)
    while d <= end_d:
        if d.weekday() < 5:
            result[d.isoformat()] = {f: rng.gauss(0, 0.01) for f in factors}
        d += datetime.timedelta(days=1)
    return result


import random

# ── 边界测试 ────────────────────────────────────────────────────────────────

class TestRegistryBoundary:
    def test_empty_registry(self):
        reg = FactorRegistry()
        with pytest.raises(Exception, match="可用因子 provider|可用|provider"):
            reg.fetch(["mkt_excess"], "2024-01-02", "2024-12-31")

    def test_invalid_date_range(self):
        reg = FactorRegistry()
        reg.register(RandomFactorProvider(), priority=10)
        with pytest.raises(ValueError, match="start.*> end"):
            reg.fetch(["mkt_excess"], "2024-12-31", "2024-01-02")

    def test_empty_factors(self):
        reg = FactorRegistry()
        with pytest.raises(ValueError, match="factors 必须非空"):
            reg.fetch([], "2024-01-02", "2024-12-31")

    def test_register_no_id_raises(self):
        class BadProvider(FactorProvider):
            provider_id = ""
            def fetch(self, factors, start, end):
                return {}
        reg = FactorRegistry()
        with pytest.raises(ValueError, match="provider_id"):
            reg.register(BadProvider())


class TestProviderBoundary:
    def test_random_provider_returns_data(self):
        p = RandomFactorProvider()
        result = p.fetch(["mkt_excess", "smb"], "2024-01-02", "2024-01-10")
        assert len(result) > 0
        assert all("mkt_excess" in row for row in result.values())
        assert all("smb" in row for row in result.values())

    def test_random_provider_weekday_only(self):
        """只返回工作日。"""
        p = RandomFactorProvider()
        # 2024-01-02 ~ 2024-01-09（含 6 个工作日 + 2 个周末）
        result = p.fetch(["mkt_excess"], "2024-01-02", "2024-01-09")
        for d in result:
            wd = datetime.date.fromisoformat(d).weekday()
            assert wd < 5, f"{d} 是周末"

    def test_random_provider_factor_characteristics(self):
        """rf 应稳定小正；mkt 漂移大。"""
        p = RandomFactorProvider()
        result = p.fetch(["mkt_excess", "rf"], "2024-01-02", "2024-12-31")
        mkt_returns = [row["mkt_excess"] for row in result.values()]
        rf_returns = [row["rf"] for row in result.values()]
        # rf 日波动应该很小（< 0.001）
        assert max(abs(r) for r in rf_returns) < 0.001, "rf 波动过大"
        # mkt 漂移更大（绝对均值 > rf）
        assert abs(sum(mkt_returns) / len(mkt_returns)) > abs(sum(rf_returns) / len(rf_returns))

    def test_random_provider_deterministic(self):
        """同一 seed 应产生相同结果。"""
        p1 = RandomFactorProvider()
        p2 = RandomFactorProvider()
        r1 = p1.fetch(["mkt_excess"], "2024-01-02", "2024-02-29")
        r2 = p2.fetch(["mkt_excess"], "2024-01-02", "2024-02-29")
        assert r1 == r2

    def test_manual_provider_set_get(self):
        p = ManualFactorProvider()
        p.add("2024-01-02", "mkt_excess", 0.012)
        p.add("2024-01-03", "mkt_excess", -0.005)
        result = p.fetch(["mkt_excess"], "2024-01-02", "2024-01-03")
        assert result["2024-01-02"]["mkt_excess"] == 0.012
        assert result["2024-01-03"]["mkt_excess"] == -0.005

    def test_manual_provider_filter_out_of_range(self):
        p = ManualFactorProvider({
            "2024-01-02": {"mkt_excess": 0.01},
            "2024-02-01": {"mkt_excess": 0.02},
        })
        result = p.fetch(["mkt_excess"], "2024-01-15", "2024-01-31")
        assert "2024-01-02" not in result
        assert "2024-02-01" not in result

    def test_manual_provider_filter_unknown_factor(self):
        p = ManualFactorProvider({"2024-01-02": {"mkt_excess": 0.01, "xxx": 0.5}})
        result = p.fetch(["mkt_excess"], "2024-01-02", "2024-01-02")
        assert "xxx" not in result["2024-01-02"]

    def test_csv_provider(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_file = Path(tmpdir) / "factor_test.csv"
            with open(csv_file, "w", encoding="utf-8") as f:
                f.write("date,mkt_excess,smb\n")
                f.write("2024-01-02,0.012,0.003\n")
                f.write("2024-01-03,-0.005,0.001\n")
                f.write("2024-01-04,0.008,-0.002\n")
            p = CsvFactorProvider(data_dir=tmpdir)
            result = p.fetch(["mkt_excess", "smb"], "2024-01-02", "2024-01-04")
            assert len(result) == 3
            assert result["2024-01-02"]["mkt_excess"] == 0.012

    def test_csv_provider_no_dir(self):
        p = CsvFactorProvider(data_dir="/nonexistent/path/that/does/not/exist")
        with pytest.raises(Exception, match="不存在|无法|空"):
            p.fetch(["mkt_excess"], "2024-01-02", "2024-12-31")

    def test_akshare_no_install_falls_back(self):
        """akshare 未安装时不应崩（应抛可识别异常）。"""
        p = AkshareFactorProvider()
        try:
            import akshare  # noqa: F401
            pytest.skip("akshare 已安装，跳过本测试")
        except ImportError:
            with pytest.raises(Exception, match="未安装|akshare"):
                p.fetch(["mkt_excess"], "2024-01-02", "2024-12-31")

    def test_tushare_no_token(self):
        """tushare 无 token 时抛 ProviderNetworkError。"""
        old = os.environ.pop("TUSHARE_TOKEN", None)
        try:
            p = TushareFactorProvider()
            try:
                import tushare  # noqa: F401
            except ImportError:
                pytest.skip("tushare 未安装")
            with pytest.raises(Exception, match="TUSHARE_TOKEN|token"):
                p.fetch(["mkt_excess"], "2024-01-02", "2024-12-31")
        finally:
            if old:
                os.environ["TUSHARE_TOKEN"] = old


# ── 标准化测试 ─────────────────────────────────────────────────────────────

class TestFactorNameNormalization:
    def test_aliases(self):
        assert normalize_factor_name("MKT") == "mkt_excess"
        assert normalize_factor_name("size") == "smb"
        assert normalize_factor_name("value") == "hml"
        assert normalize_factor_name("quality") == "rmw"
        assert normalize_factor_name("investment") == "cma"
        assert normalize_factor_name("momentum") == "mom"
        assert normalize_factor_name("risk_free") == "rf"

    def test_canonical_unchanged(self):
        assert normalize_factor_name("mkt_excess") == "mkt_excess"
        assert normalize_factor_name("smb") == "smb"

    def test_unknown_passthrough(self):
        assert normalize_factor_name("xxx") == "xxx"


# ── Registry 调度测试 ─────────────────────────────────────────────────────

class TestRegistryDispatch:
    def test_register_and_fetch(self):
        reg = FactorRegistry()
        reg.register(RandomFactorProvider(), priority=10)
        result = reg.fetch(["mkt_excess"], "2024-01-02", "2024-01-10")
        assert "2024-01-02" in result

    def test_priority_fallback(self):
        """高优先级 provider 失败 → fallback 到低优先级。"""
        class FailProvider(FactorProvider):
            provider_id = "fail"
            def fetch(self, factors, start, end):
                from quant.data.contract import ProviderNetworkError
                raise ProviderNetworkError("simulated failure", retryable=False)

        reg = FactorRegistry()
        reg.register(FailProvider(), priority=10)
        reg.register(RandomFactorProvider(), priority=20)
        result = reg.fetch(["mkt_excess"], "2024-01-02", "2024-01-10")
        assert len(result) > 0
        assert reg.metrics["fallback"] == 1

    def test_specific_provider(self):
        reg = FactorRegistry()
        reg.register(RandomFactorProvider(), priority=10)
        reg.register(ManualFactorProvider({"2024-01-02": {"mkt_excess": 0.999}}),
                     priority=20)
        result = reg.fetch(["mkt_excess"], "2024-01-02", "2024-01-02", provider="manual_factor")
        assert result["2024-01-02"]["mkt_excess"] == 0.999

    def test_specific_provider_not_found(self):
        reg = FactorRegistry()
        reg.register(RandomFactorProvider(), priority=10)
        with pytest.raises(Exception, match="不存在"):
            reg.fetch(["mkt_excess"], "2024-01-02", "2024-01-10", provider="nonexistent")

    def test_disable_provider(self):
        reg = FactorRegistry()
        reg.register(RandomFactorProvider(), priority=10, provider_id="p1")
        reg.register(RandomFactorProvider(), priority=20, provider_id="p2")
        reg.disable("p1")
        # 仅 p2 应被使用
        providers = reg.list_providers()
        assert providers[0]["enabled"] is False
        assert providers[1]["enabled"] is True

    def test_unregister(self):
        reg = FactorRegistry()
        reg.register(RandomFactorProvider(), priority=10, provider_id="p1")
        reg.unregister("p1")
        assert len(reg.list_providers()) == 0


# ── 缓存测试 ──────────────────────────────────────────────────────────────

class TestCache:
    def test_cache_hit(self):
        reg = FactorRegistry(cache_ttl_sec=10)
        reg.register(RandomFactorProvider(), priority=10)
        # 第一次：缓存未命中
        r1 = reg.fetch(["mkt_excess"], "2024-01-02", "2024-01-10")
        assert reg.metrics["cache_hits"] == 0
        # 第二次：缓存命中
        r2 = reg.fetch(["mkt_excess"], "2024-01-02", "2024-01-10")
        assert reg.metrics["cache_hits"] == 1
        assert r1 == r2

    def test_cache_disabled(self):
        reg = FactorRegistry(enable_cache=False)
        reg.register(RandomFactorProvider(), priority=10)
        reg.fetch(["mkt_excess"], "2024-01-02", "2024-01-10")
        reg.fetch(["mkt_excess"], "2024-01-02", "2024-01-10")
        assert reg.metrics["cache_hits"] == 0

    def test_cache_ttl(self):
        reg = FactorRegistry(cache_ttl_sec=0.1)
        reg.register(RandomFactorProvider(), priority=10)
        reg.fetch(["mkt_excess"], "2024-01-02", "2024-01-10")
        time.sleep(0.15)
        reg.fetch(["mkt_excess"], "2024-01-02", "2024-01-10")
        # TTL 过期，cache_hits 应不变
        assert reg.metrics["cache_hits"] == 0

    def test_cache_different_keys(self):
        reg = FactorRegistry(cache_ttl_sec=10)
        reg.register(RandomFactorProvider(), priority=10)
        reg.fetch(["mkt_excess"], "2024-01-02", "2024-01-10")
        # 不同因子：不命中
        reg.fetch(["smb"], "2024-01-02", "2024-01-10")
        assert reg.metrics["cache_hits"] == 0


# ── 熔断器测试 ────────────────────────────────────────────────────────────

class TestCircuitBreaker:
    def test_breaker_lifecycle(self, monkeypatch):
        class FakeTime:
            def __init__(self):
                self.now = 0.0

            def monotonic(self):
                return self.now

            def sleep(self, seconds):
                self.now += seconds

        fake_time = FakeTime()
        monkeypatch.setattr(factor_registry_module, "time", fake_time)
        cb = FactorCircuitBreaker(failure_threshold=3, cooldown_sec=0.05)
        for _ in range(3):
            cb.record_failure()
        assert cb.state == "OPEN"
        assert not cb.can_try()
        fake_time.now = cb.cooldown_sec
        assert cb.can_try()
        assert cb.state == "HALF_OPEN"

    def test_breaker_in_registry(self):
        """连续失败触发熔断，后续被跳过。"""
        class FailProvider(FactorProvider):
            provider_id = "fail"
            def fetch(self, factors, start, end):
                from quant.data.contract import ProviderNetworkError
                raise ProviderNetworkError("simulated", retryable=False)

        reg = FactorRegistry()
        reg.register(FailProvider(), priority=10)
        reg.register(RandomFactorProvider(), priority=20)
        # 触发熔断（默认阈值 5）
        for _ in range(5):
            reg.fetch(["mkt_excess"], "2024-01-02", "2024-01-10")
        # 现在 fail_provider 应熔断
        states = [e["state"] for e in reg.list_providers() if e["id"] == "fail"]
        assert states[0] == "OPEN"


# ── 集成测试 ──────────────────────────────────────────────────────────────

class TestIntegrationWithMultiFactor:
    """与 M1 多因子归因引擎的集成测试。"""

    def test_end_to_end_attribution(self):
        """完整链路：RandomFactor → FactorRegistry → MultiFactorAttribution。"""
        reg = FactorRegistry()
        reg.register(RandomFactorProvider(), priority=10)

        fr = reg.fetch_canonical(
            factors=["mkt_excess", "smb", "hml"],
            start="2024-01-02", end="2024-12-31",
        )
        assert fr.n_days > 200
        assert len(fr.dates) == fr.n_days

        # 构造组合收益：portfolio = 0.3·mkt + 0.5·smb - 0.2·hml + α
        # benchmark = mkt
        # active = -0.7·mkt + 0.5·smb - 0.2·hml + α
        dates = fr.dates
        portfolio = {}
        benchmark = {}
        rng = random.Random(42)
        for d in dates:
            mkt, smb, hml = fr.get_row(d)
            benchmark[d] = mkt
            portfolio[d] = 0.3 * mkt + 0.5 * smb - 0.2 * hml + rng.gauss(0, 0.001)

        result = MultiFactorAttributionEngine.compute(
            portfolio, benchmark, fr,
            factor_names=["mkt_excess", "smb", "hml"],
        )
        assert result.n_days > 200
        # 估计 β 应近似 [-0.7, 0.5, -0.2]（误差 < 0.3）
        true_betas = [-0.7, 0.5, -0.2]
        for est, true in zip(result.regression.betas, true_betas, strict=False):
            assert abs(est - true) < 0.3, f"β={est:.3f} 与真实 {true:.3f} 差距过大"


# ── 性能压测 ──────────────────────────────────────────────────────────────

class TestPerformance:
    def test_registry_fetch_1000_days_under_100ms(self):
        reg = FactorRegistry()
        reg.register(RandomFactorProvider(), priority=10)
        t0 = time.monotonic()
        reg.fetch(["mkt_excess", "smb", "hml", "mom", "rf"],
                  "2020-01-02", "2023-12-31")
        elapsed_ms = (time.monotonic() - t0) * 1000
        # 1000 交易日 × 5 因子应 < 100ms
        assert elapsed_ms < 100, f"1000 天 fetch 应 < 100ms，实际 {elapsed_ms:.1f}ms"

    def test_concurrent_fetch_thread_safe(self):
        """20 线程并发 fetch，metrics 不应为非法类型。"""
        reg = FactorRegistry()
        reg.register(RandomFactorProvider(), priority=10)

        errors = []
        def worker():
            try:
                reg.fetch(["mkt_excess"], "2024-01-02", "2024-01-30")
            except Exception as e:
                errors.append(str(e))

        threads = [threading.Thread(target=worker) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        # metrics 应全是 int
        for k, v in reg.metrics.items():
            assert isinstance(v, int), f"metrics[{k}]={v!r} 不是 int"


# ── 真实场景测试（手动 + 集成）────────────────────────────────────────────

class TestRealWorkflow:
    def test_manual_factor_for_backtest_research(self):
        """典型回测研究场景：手动输入因子 → 归因。"""
        # 1. 手动构造因子数据
        manual = ManualFactorProvider({
            "2024-01-02": {"mkt_excess": 0.012, "smb": 0.003, "hml": -0.002, "rf": 0.0002},
            "2024-01-03": {"mkt_excess": -0.005, "smb": 0.001, "hml": 0.001, "rf": 0.0002},
            "2024-01-04": {"mkt_excess": 0.008, "smb": -0.001, "hml": 0.003, "rf": 0.0002},
            "2024-01-05": {"mkt_excess": 0.015, "smb": 0.002, "hml": -0.001, "rf": 0.0002},
            "2024-01-08": {"mkt_excess": -0.003, "smb": 0.0, "hml": 0.002, "rf": 0.0002},
            "2024-01-09": {"mkt_excess": 0.011, "smb": 0.001, "hml": -0.002, "rf": 0.0002},
            "2024-01-10": {"mkt_excess": 0.007, "smb": -0.001, "hml": 0.001, "rf": 0.0002},
            "2024-01-11": {"mkt_excess": 0.004, "smb": 0.002, "hml": 0.0, "rf": 0.0002},
            "2024-01-12": {"mkt_excess": -0.002, "smb": -0.001, "hml": 0.001, "rf": 0.0002},
            "2024-01-15": {"mkt_excess": 0.009, "smb": 0.001, "hml": 0.002, "rf": 0.0002},
            "2024-01-16": {"mkt_excess": 0.006, "smb": 0.0, "hml": -0.001, "rf": 0.0002},
            "2024-01-17": {"mkt_excess": 0.003, "smb": 0.001, "hml": 0.001, "rf": 0.0002},
        })
        reg = FactorRegistry()
        reg.register(manual, priority=10)

        fr = reg.fetch_canonical(
            factors=["mkt_excess", "smb", "hml"],
            start="2024-01-02", end="2024-01-17",
        )
        assert fr.n_days == 12

        # 2. 构造组合收益：
        #    portfolio = 0.3·mkt + 0.5·smb - 0.3·hml + α
        #    benchmark = mkt
        #    active = -0.7·mkt + 0.5·smb - 0.3·hml + α
        portfolio = {}
        benchmark = {}
        for d in fr.dates:
            r = fr.get_row(d)
            mkt, smb, hml = r[0], r[1], r[2]
            benchmark[d] = mkt
            portfolio[d] = 0.3 * mkt + 0.5 * smb - 0.3 * hml + 0.0002

        # 3. 归因
        result = MultiFactorAttributionEngine.compute(
            portfolio, benchmark, fr,
            factor_names=["mkt_excess", "smb", "hml"],
        )
        # β 估计应接近 active β（误差 < 0.4）
        true_betas = [-0.7, 0.5, -0.3]
        for est, true in zip(result.regression.betas, true_betas, strict=False):
            assert abs(est - true) < 0.4, f"β={est:.3f} vs {true}"
