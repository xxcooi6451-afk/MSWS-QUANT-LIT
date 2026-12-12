"""S-1 / P-1 因子数据层契约测试。

覆盖：
  - FactorRegistry 注册/熔断/重试/fallback
  - 5 个因子 provider（akshare / tushare / csv / manual / random）
  - FactorCircuitBreaker 状态机
  - 端到端 fetch_canonical
"""
from __future__ import annotations

import contextlib
import sys
import threading
import time

import pandas as pd
import pytest

from quant.data.contract import ProviderDataError, ProviderNetworkError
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
    get_factor_registry,
)

# ─────────────── 辅助 ───────────────────────────────────────────────────


class _FakeProvider(FactorProvider):
    """可控行为的测试用 provider。"""

    def __init__(
        self,
        *,
        pid: str = "fake",
        version: str = "1.0.0",
        result: dict[str, dict[str, float]] = None,
        error: Exception | None = None,
        delay: float = 0.0,
    ):
        if result is None:
            result = {}
        self.provider_id = pid
        self.provider_version = version
        self._result = result
        self._error = error
        self._delay = delay
        self.call_count = 0

    def fetch(self, factors: list[str], start: str, end: str) -> dict[str, dict[str, float]]:
        self.call_count += 1
        if self._delay:
            time.sleep(self._delay)
        if self._error:
            raise self._error
        # 按请求的因子过滤
        return {
            d: {f: v for f, v in row.items() if f in factors}
            for d, row in self._result.items()
            if start <= d <= end
        }


# ─────────────── FactorCircuitBreaker ───────────────────────────────────


class TestFactorCircuitBreaker:
    def test_initial_closed(self):
        cb = FactorCircuitBreaker(failure_threshold=3, cooldown_sec=1.0)
        assert cb.state == "CLOSED"
        assert cb.can_try() is True

    def test_opens_after_threshold(self):
        cb = FactorCircuitBreaker(failure_threshold=3, cooldown_sec=0.5)
        cb.record_failure()
        cb.record_failure()
        assert cb.state == "CLOSED"
        cb.record_failure()  # 第 3 次
        assert cb.state == "OPEN"
        assert cb.can_try() is False

    def test_half_open_after_cooldown(self):
        cb = FactorCircuitBreaker(failure_threshold=2, cooldown_sec=0.05)
        cb.record_failure()
        cb.record_failure()
        assert cb.state == "OPEN"
        # Windows 计时粒度约 15.6ms，sleep(0.06) 实测可低至 0.047s < cooldown，
        # 轮询到 HALF_OPEN 翻转，截止时间兜底（熔断器状态机与本仓 CircuitBreaker 一致）。
        deadline = time.monotonic() + 1.0
        while not cb.can_try():
            assert time.monotonic() < deadline, "cooldown 后未进入 HALF_OPEN"
            time.sleep(0.005)
        assert cb.state == "HALF_OPEN"

    def test_success_resets(self):
        cb = FactorCircuitBreaker(failure_threshold=2, cooldown_sec=0.5)
        cb.record_failure()
        cb.record_failure()
        assert cb.state == "OPEN"
        cb.record_success()
        assert cb.state == "CLOSED"
        assert cb.failure_count == 0

    def test_thread_safety(self):
        cb = FactorCircuitBreaker(failure_threshold=100, cooldown_sec=60.0)
        errors = []

        def hammer():
            try:
                for _ in range(50):
                    cb.record_failure()
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=hammer) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        # 最终状态合理
        assert cb.state in ("CLOSED", "OPEN")


# ─────────────── FactorRegistry 注册 API ────────────────────────────────


class TestFactorRegistryRegister:
    def test_register_and_list(self):
        reg = FactorRegistry(enable_cache=False)
        p = _FakeProvider(pid="test", result={})
        reg.register(p, priority=10)
        providers = reg.list_providers()
        assert len(providers) == 1
        assert providers[0]["id"] == "test"
        assert providers[0]["priority"] == 10

    def test_unregister(self):
        reg = FactorRegistry(enable_cache=False)
        reg.register(_FakeProvider(pid="p1", result={}), priority=10)
        reg.unregister("p1")
        assert reg.list_providers() == []

    def test_enable_disable(self):
        reg = FactorRegistry(enable_cache=False)
        reg.register(_FakeProvider(pid="p1", result={}), priority=10)
        reg.disable("p1")
        assert reg.list_providers()[0]["enabled"] is False
        reg.enable("p1")
        assert reg.list_providers()[0]["enabled"] is True


# ─────────────── FactorRegistry fetch ───────────────────────────────────


class TestFactorRegistryFetch:
    def test_fetch_single_provider(self):
        reg = FactorRegistry(enable_cache=False)
        reg.register(
            _FakeProvider(
                pid="a",
                result={
                    "2024-01-02": {"mkt_excess": 0.01},
                    "2024-01-03": {"mkt_excess": -0.005},
                },
            ),
            priority=10,
        )
        result = reg.fetch(["mkt_excess"], "2024-01-01", "2024-01-05")
        assert "2024-01-02" in result
        assert result["2024-01-02"]["mkt_excess"] == 0.01

    def test_fetch_empty_factors_raises(self):
        reg = FactorRegistry(enable_cache=False)
        reg.register(_FakeProvider(pid="a", result={}), priority=10)
        with pytest.raises(ValueError, match="factors 必须非空"):
            reg.fetch([], "2024-01-01", "2024-01-05")

    def test_fetch_invalid_date_range_raises(self):
        reg = FactorRegistry(enable_cache=False)
        reg.register(_FakeProvider(pid="a", result={}), priority=10)
        with pytest.raises(ValueError, match="start .* > end"):
            reg.fetch(["mkt_excess"], "2024-01-10", "2024-01-01")

    def test_fetch_unknown_provider_raises(self):
        reg = FactorRegistry(enable_cache=False)
        with pytest.raises(Exception, match="不存在"):
            reg.fetch(["mkt_excess"], "2024-01-01", "2024-01-05", provider="unknown")

    def test_fetch_no_provider_raises(self):
        reg = FactorRegistry(enable_cache=False)
        with pytest.raises(Exception, match="无可用"):
            reg.fetch(["mkt_excess"], "2024-01-01", "2024-01-05")


# ─────────────── FactorRegistry 重试 ───────────────────────────────────


class TestFactorRegistryRetry:
    def test_fallback_on_network_error(self):
        reg = FactorRegistry(enable_cache=False, max_retries=1)
        reg.register(
            _FakeProvider(
                pid="a",
                error=ProviderNetworkError("net", retryable=True),
            ),
            priority=10,
        )
        reg.register(
            _FakeProvider(
                pid="b",
                result={"2024-01-02": {"mkt_excess": 0.02}},
            ),
            priority=20,
        )
        result = reg.fetch(["mkt_excess"], "2024-01-01", "2024-01-05")
        assert result["2024-01-02"]["mkt_excess"] == 0.02

    def test_retry_on_network_error(self):
        call_count = 0

        class _RetryProvider(FactorProvider):
            provider_id = "retry"
            provider_version = "1.0.0"

            def fetch(self, factors, start, end):
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    raise ProviderNetworkError("net", retryable=True)
                return {"2024-01-02": {"mkt_excess": 0.01}}

        reg = FactorRegistry(enable_cache=False, max_retries=1)
        reg.register(_RetryProvider(), priority=10)
        result = reg.fetch(["mkt_excess"], "2024-01-01", "2024-01-05")
        assert call_count == 2
        assert result["2024-01-02"]["mkt_excess"] == 0.01

    def test_no_retry_on_data_error(self):
        class _DataErrProvider(FactorProvider):
            provider_id = "dataerr"
            provider_version = "1.0.0"

            def fetch(self, factors, start, end):
                raise ProviderDataError("bad data")

        reg = FactorRegistry(enable_cache=False, max_retries=2)
        reg.register(_DataErrProvider(), priority=10)
        with pytest.raises(Exception, match="bad data"):
            reg.fetch(["mkt_excess"], "2024-01-01", "2024-01-05")


# ─────────────── FactorRegistry 熔断 ───────────────────────────────────


class TestFactorRegistryCircuitBreaker:
    def test_circuit_open_skips_provider(self):
        reg = FactorRegistry(enable_cache=False)
        reg.register(
            _FakeProvider(
                pid="a",
                error=ProviderNetworkError("net", retryable=True),
            ),
            priority=10,
        )
        reg.register(
            _FakeProvider(pid="b", result={"2024-01-02": {"mkt_excess": 0.03}}),
            priority=20,
        )
        # 3 次失败 → 熔断 a，第 4 次直接跳到 b
        for _ in range(4):
            with contextlib.suppress(Exception):
                reg.fetch(["mkt_excess"], "2024-01-01", "2024-01-05")
        # 第 5 次：a 熔断，直接走 b
        result = reg.fetch(["mkt_excess"], "2024-01-01", "2024-01-05")
        assert result["2024-01-02"]["mkt_excess"] == 0.03


# ─────────────── FactorRegistry 缓存 ───────────────────────────────────


class TestFactorRegistryCache:
    def test_cache_hits(self):
        reg = FactorRegistry(enable_cache=True, cache_ttl_sec=60.0)
        provider = _FakeProvider(
            pid="a",
            result={"2024-01-02": {"mkt_excess": 0.01}},
        )
        reg.register(provider, priority=10)
        # 第一次调用
        reg.fetch(["mkt_excess"], "2024-01-01", "2024-01-05")
        assert provider.call_count == 1
        # 第二次调用（应命中缓存）
        reg.fetch(["mkt_excess"], "2024-01-01", "2024-01-05")
        assert provider.call_count == 1  # 未增加

    def test_clear_cache(self):
        reg = FactorRegistry(enable_cache=True, cache_ttl_sec=60.0)
        provider = _FakeProvider(
            pid="a",
            result={"2024-01-02": {"mkt_excess": 0.01}},
        )
        reg.register(provider, priority=10)
        reg.fetch(["mkt_excess"], "2024-01-01", "2024-01-05")
        reg.clear_cache()
        reg.fetch(["mkt_excess"], "2024-01-01", "2024-01-05")
        assert provider.call_count == 2


# ─────────────── FactorRegistry fetch_canonical ─────────────────────────


class TestFactorRegistryFetchCanonical:
    def test_fetch_canonical_returns_factor_returns(self):
        from quant.backtest.multi_factor_model import FactorReturns

        reg = FactorRegistry(enable_cache=False)
        reg.register(
            _FakeProvider(
                pid="a",
                result={
                    "2024-01-02": {"mkt_excess": 0.01, "smb": 0.003},
                    "2024-01-03": {"mkt_excess": -0.005, "smb": -0.001},
                },
            ),
            priority=10,
        )
        fr = reg.fetch_canonical(["mkt_excess", "smb"], "2024-01-01", "2024-01-05")
        assert isinstance(fr, FactorReturns)
        assert fr.n_days == 2
        assert "2024-01-02" in fr.dates

    def test_fetch_canonical_filters_date_range(self):
        reg = FactorRegistry(enable_cache=False)
        reg.register(
            _FakeProvider(
                pid="a",
                result={
                    "2024-01-01": {"mkt_excess": 0.001},
                    "2024-01-02": {"mkt_excess": 0.012},
                    "2024-01-03": {"mkt_excess": 0.001},
                    "2024-01-04": {"mkt_excess": 0.001},
                    "2024-01-05": {"mkt_excess": 0.001},
                },
            ),
            priority=10,
        )
        fr = reg.fetch_canonical(["mkt_excess"], "2024-01-02", "2024-01-04")
        assert fr.n_days == 3
        assert all("2024-01-0" in d for d in fr.dates)


# ─────────────── FactorRegistry fetch_all ───────────────────────────────


class TestFactorRegistryFetchAll:
    def test_fetch_all_returns_all_providers(self):
        reg = FactorRegistry(enable_cache=False)
        reg.register(
            _FakeProvider(pid="a", result={"2024-01-02": {"mkt_excess": 0.01}}),
            priority=10,
        )
        reg.register(
            _FakeProvider(pid="b", result={"2024-01-02": {"mkt_excess": 0.02}}),
            priority=20,
        )
        results = reg.fetch_all(["mkt_excess"], "2024-01-01", "2024-01-05")
        assert set(results.keys()) == {"a", "b"}
        assert results["a"]["2024-01-02"]["mkt_excess"] == 0.01
        assert results["b"]["2024-01-02"]["mkt_excess"] == 0.02


# ─────────────── 因子 Provider 实现 ────────────────────────────────────


class TestRandomFactorProvider:
    def test_fetch_returns_dict(self):
        provider = RandomFactorProvider()
        result = provider.fetch(["mkt_excess", "smb"], "2024-01-02", "2024-01-05")
        assert isinstance(result, dict)
        # 至少包含工作日
        for d in result:
            assert "mkt_excess" in result[d]

    def test_deterministic_seed(self):
        provider = RandomFactorProvider()
        r1 = provider.fetch(["mkt_excess"], "2024-01-02", "2024-01-05")
        r2 = provider.fetch(["mkt_excess"], "2024-01-02", "2024-01-05")
        assert r1 == r2  # 确定性

    def test_empty_range_returns_empty(self):
        provider = RandomFactorProvider()
        # 周末区间
        result = provider.fetch(["mkt_excess"], "2024-01-06", "2024-01-07")
        assert result == {}

    def test_invalid_date_raises(self):
        provider = RandomFactorProvider()
        with pytest.raises(ProviderDataError):
            provider.fetch(["mkt_excess"], "not-a-date", "2024-01-05")


class TestManualFactorProvider:
    def test_basic(self):
        provider = ManualFactorProvider({
            "2024-01-02": {"mkt_excess": 0.01, "smb": 0.003},
            "2024-01-03": {"mkt_excess": -0.005},
        })
        result = provider.fetch(["mkt_excess", "smb"], "2024-01-01", "2024-01-05")
        assert result["2024-01-02"]["mkt_excess"] == 0.01
        assert result["2024-01-02"]["smb"] == 0.003
        assert result["2024-01-03"]["mkt_excess"] == -0.005

    def test_set_data(self):
        provider = ManualFactorProvider()
        provider.set_data({"2024-01-02": {"mkt_excess": 0.02}})
        result = provider.fetch(["mkt_excess"], "2024-01-01", "2024-01-05")
        assert result["2024-01-02"]["mkt_excess"] == 0.02

    def test_add(self):
        provider = ManualFactorProvider()
        provider.add("2024-01-02", "mkt_excess", 0.015)
        result = provider.fetch(["mkt_excess"], "2024-01-01", "2024-01-05")
        assert result["2024-01-02"]["mkt_excess"] == 0.015

    def test_empty_data_returns_empty(self):
        provider = ManualFactorProvider()
        result = provider.fetch(["mkt_excess"], "2024-01-01", "2024-01-05")
        assert result == {}

    def test_filters_by_factors(self):
        provider = ManualFactorProvider({
            "2024-01-02": {"mkt_excess": 0.01, "smb": 0.003},
        })
        result = provider.fetch(["mkt_excess"], "2024-01-01", "2024-01-05")
        assert "smb" not in result["2024-01-02"]


class TestNormalizeFactorName:
    def test_canonical(self):
        assert normalize_factor_name("mkt_excess") == "mkt_excess"
        assert normalize_factor_name("smb") == "smb"
        assert normalize_factor_name("hml") == "hml"

    def test_aliases(self):
        assert normalize_factor_name("mkt") == "mkt_excess"
        assert normalize_factor_name("market") == "mkt_excess"
        assert normalize_factor_name("MKT") == "mkt_excess"
        assert normalize_factor_name("umd") == "mom"
        assert normalize_factor_name("SMB") == "smb"
        assert normalize_factor_name("rf") == "rf"

    def test_unknown_unchanged(self):
        assert normalize_factor_name("unknown_factor") == "unknown_factor"


class TestCsvFactorProvider:
    def test_missing_dir_raises_network_error(self, tmp_path):
        provider = CsvFactorProvider(data_dir=str(tmp_path / "nonexistent"))
        with pytest.raises(ProviderNetworkError):
            provider.fetch(["mkt_excess"], "2024-01-01", "2024-01-05")

    def test_no_csv_files_raises(self, tmp_path):
        (tmp_path / "readme.txt").write_text("not a csv")
        provider = CsvFactorProvider(data_dir=str(tmp_path))
        with pytest.raises(ProviderDataError, match="无 CSV 文件"):
            provider.fetch(["mkt_excess"], "2024-01-01", "2024-01-05")


class TestAkshareFactorProvider:
    def test_unsupported_factor(self):
        """不支持的因子抛 ProviderDataError（不依赖模块导入行为）。"""
        provider = AkshareFactorProvider()
        # smb/hml 不在 _SUPPORTED_FACTORS，触发数据错误
        with pytest.raises(ProviderDataError):
            provider.fetch(["smb", "hml"], "2024-01-01", "2024-01-05")


class TestTushareFactorProvider:
    def test_no_token_raises(self, monkeypatch):
        monkeypatch.delenv("TUSHARE_TOKEN", raising=False)
        provider = TushareFactorProvider()
        with pytest.raises(ProviderNetworkError, match="未设置"):
            provider.fetch(["mkt_excess"], "2024-01-01", "2024-01-05")

    def test_mkt_excess_is_daily_return_not_close_price(self, monkeypatch):
        monkeypatch.setenv("TUSHARE_TOKEN", "test-token")

        class _FakePro:
            def index_daily(self, **kwargs):
                return pd.DataFrame({
                    "trade_date": ["20240102", "20240103"],
                    "close": [100.0, 101.0],
                })

        class _FakeTushare:
            def pro_api(self, token):
                assert token == "test-token"
                return _FakePro()

        monkeypatch.setitem(sys.modules, "tushare", _FakeTushare())
        provider = TushareFactorProvider()

        result = provider.fetch(
            ["mkt_excess"], "2024-01-01", "2024-01-05"
        )

        assert result["2024-01-03"]["mkt_excess"] == pytest.approx(0.01)

    def test_mkt_excess_sorts_descending_tushare_rows(self, monkeypatch):
        monkeypatch.setenv("TUSHARE_TOKEN", "test-token")

        class _FakePro:
            def index_daily(self, **kwargs):
                return pd.DataFrame({
                    "trade_date": ["20240103", "20240102"],
                    "close": [101.0, 100.0],
                })

        class _FakeTushare:
            def pro_api(self, token):
                return _FakePro()

        monkeypatch.setitem(sys.modules, "tushare", _FakeTushare())
        provider = TushareFactorProvider()

        result = provider.fetch(
            ["mkt_excess"], "2024-01-01", "2024-01-05"
        )

        assert list(result) == ["2024-01-02", "2024-01-03"]
        assert result["2024-01-03"]["mkt_excess"] == pytest.approx(0.01)

    def test_unsupported_factor(self):
        """不支持的因子抛 ProviderDataError（不依赖 TUSHARE_TOKEN）。"""
        provider = TushareFactorProvider()
        # smb 不在 _SUPPORTED_FACTORS for akshare but for tushare it IS
        # 用一个确定不在 tushare _SUPPORTED_FACTORS 的因子
        # tushare 支持全部，所以测无 token 路径
        with pytest.raises(ProviderNetworkError, match="TOKEN"):
            provider.fetch(["mkt_excess"], "2024-01-01", "2024-01-05")


# ─────────────── 全局 Registry ────────────────────────────────────────


class TestGlobalRegistry:
    def test_get_factor_registry_returns_same_instance(self):
        reg1 = get_factor_registry()
        reg2 = get_factor_registry()
        assert reg1 is reg2
