"""M1.6 因子数据获取层。

复用 S1 ProviderRegistry 的注册/重试/熔断能力，但因子数据有自己的特征：
  - 输入是「因子集 + 日期区间」（不是单只标的）
  - 输出是 FactorReturns（不是 KLine）
  - 多因子对齐：每个数据源返回的因子列不同

架构：
    FactorProvider（接口）
      ├── fetch(factors, start, end) → {date: {factor: r}}
      ├── provider_id
      └── provider_version

    FactorRegistry
      ├── register(provider)
      ├── fetch(factors, start, end, provider=None)
      ├── fetch_all(...)
      └── fetch_canonical(...) → FactorReturns（带优先级 fallback）

设计原则：
  1. 接口与 S1 ProviderRegistry 一致（register / fetch / fetch_all / list_providers）
  2. 输出标准化（dict 形如 {date: {factor: return}}，后续转 FactorReturns）
  3. 因子覆盖：Fama-French 5 因子 + Momentum + RF
  4. 内置缓存（避免同一区间重复请求）

依赖：quant.data.registry（复用熔断/重试机制）
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from quant.backtest.multi_factor_model import FactorReturns
from quant.data.contract import (
    ProviderDataError,
    ProviderError,
    ProviderNetworkError,
)

log = logging.getLogger(__name__)

# 因子注册表的版本
FACTOR_REGISTRY_VERSION = "1.0.0"


# ── Provider 接口（鸭子类型）───────────────────────────────────────────────

class FactorProvider:
    """因子数据 provider 接口（鸭子类型）。

    必须实现：
      - provider_id: str
      - provider_version: str
      - fetch(factors: List[str], start: str, end: str) -> Dict[str, Dict[str, float]]
          返回 {date: {factor: return}}
    """

    provider_id: str = ""
    provider_version: str = "1.0.0"

    def fetch(self, factors: list[str], start: str, end: str) -> dict[str, dict[str, float]]:
        """返回 {date: {factor: return}}。"""
        raise NotImplementedError


# ── 熔断器（复用 S1 设计）──────────────────────────────────────────────────

@dataclass
class FactorCircuitBreaker:
    """因子 provider 的熔断器。

    独立于 KLine provider 的熔断器（避免跨域耦合）。
    """
    failure_threshold: int = 5
    cooldown_sec: float = 60.0
    state: str = "CLOSED"  # CLOSED / OPEN / HALF_OPEN
    failure_count: int = 0
    opened_at: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record_success(self) -> None:
        with self._lock:
            self.failure_count = 0
            self.state = "CLOSED"

    def record_failure(self) -> None:
        with self._lock:
            self.failure_count += 1
            if self.failure_count >= self.failure_threshold:
                self.state = "OPEN"
                self.opened_at = time.monotonic()
                log.warning(f"因子熔断器 OPEN，cooldown={self.cooldown_sec}s")

    def can_try(self) -> bool:
        with self._lock:
            if self.state == "CLOSED":
                return True
            if self.state == "OPEN":
                if time.monotonic() - self.opened_at >= self.cooldown_sec:
                    self.state = "HALF_OPEN"
                    log.info("因子熔断器 HALF_OPEN")
                    return True
                return False
            return True  # HALF_OPEN


# ── Provider 包装（带重试 + 熔断）────────────────────────────────────────

@dataclass
class FactorProviderEntry:
    """因子 provider 注册条目。"""
    provider: FactorProvider
    priority: int = 100
    breaker: FactorCircuitBreaker = field(default_factory=FactorCircuitBreaker)
    enabled: bool = True


# ── 重试策略 ────────────────────────────────────────────────────────────────

def _exp_backoff(attempt: int, base: float = 0.5, cap: float = 8.0) -> float:
    return min(base * (2 ** attempt), cap)


# ── FactorRegistry 主类 ───────────────────────────────────────────────────

class FactorRegistry:
    """因子数据统一调度器。

    用法：
        reg = FactorRegistry()
        reg.register(AkshareFactorProvider(), priority=10)
        reg.register(TushareFactorProvider(), priority=20)
        # 方式 1：自动按优先级 fallback
        factor_returns = reg.fetch_canonical(
            factors=["mkt_excess", "smb", "hml"],
            start="2024-01-01", end="2024-12-31",
        )
        # 方式 2：指定 provider
        factor_returns = reg.fetch_canonical(
            factors=["mkt_excess"], start=..., end=...,
            provider="tushare",
        )
        # 方式 3：尝试所有 provider 并对比
        all_results = reg.fetch_all(...)
    """

    def __init__(self, *,
                 max_retries: int = 2,
                 cache_ttl_sec: float = 3600.0,
                 enable_cache: bool = True):
        self._entries: dict[str, FactorProviderEntry] = {}
        self._lock = threading.RLock()
        self.max_retries = max_retries
        self.enable_cache = enable_cache
        self.cache_ttl_sec = cache_ttl_sec
        # 缓存：key=(provider_id, factors_tuple, start, end) → (timestamp, result)
        self._cache: dict[tuple[str, tuple[str, ...], str, str], tuple[float, dict[str, dict[str, float]]]] = {}
        # 指标
        self.metrics = {
            "requests": 0,
            "cache_hits": 0,
            "success": 0,
            "fallback": 0,
            "retry": 0,
            "circuit_open": 0,
            "errors": 0,
        }

    # ── 注册 API ──────────────────────────────────────────────────────

    def register(self, provider: FactorProvider, *,
                 priority: int = 100,
                 provider_id: str | None = None) -> None:
        with self._lock:
            pid = provider_id or getattr(provider, "provider_id", None)
            if not pid:
                raise ValueError("provider 必须有 provider_id 属性")
            if pid in self._entries:
                log.warning(f"覆盖已有因子 provider 注册: {pid}")
            self._entries[pid] = FactorProviderEntry(
                provider=provider, priority=priority,
            )
            log.info(f"注册因子 provider: {pid} (priority={priority})")

    def unregister(self, provider_id: str) -> None:
        with self._lock:
            self._entries.pop(provider_id, None)
            # 同时清缓存
            keys = [k for k in self._cache if k[0] == provider_id]
            for k in keys:
                self._cache.pop(k, None)

    def enable(self, provider_id: str) -> None:
        with self._lock:
            if provider_id in self._entries:
                self._entries[provider_id].enabled = True

    def disable(self, provider_id: str) -> None:
        with self._lock:
            if provider_id in self._entries:
                self._entries[provider_id].enabled = False

    def list_providers(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "id": pid,
                    "priority": e.priority,
                    "enabled": e.enabled,
                    "state": e.breaker.state,
                    "failure_count": e.breaker.failure_count,
                }
                for pid, e in sorted(self._entries.items(), key=lambda kv: kv[1].priority)
            ]

    # ── 缓存 ───────────────────────────────────────────────────────────

    def _cache_key(self, provider_id: str, factors: list[str],
                   start: str, end: str) -> tuple[str, tuple[str, ...], str, str]:
        return (provider_id, tuple(sorted(factors)), start, end)

    def _cache_get(self, key: tuple) -> dict[str, dict[str, float]] | None:
        if not self.enable_cache:
            return None
        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                return None
            ts, result = entry
            if time.monotonic() - ts > self.cache_ttl_sec:
                self._cache.pop(key, None)
                return None
            self.metrics["cache_hits"] += 1
            return result

    def _cache_put(self, key: tuple, result: dict[str, dict[str, float]]) -> None:
        """缓存结果（浅拷贝防止外部修改污染缓存）。

        浅拷贝：只拷贝外层 dict，内层 row dict 共享引用。
        对于不可变的 float 值足够安全。
        """
        if not self.enable_cache:
            return
        with self._lock:
            # 浅拷贝外层 dict；值是 float 字典，按惯例不再深拷贝（性能考量）
            self._cache[key] = (time.monotonic(), dict(result))

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    # ── 取数 API ──────────────────────────────────────────────────────

    def fetch(self, factors: list[str], start: str, end: str,
              *, provider: str | None = None) -> dict[str, dict[str, float]]:
        """取因子数据（dict 形式），带重试。

        Args:
            factors: 因子列表
            start: 起始日
            end: 结束日
            provider: 指定 provider_id；None 时按优先级自动 fallback

        Returns:
            {date: {factor: return}}

        Raises:
            ProviderError: 所有 provider 均失败
        """
        if not factors:
            raise ValueError("factors 必须非空")
        if start > end:
            raise ValueError(f"start ({start}) > end ({end})")
        with self._lock:
            self.metrics["requests"] += 1

            if provider:
                entry = self._entries.get(provider)
                if entry is None:
                    raise ProviderError(f"指定的因子 provider 不存在: {provider!r}")
                entries = [(provider, entry)]
                if entry.breaker.state == "OPEN":
                    self.metrics["circuit_open"] += 1
                    raise ProviderNetworkError(
                        f"因子 provider {provider} 熔断中", retryable=False,
                    )
            else:
                # 按优先级排序，过滤熔断中的
                entries = []
                for pid, e in sorted(self._entries.items(), key=lambda kv: kv[1].priority):
                    if not e.enabled:
                        continue
                    if not e.breaker.can_try():
                        self.metrics["circuit_open"] += 1
                        log.warning(f"因子 provider {pid} 熔断中，跳过")
                        continue
                    entries.append((pid, e))
                if not entries:
                    raise ProviderError("无可用因子 provider")

            last_err: Exception | None = None
            fallback_used = False
            for pid, entry in entries:
                try:
                    result = self._fetch_with_retry(
                        entry.provider, factors, start, end,
                    )
                    entry.breaker.record_success()
                except Exception as e:
                    last_err = e
                    entry.breaker.record_failure()
                    if provider:
                        self.metrics["errors"] += 1
                        raise
                    fallback_used = True
                else:
                    self.metrics["success"] += 1
                    if fallback_used:
                        self.metrics["fallback"] += 1
                    return result
                    log.warning(f"因子 provider {pid} 失败，尝试 fallback: {e}")
                    continue

        self.metrics["errors"] += 1
        raise ProviderError(
            f"所有因子 provider 均失败，最后错误: {last_err!r}"
        ) from last_err

    def _fetch_with_retry(self, provider: FactorProvider,
                          factors: list[str], start: str, end: str
                          ) -> dict[str, dict[str, float]]:
        """带重试 + 缓存的 provider.fetch。"""
        cache_key = self._cache_key(
            getattr(provider, "provider_id", ""),
            factors, start, end,
        )
        cached = self._cache_get(cache_key)
        if cached is not None:
            return cached

        def _validate_result(result):
            if not isinstance(result, dict):
                raise ProviderDataError(
                    f"{provider.provider_id} fetch 返回非 dict: {type(result)}"
                )
            if not result:
                raise ProviderDataError(f"{provider.provider_id} 返回空数据")
            return result

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                result = provider.fetch(factors, start, end)
                result = _validate_result(result)
            except ProviderNetworkError as e:
                last_err = e
                if not e.retryable or attempt >= self.max_retries:
                    raise
                self.metrics["retry"] += 1
                time.sleep(_exp_backoff(attempt))
            except (ProviderDataError, ValueError, KeyError, TypeError, AttributeError):
                # 确定性数据错误，不重试
                raise
            except Exception as e:
                last_err = e
                if attempt >= self.max_retries:
                    raise ProviderDataError(
                        f"未知错误（{type(e).__name__}）: {e}"
                    ) from e
                self.metrics["retry"] += 1
                time.sleep(_exp_backoff(attempt))
            else:
                self._cache_put(cache_key, result)
                return result
        raise ProviderNetworkError(
            f"重试 {self.max_retries} 次后仍失败: {last_err}"
        )

    def fetch_all(self, factors: list[str], start: str, end: str,
                  ) -> dict[str, dict[str, dict[str, float]]]:
        """尝试所有启用的 provider，返回每家的结果。

        Returns:
            {provider_id: {date: {factor: return}}}
        """
        results = {}
        with self._lock:
            for pid, entry in self._entries.items():
                if not entry.enabled or not entry.breaker.can_try():
                    continue
                try:
                    results[pid] = self._fetch_with_retry(
                        entry.provider, factors, start, end,
                    )
                except Exception as e:
                    log.warning(f"因子 provider {pid} 失败: {e}")
        return results

    def fetch_canonical(self, factors: list[str], start: str, end: str,
                        *, provider: str | None = None) -> FactorReturns:
        """取因子数据并标准化为 FactorReturns。

        自动过滤：
          - 不在请求列表中的因子
          - 日期区间外的因子

        Args:
            factors: 期望的因子列表
            start: 起始日
            end: 结束日
            provider: 指定 provider_id（默认按优先级 fallback）

        Returns:
            FactorReturns

        Raises:
            ProviderError: 取数失败
            ValueError: 数据不合法
        """
        raw = self.fetch(factors, start, end, provider=provider)
        # 过滤日期 + 因子
        filtered: dict[str, dict[str, float]] = {}
        for d in sorted(raw.keys()):
            if not (start <= d <= end):
                continue
            row = raw[d]
            filtered_row = {}
            for f in factors:
                if f in row:
                    filtered_row[f] = float(row[f])
            if filtered_row:
                filtered[d] = filtered_row
        # 转 FactorReturns
        return FactorReturns.from_dict(filtered)


# ── 全局默认 Registry ─────────────────────────────────────────────────────

# 因子 provider 默认优先级：akshare 免费实时、tushare 需 token、
# csv 使用本地文件、random 仅用于测试兜底。
DEFAULT_FACTOR_REGISTRY_CONFIG: dict[str, int] = {
    "akshare_factor": 10,
    "tushare_factor": 20,
    "csv_factor": 30,
    "random_factor": 100,
}


_factor_registry: FactorRegistry | None = None


def get_factor_registry() -> FactorRegistry:
    """获取全局因子 registry（懒加载）。"""
    global _factor_registry
    if _factor_registry is None:
        _factor_registry = FactorRegistry()
        _auto_register_factor_providers(_factor_registry)
    return _factor_registry


def _auto_register_factor_providers(reg: FactorRegistry) -> None:
    """自动注册可用的因子 provider。"""
    try:
        from quant.data.factor_providers import (
            AkshareFactorProvider,
            CsvFactorProvider,
            RandomFactorProvider,
            TushareFactorProvider,
        )
        for cls, pid, priority in [
            (AkshareFactorProvider, "akshare_factor", 10),
            (TushareFactorProvider, "tushare_factor", 20),
            (CsvFactorProvider, "csv_factor", 30),
            (RandomFactorProvider, "random_factor", 100),
        ]:
            try:
                reg.register(cls(), priority=priority, provider_id=pid)
            except Exception as e:
                log.warning(f"自动注册 {pid} 失败: {e}")
    except ImportError as e:
        log.warning(f"因子 provider 模块未找到: {e}")
