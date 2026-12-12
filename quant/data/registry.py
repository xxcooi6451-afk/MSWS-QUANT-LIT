"""S1 ProviderRegistry：统一调度 + 重试 + 熔断 + 优先级。

特性：
  - 注册多个 DataProvider，按 priority 排序尝试
  - 指数退避重试（仅对 transient 错误）
  - 熔断器：失败 N 次后熔断 M 秒，避免雪崩
  - 一致性校验：可对所有 provider 取数后做差异对比
  - 全链路 tracing：通过 ProviderResponse.fetched_at / elapsed_ms 定位慢点

用法：
    from quant.data.contract import normalize_symbol
    from quant.data.registry import registry

    # 方式 1：按默认优先级取数
    resp = registry.fetch(symbol="sh600519", start="2024-01-01", end="2024-12-31")

    # 方式 2：指定 provider
    resp = registry.fetch("sh600519", "2024-01-01", "2024-12-31",
                          provider="akshare")

    # 方式 3：尝试所有 provider 并对比
    results = registry.fetch_all("sh600519", "2024-01-01", "2024-12-31")
"""
from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol

from quant.data.contract import (
    KLine,
    ProviderDataError,
    ProviderError,
    ProviderNetworkError,
    ProviderNotFoundError,
    ProviderResponse,
    normalize_symbol,
)

log = logging.getLogger(__name__)


# ── 熔断器 ────────────────────────────────────────────────────────────────────

@dataclass
class CircuitBreaker:
    """简单熔断器。

    状态机：CLOSED（正常） → OPEN（熔断） → HALF_OPEN（试探） → CLOSED
    """
    failure_threshold: int = 5     # 连续失败 N 次触发熔断
    cooldown_sec: float = 60.0     # 熔断时长
    state: str = "CLOSED"          # CLOSED / OPEN / HALF_OPEN
    failure_count: int = 0
    opened_at: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    latencies_ms: list[float] = field(default_factory=list, repr=False)

    def record_success(self) -> None:
        with self._lock:
            self.failure_count = 0
            self.state = "CLOSED"

    def record_latency(self, elapsed_ms: float) -> None:
        """Keep a bounded latency sample for observability exports."""
        with self._lock:
            self.latencies_ms.append(max(0.0, float(elapsed_ms)))
            if len(self.latencies_ms) > 128:
                self.latencies_ms = self.latencies_ms[-128:]

    def latency_p99_ms(self) -> float:
        with self._lock:
            if not self.latencies_ms:
                return 0.0
            ordered = sorted(self.latencies_ms)
            rank = max(1, math.ceil(len(ordered) * 0.99))
            return float(ordered[rank - 1])

    def record_failure(self) -> None:
        with self._lock:
            self.failure_count += 1
            if self.failure_count >= self.failure_threshold:
                self.state = "OPEN"
                self.opened_at = time.monotonic()
                log.warning(f"熔断器 OPEN，cooldown={self.cooldown_sec}s")

    def can_try(self) -> bool:
        with self._lock:
            if self.state == "CLOSED":
                return True
            if self.state == "OPEN":
                if time.monotonic() - self.opened_at >= self.cooldown_sec:
                    self.state = "HALF_OPEN"
                    log.info("熔断器 HALF_OPEN，试探一次")
                    return True
                return False
            # HALF_OPEN：允许一次
            return True

    def on_half_open_result(self, success: bool) -> None:
        with self._lock:
            if success:
                self.state = "CLOSED"
                self.failure_count = 0
                log.info("熔断器恢复 CLOSED")
            else:
                self.state = "OPEN"
                self.opened_at = time.monotonic()


# ── Provider 包装（带重试 + 熔断）───────────────────────────────────────────

class RegistryProvider(Protocol):
    """Structural contract for providers dispatched by ProviderRegistry."""

    @property
    def provider_id(self) -> str: ...

    def is_available(self) -> bool: ...

    def fetch(
        self, symbol: str, start: str, end: str, *, adjust: str = "qfq"
    ) -> Any: ...


@dataclass
class ProviderEntry:
    """注册表中的 provider 入口。"""
    provider: RegistryProvider      # 实际 DataProvider 实例
    priority: int = 100             # 数字越小优先级越高
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker)
    enabled: bool = True


@dataclass(frozen=True)
class _FetchCandidate:
    """锁外取数所需的 provider 快照。"""

    provider_id: str
    provider: RegistryProvider
    breaker: CircuitBreaker


# ── 重试策略 ──────────────────────────────────────────────────────────────────

def _exp_backoff(attempt: int, base: float = 0.5, cap: float = 8.0) -> float:
    """指数退避：0.5s, 1s, 2s, 4s, 8s, ... 封顶 8s。"""
    return float(min(base * (2 ** attempt), cap))


# ── Registry 主类 ─────────────────────────────────────────────────────────────

class ProviderRegistry:
    """数据源注册表 + 调度器。

    线程安全：所有 mutation 通过 self._lock 保护。
    """

    def __init__(self, *,
                 max_retries: int = 2,
                 retry_on_partial: bool = True,
                 validate_response: bool = True,
                 health_check_interval_sec: float = 300.0,
                 clock: Callable[[], float] | None = time.monotonic):
        self.health_check_interval_sec = float(health_check_interval_sec)
        if self.health_check_interval_sec < 0:
            raise ValueError("health_check_interval_sec must be >= 0")
        self._clock = clock if clock is not None else time.monotonic
        self._entries: dict[str, ProviderEntry] = {}
        self._lock = threading.RLock()  # 可重入，保护 _entries / 熔断器状态
        self.max_retries = max_retries
        self.retry_on_partial = retry_on_partial
        self.validate_response = validate_response
        self._health_cache: dict[str, dict[str, Any]] = {}
        self._health_report: Mapping[str, dict[str, Any]] | None = None
        self._health_checked_at = 0.0
        # 指标（使用 Counter 型 dict，线程安全由调用方保证）
        self.metrics = {
            "requests": 0,
            "success": 0,
            "fallback": 0,
            "retry": 0,
            "circuit_open": 0,
            "errors": 0,
        }

    def _inc(self, key: str, n: int = 1) -> None:
        """原子递增 metrics[key]。"""
        # Python dict 的简单操作虽非原子，但 metrics 监控可容忍丢数
        # 关键计数（success/error）由调用方在锁内做
        self.metrics[key] = self.metrics.get(key, 0) + n

    def health_check(self, *, force: bool = False) -> Mapping[str, dict[str, Any]]:
        """Probe provider availability, caching results for the configured interval."""
        with self._lock:
            now = self._clock()
            if (not force and self._health_report is not None
                    and now - self._health_checked_at < self.health_check_interval_sec):
                return self._health_report
            snapshot = list(self._entries.items())
            for pid, entry in snapshot:
                try:
                    available = bool(entry.provider.is_available())
                    error = None
                except Exception as exc:
                    available = False
                    error = f"{type(exc).__name__}: {exc}"
                self._health_cache[pid] = {
                    "available": available, "checked_at": now, "error": error,
                }
            self._health_checked_at = now
            self._health_report = MappingProxyType(self._health_cache)
            return self._health_report

    # ── 注册 API ─────────────────────────────────────────────────────────

    def register(self, provider: RegistryProvider, *,
                 priority: int = 100,
                 provider_id: str | None = None) -> None:
        """注册 provider。

        Args:
            provider: DataProvider 实例
            priority: 优先级（数字越小越优先）
            provider_id: provider_id（None 时自动取 provider.provider_id）
        """
        with self._lock:
            pid = provider_id or getattr(provider, "provider_id", None)
            if not pid:
                raise ValueError("provider 必须有 provider_id 属性")
            if pid in self._entries:
                log.warning(f"覆盖已有 provider 注册: {pid}")
            self._entries[pid] = ProviderEntry(
                provider=provider,
                priority=priority,
            )
            log.info(f"注册 provider: {pid} (priority={priority})")

    def unregister(self, provider_id: str) -> None:
        with self._lock:
            if provider_id in self._entries:
                del self._entries[provider_id]

    def enable(self, provider_id: str) -> None:
        with self._lock:
            if provider_id in self._entries:
                self._entries[provider_id].enabled = True

    def has_provider(self, provider_id: str) -> bool:
        with self._lock:
            return provider_id in self._entries

    def get_provider(self, provider_id: str) -> RegistryProvider:
        with self._lock:
            entry = self._entries.get(provider_id)
            if entry is None:
                raise ProviderError(f"指定的 provider 不存在: {provider_id!r}")
            return entry.provider

    def get_breaker(self, provider_id: str) -> CircuitBreaker:
        with self._lock:
            entry = self._entries.get(provider_id)
            if entry is None:
                raise ProviderError(f"指定的 provider 不存在: {provider_id!r}")
            return entry.breaker

    def disable(self, provider_id: str) -> None:
        with self._lock:
            if provider_id in self._entries:
                self._entries[provider_id].enabled = False

    def list_providers(self) -> list[dict[str, Any]]:
        """列出所有 provider（按优先级排序）。"""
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

    def export_prometheus(self) -> str:
        """Export circuit breaker state and latency as Prometheus text format."""
        states = {"CLOSED": 0, "HALF_OPEN": 1, "OPEN": 2}
        lines = [
            "# HELP vibe_circuit_state Circuit state (0=CLOSED, 1=HALF_OPEN, 2=OPEN).",
            "# TYPE vibe_circuit_state gauge",
        ]
        with self._lock:
            entries = list(self._entries.items())
        for pid, entry in sorted(entries, key=lambda item: item[0]):
            label = (str(pid).replace("\\", "\\\\")
                           .replace("\n", "\\n").replace('"', '\\"'))
            lines.append(
                f"vibe_circuit_state{{provider=\"{label}\"}} "
                f"{states.get(entry.breaker.state, 0)}")
            lines.extend([
                "# HELP vibe_circuit_failure_count Consecutive provider failures.",
                "# TYPE vibe_circuit_failure_count gauge",
                f"vibe_circuit_failure_count{{provider=\"{label}\"}} "
                f"{entry.breaker.failure_count}",
                "# HELP vibe_circuit_latency_p99_ms Provider fetch latency p99 in milliseconds.",
                "# TYPE vibe_circuit_latency_p99_ms gauge",
                f"vibe_circuit_latency_p99_ms{{provider=\"{label}\"}} "
                f"{entry.breaker.latency_p99_ms():.3f}",
            ])
        return "\n".join(lines) + "\n"

    # ── 取数 API ─────────────────────────────────────────────────────────

    def fetch(self, symbol: str, start: str, end: str,
              *, provider: str | None = None,
              adjust: str = "qfq") -> ProviderResponse:
        """取单个 provider 的数据（带重试）。

        Args:
            symbol: 标的代码（任意形式，会自动标准化）
            start: 起始日 YYYY-MM-DD
            end: 结束日 YYYY-MM-DD
            provider: 指定 provider_id；None 则按优先级尝试到成功
            adjust: 复权方式 qfq/hfq/none

        Returns:
            ProviderResponse

        Raises:
            ProviderError: 所有 provider 均失败
        """
        candidates = self._fetch_candidates(provider)
        sym_str = str(normalize_symbol(symbol))

        fallback_used = False
        last_err: Exception | None = None

        for candidate in candidates:
            try:
                return self._fetch_from_candidate(
                    candidate, sym_str, start, end, adjust, fallback_used
                )
            except Exception as exc:
                last_err = exc
                self._record_candidate_failure(candidate.breaker)
                if provider:
                    self._record_fetch_error()
                    raise
                fallback_used = True
                log.warning(
                    f"provider {candidate.provider_id} 失败，尝试 fallback: {exc}"
                )

        self._record_fetch_error()
        raise ProviderError(
            f"所有 provider 均失败，最后错误: {last_err!r}"
        ) from last_err

    def _fetch_candidates(self, provider: str | None) -> list[_FetchCandidate]:
        """在锁内生成锁外取数所需的 provider 快照。"""
        with self._lock:
            self.metrics["requests"] += 1
            if provider:
                entry = self._entries.get(provider)
                if entry is None:
                    raise ProviderError(f"指定的 provider 不存在: {provider!r}")
                if entry.breaker.state == "OPEN":
                    self.metrics["circuit_open"] += 1
                    raise ProviderNetworkError(
                        f"provider {provider} 熔断中，无法使用",
                        retryable=False,
                    )
                return [_FetchCandidate(provider, entry.provider, entry.breaker)]

            candidates: list[_FetchCandidate] = []
            for pid, entry in sorted(
                self._entries.items(), key=lambda item: item[1].priority
            ):
                if not entry.enabled:
                    continue
                if entry.breaker.can_try():
                    candidates.append(
                        _FetchCandidate(pid, entry.provider, entry.breaker)
                    )
                else:
                    self.metrics["circuit_open"] += 1
                    log.warning(f"provider {pid} 熔断中，跳过")
            if not candidates:
                raise ProviderError("无可用 provider")
            return candidates

    def _fetch_from_candidate(self, candidate: _FetchCandidate, symbol: str,
                              start: str, end: str, adjust: str,
                              fallback_used: bool) -> ProviderResponse:
        """锁外执行取数并记录成功状态与指标。"""
        fetch_started = time.perf_counter()
        response = self._fetch_with_retry(
            candidate.provider, symbol, start, end, adjust
        )
        candidate.breaker.record_latency(
            (time.perf_counter() - fetch_started) * 1000
        )
        candidate.breaker.record_success()
        if candidate.breaker.state == "HALF_OPEN":
            candidate.breaker.on_half_open_result(True)
        with self._lock:
            self.metrics["success"] += 1
            if fallback_used:
                self.metrics["fallback"] += 1
        return response

    def _record_candidate_failure(self, breaker: CircuitBreaker) -> None:
        """记录单次取数失败对熔断器的影响。"""
        if breaker.state == "HALF_OPEN":
            breaker.on_half_open_result(False)
        else:
            breaker.record_failure()

    def _record_fetch_error(self) -> None:
        """记录一次最终失败请求。"""
        with self._lock:
            self.metrics["errors"] += 1

    def _fetch_with_retry(self, provider: RegistryProvider,
                          symbol: str, start: str, end: str,
                          adjust: str) -> ProviderResponse:
        """带重试的 provider.fetch。"""
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = provider.fetch(symbol, start, end, adjust=adjust)
                if not isinstance(resp, ProviderResponse):
                    # 兼容旧 provider：自动包装
                    resp = self._wrap_legacy_response(provider, resp, symbol, start, end)
                if self.validate_response:
                    self._validate(resp)
                if resp.is_partial and self.retry_on_partial and attempt < self.max_retries:
                    log.warning(f"响应部分缺失（{len(resp.missing_dates)} 天），重试")
                    self.metrics["retry"] += 1
                    time.sleep(_exp_backoff(attempt))
                    continue
            except ProviderNetworkError as e:
                last_err = e
                if not e.retryable or attempt >= self.max_retries:
                    raise
                log.warning(f"网络错误，重试 {attempt+1}/{self.max_retries}: {e}")
                self.metrics["retry"] += 1
                time.sleep(_exp_backoff(attempt))
            except (ProviderDataError, ProviderNotFoundError):
                raise  # 数据错误不重试（确定性错误）
            except (ValueError, TypeError, KeyError, AttributeError) as e:
                # 数据解析错误（确定性，不重试）
                raise ProviderDataError(f"数据解析失败: {e}") from e
            except Exception as e:
                # 未知错误：最多重试 max_retries 次
                last_err = e
                if attempt >= self.max_retries:
                    raise ProviderDataError(f"未知错误（{type(e).__name__}）: {e}") from e
                log.warning(f"未知错误，重试 {attempt+1}/{self.max_retries}: {e}")
                self.metrics["retry"] += 1
                time.sleep(_exp_backoff(attempt))
            else:
                return resp
        raise ProviderNetworkError(f"重试 {self.max_retries} 次后仍失败: {last_err}")

    def _wrap_legacy_response(self, provider: RegistryProvider, raw: Any,
                              symbol: str, start: str, end: str) -> ProviderResponse:
        """将旧 provider 的 dict/list 返回值包装为 ProviderResponse。"""
        del start, end  # 旧响应已包含覆盖区间，保留适配器签名。
        # 假设 raw 已经是 dict 形如 {'bars': [...], 'request': {...}}
        if isinstance(raw, dict) and "bars" in raw:
            bars = tuple(KLine.from_dict(b) if isinstance(b, dict) else b
                         for b in raw["bars"])
            raw.get("request", {})
            return ProviderResponse(
                symbol=symbol,
                bars=bars,
                provider_id=getattr(provider, "provider_id", "unknown"),
                provider_version=getattr(provider, "provider_version", "1.0.0"),
            )
        if isinstance(raw, list):
            bars = tuple(KLine.from_dict(b) if isinstance(b, dict) else b for b in raw)
            return ProviderResponse(
                symbol=symbol,
                bars=bars,
                provider_id=getattr(provider, "provider_id", "unknown"),
                provider_version=getattr(provider, "provider_version", "1.0.0"),
            )
        raise ProviderDataError(f"无法识别的 provider 返回类型: {type(raw)}")

    def _validate(self, resp: ProviderResponse) -> None:
        """基础响应校验。"""
        if not resp.bars:
            raise ProviderDataError("响应无数据")
        # 校验每根 KLine
        from quant.data.contract import validate_kline_sequence
        problems = validate_kline_sequence(list(resp.bars))
        if problems:
            # 仅记录前 5 条问题，不阻断（数据可能有非致命问题）
            log.warning(f"{resp.symbol} K线序列有问题:\n" + "\n".join(problems[:5]))

    def fetch_all(self, symbol: str, start: str, end: str,
                  *, adjust: str = "qfq") -> dict[str, ProviderResponse]:
        """并发尝试所有启用的 provider，返回每家的结果（用于一致性对比）。

        Round 5 audit P1: previously serial 5× network latency.
        Now parallel with max 3 workers (bounded by SEC-L-07 constraint).
        """
        with self._lock:
            entries_snapshot = [(pid, e.provider, e.breaker)
                                for pid, e in self._entries.items()
                                if e.enabled and e.breaker.can_try()]

        if not entries_snapshot:
            return {}

        from concurrent.futures import ThreadPoolExecutor, as_completed

        def _fetch_one(entry: tuple[str, Any, Any]) -> tuple[str, ProviderResponse]:
            pid, prov, _ = entry
            return pid, self._fetch_with_retry(prov, symbol, start, end, adjust)

        results: dict[str, ProviderResponse] = {}
        max_workers = min(3, len(entries_snapshot))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_fetch_one, entry): entry for entry in entries_snapshot}
            for future in as_completed(futures):
                pid = futures[future][0]
                try:
                    _, resp = future.result()
                    results[pid] = resp
                except Exception as e:
                    log.warning(f"{pid} 失败: {e}")
        return results


# ── 全局默认 Registry ─────────────────────────────────────────────────────────

# 默认优先级（数字越小越优先）：
#   tencent=10 (默认快) → rds=12 / rds_promax=14 (tushare 代理) → akshare=20 (免费但慢) → tushare=30 (备援需 token)
DEFAULT_REGISTRY_CONFIG = {
    "tencent": 10,
    "rds": 12,
    "rds_promax": 14,
    "akshare": 20,
    "tushare": 30,
}

# 单例 registry（按需替换）
_registry: ProviderRegistry | None = None


def get_registry() -> ProviderRegistry:
    """获取全局 registry（懒加载）。"""
    global _registry
    if _registry is None:
        _registry = ProviderRegistry()
        _auto_register(_registry)
    return _registry


def _auto_register(reg: ProviderRegistry) -> None:
    """自动注册可用的 provider（用 ContractAdapter 包装）。"""
    from quant.data.contract_adapter import ContractAdapter

    try:
        from quant.data.provider import TencentProvider
        raw = TencentProvider()
        wrapped = ContractAdapter(raw)
        reg.register(wrapped, priority=DEFAULT_REGISTRY_CONFIG["tencent"])
    except Exception as e:
        log.warning(f"自动注册 TencentProvider 失败: {e}")

    try:
        import akshare as _  # noqa: F401

        from quant.data.provider import AkshareProvider
        raw = AkshareProvider()
        wrapped = ContractAdapter(raw)
        reg.register(wrapped, priority=DEFAULT_REGISTRY_CONFIG["akshare"])
    except ImportError:
        log.info("akshare 未安装，跳过")
    except Exception as e:
        log.warning(f"自动注册 AkshareProvider 失败: {e}")

    try:
        import tushare as _  # noqa: F401

        from quant.data.provider import TushareProvider
        raw = TushareProvider()
        wrapped = ContractAdapter(raw)
        reg.register(wrapped, priority=DEFAULT_REGISTRY_CONFIG["tushare"])
    except ImportError:
        log.info("tushare 未安装，跳过")
    except Exception as e:
        log.warning(f"自动注册 TushareProvider 失败: {e}")

    try:
        from quant.data.provider import build_rds_providers
        for name, raw in build_rds_providers().items():
            if name not in DEFAULT_REGISTRY_CONFIG:
                continue
            if not raw.is_available():
                log.info("RDS provider %s 未配置，跳过", name)
                continue
            wrapped = ContractAdapter(raw)
            reg.register(wrapped, priority=DEFAULT_REGISTRY_CONFIG[name])
    except Exception as e:
        log.warning(f"自动注册 RDS Provider 失败: {e}")
