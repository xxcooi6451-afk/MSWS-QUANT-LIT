"""Multi-provider DataFeed fallback layer."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import cast

from quant.common.metrics import get_metrics as _get_metrics

from ..bars import validate_granularity
from .base import DataProvider, log
from .calendar import filter_trading_days
from .registry import ProviderRegistry, create_feed_provider

# ── DataFeed：多源 fallback（W3.5 新增） ──────────────────────────────────

@dataclass
class FeedConfig:
    """DataFeed 配置。"""
    providers: tuple[str, ...] = ("rds", "rds_promax", "akshare", "tushare", "tencent")
    max_retries: int = 2
    retry_delay: float = 0.5
    enable_holiday_filter: bool = True
    min_interval_sec: float = 0.0  # Feed 级限流，贯通到所有子 provider；0 关闭
    cache_ttl_sec: int = 60  # 进程内结果缓存 TTL（秒）；<=0 关闭


@dataclass
class FetchResult:
    """DataFeed.get_klines() 统一返回结构。"""
    bars: list[dict] = field(default_factory=list)
    provider: str = ""
    attempts: int = 0
    fallback_used: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        return len(self.bars) > 0 and self.error is None


class DataFeed:
    """多源数据 Feed，提供统一获取接口。"""

    def __init__(
        self,
        config: FeedConfig | None = None,
        *,
        registry: ProviderRegistry | None = None,
    ):
        self.config = config or FeedConfig()
        _ttl_env = os.environ.get("VIBE_FEED_CACHE_TTL")
        if _ttl_env is not None:
            try:
                self.config.cache_ttl_sec = int(_ttl_env)
            except ValueError:
                log.warning("[feed] VIBE_FEED_CACHE_TTL=%r 非整数，忽略", _ttl_env)
        self._registry = registry or ProviderRegistry(
            max_retries=self.config.max_retries
        )
        self._providers: list[DataProvider] = []
        self._result_cache: dict = {}
        self._next_priority = 100
        self._build_providers()

    def _build_providers(self) -> None:
        metrics = _get_metrics()
        for name in self.config.providers:
            provider = self._create_provider(name)
            if provider is None:
                log.warning("[feed] provider %s 不存在，跳过", name)
                metrics.inc("feed.provider.missing")
                metrics.inc(f"feed.provider.missing.{name}")
                continue
            if not provider.is_available():
                log.warning(
                    "[feed] provider %s 不可用（依赖缺失或配置不全），跳过", name
                )
                metrics.inc("feed.provider.unavailable")
                metrics.inc(f"feed.provider.unavailable.{name}")
                continue
            self._providers.append(provider)
            self._ensure_registered(provider)
            log.info("[feed] provider %s 已就绪", provider.provider_id)
            metrics.inc("feed.provider.ready")
            metrics.inc(f"feed.provider.ready.{name}")
        self._validate_adjust_consistency()

    def _validate_adjust_consistency(self) -> None:
        """Round 4 audit P1: all providers must use the same price adjustment.

        Mixing qfq and non-adjusted prices across provider fallbacks would
        create artificial price jumps and silently corrupt backtest results.
        """
        adjusts = {getattr(p, "adjust", "qfq") for p in self._providers}
        if len(adjusts) > 1:
            raise ValueError(
                f"DataFeed providers have inconsistent adjust methods: {adjusts}; "
                f"falling back between providers would create price discontinuities"
            )

    def _create_provider(self, name: str) -> DataProvider | None:
        return create_feed_provider(
            name, min_interval_sec=self.config.min_interval_sec
        )

    def _ensure_registered(self, provider: DataProvider) -> None:
        if not hasattr(self, "_registry"):
            self._registry = ProviderRegistry(
                max_retries=self.config.max_retries
            )
            self._next_priority = 100
        provider_id = provider.provider_id
        if not self._registry.has_provider(provider_id):
            self._registry.register(
                provider,
                priority=self._next_priority,
                provider_id=provider_id,
            )
            self._next_priority += 10

    def list_providers(self) -> list[str]:
        return [p.provider_id for p in self._providers]

    def get_klines(self, code: str, start: str, end: str,
                   period: str = "1d") -> FetchResult:
        period = validate_granularity(period)
        cache_ttl = self.config.cache_ttl_sec
        cache_key = f"{code}|{start}|{end}|{period}"
        if cache_ttl > 0:
            ent = self._result_cache.get(cache_key)
            if ent and (time.monotonic() - ent[0]) < cache_ttl:
                _get_metrics().inc("feed.cache.hit")
                return FetchResult(bars=[dict(b) for b in ent[1]], provider=ent[2])
            _get_metrics().inc("feed.cache.miss")
        result = FetchResult()
        if not self._providers:
            result.error = "无可用 provider（请安装 akshare 或配置 TUSHARE_TOKEN）"
            return result

        primary = self._providers[0].provider_id
        last_error: str | None = None

        for configured in self._providers:
            self._ensure_registered(configured)
            provider_id = configured.provider_id
            result.attempts += 1
            breaker = self._registry.get_breaker(provider_id)
            if not breaker.can_try():
                last_error = f"{provider_id}: circuit open"
                continue

            provider = cast("DataProvider", self._registry.get_provider(provider_id))
            for retry in range(self.config.max_retries + 1):
                started = time.perf_counter()
                try:
                    provider_result = provider.fetch(code, start, end, period=period)
                    breaker.record_latency((time.perf_counter() - started) * 1000.0)
                    bars = provider_result.bars
                    if not bars:
                        breaker.record_success()
                        last_error = f"{provider_id} 返回空数据"
                        log.warning(
                            "[feed] %s 返回空，重试 %d/%d",
                            provider_id, retry + 1, self.config.max_retries,
                        )
                        _get_metrics().inc("feed.provider.empty")
                        _get_metrics().inc(f"feed.provider.empty.{provider_id}")
                        continue
                    if self.config.enable_holiday_filter:
                        bars = filter_trading_days(bars)
                    breaker.record_success()
                    # 对外返回与写入缓存各持一份元素拷贝。``bars`` 直接来自
                    # provider，若原样暴露出去，调用方改写 dict 会同时污染
                    # provider 侧数据与缓存，让后续命中拿到被改过的值。
                    # 缓存命中路径本来就做了拷贝，这里补齐对称性。
                    result.bars = [dict(b) for b in bars]
                    result.provider = provider_id
                    result.fallback_used = (provider_id != primary)
                    if cache_ttl > 0:
                        self._result_cache[cache_key] = (
                            time.monotonic(), [dict(b) for b in bars],
                            result.provider)
                except Exception as exc:
                    breaker.record_latency((time.perf_counter() - started) * 1000.0)
                    breaker.record_failure()
                    last_error = f"{provider_id}: {type(exc).__name__}: {exc}"
                    log.warning("[feed] %s 失败：%s (retry=%d)",
                                provider_id, exc, retry)
                    _get_metrics().inc("feed.provider.error")
                    _get_metrics().inc(f"feed.provider.error.{provider_id}")
                    if retry < self.config.max_retries:
                        time.sleep(self.config.retry_delay)
                else:
                    return result

        result.error = last_error or "所有 provider 失败"
        _get_metrics().inc("feed.provider.all_failed")
        return result


_default_feed: DataFeed | None = None


def get_default_feed() -> DataFeed:
    global _default_feed
    if _default_feed is None:
        _default_feed = DataFeed()
    return _default_feed


def fetch_klines(code: str, start: str, end: str,
                 *, feed: DataFeed | None = None,
                 period: str = "1d") -> list[dict]:
    """便捷函数：直接获取 K 线列表。period 为 bar 粒度（P2 Task1），默认 "1d"。"""
    f = feed or get_default_feed()
    return f.get_klines(code, start, end, period=period).bars
