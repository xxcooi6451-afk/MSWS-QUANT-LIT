"""S2 Provider Mock Fixtures。

提供离线可用的 mock provider fixture，CI / 本地测试无需联网。

Fixtures：
  - provider_contract_adapter：返回标准 ProviderResponse 的 mock
  - provider_legacy：返回旧格式 ProviderResult[dict]
  - provider_registry_mock：含熔断+重试的 mock registry
  - realistic_klines：真实感 K 线数据（带趋势/波动）
"""
from __future__ import annotations

import datetime
import time
from dataclasses import asdict
from typing import Dict

import pytest

from quant.data.contract import (
    CONTRACT_VERSION,
    KLine,
    ProviderNetworkError,
    ProviderResponse,
)

# ── Mock K 线生成器 ───────────────────────────────────────────────────────────

def make_klines(
    symbol: str,
    start: str,
    n: int = 20,
    *,
    base_price: float = 100.0,
    volatility: float = 0.02,
    drift: float = 0.0002,
    adjust: str = "qfq",
) -> list[KLine]:
    """生成模拟 K 线（有趋势 + 随机波动，真实感）。

    Args:
        symbol: 标的代码
        start: 起始日 YYYY-MM-DD
        n: 天数
        base_price: 初始价格
        volatility: 日波动率（σ）
        drift: 日漂移（趋势）
        adjust: 复权方式
    """
    import random
    bars: list[KLine] = []
    price = base_price
    d = datetime.date.fromisoformat(start)

    for _i in range(n):
        date_str = d.isoformat()
        # 跳过周末
        while d.weekday() >= 5:
            d += datetime.timedelta(days=1)
            date_str = d.isoformat()

        # GBM 模拟价格路径
        rnd = (random.random() - 0.48) * 2  # 轻微正偏
        price = max(1.0, price * (1 + drift + volatility * rnd))
        open_ = price * (1 + (random.random() - 0.5) * volatility * 0.5)
        close_ = price
        high_ = max(open_, close_) * (1 + random.random() * volatility * 0.5)
        low_ = min(open_, close_) * (1 - random.random() * volatility * 0.5)
        volume = int((random.random() * 0.5 + 0.5) * 1_000_000)

        bars.append(KLine(
            date=date_str,
            symbol=symbol,
            open=round(open_, 2),
            high=round(high_, 2),
            low=round(low_, 2),
            close=round(close_, 2),
            volume=volume,
            amount=round(close_ * volume, 2),
            adjust=adjust,
            raw_close=round(close_, 2),
        ))
        d += datetime.timedelta(days=1)

    return bars


# ── Mock Provider（支持新契约）───────────────────────────────────────────────

class MockProviderNew:
    """返回标准 ProviderResponse[KLine] 的 mock provider。"""

    def __init__(
        self,
        provider_id: str = "mock_new",
        bars: list[KLine] | None = None,
        error_rate: float = 0.0,
        latency_ms: int = 0,
        partial: bool = False,
        version: str = "1.0.0",
    ):
        self.provider_id_val = provider_id
        self.provider_version_val = version
        self._bars = bars or []
        self.error_rate = error_rate
        self.latency_ms = latency_ms
        self.partial = partial
        self.call_count = 0

    @property
    def provider_id(self) -> str:
        return self.provider_id_val

    @property
    def provider_version(self) -> str:
        return self.provider_version_val

    def fetch(self, symbol: str, start: str, end: str,
              *, adjust: str = "qfq") -> ProviderResponse:
        import random
        self.call_count += 1
        if self.latency_ms > 0:
            time.sleep(self.latency_ms / 1000)
        # 模拟随机失败
        if random.random() < self.error_rate:
            raise ProviderNetworkError(f"{self.provider_id} 模拟网络错误", retryable=True)

        # 过滤日期区间
        filtered = [b for b in self._bars
                    if start <= b.date <= end and b.symbol == symbol]
        # 计算缺失日期（修复 #1）：用 existing set 替代永远 falsy 的生成器）
        if self.partial and filtered:
            existing = {b.date for b in filtered}
            # 简单估算：[start, end] 内的所有 ISO 日期里减去已存在的
            try:
                d = datetime.date.fromisoformat(start)
                end_d = datetime.date.fromisoformat(end)
                missing = []
                while d <= end_d:
                    ds = d.isoformat()
                    if ds not in existing and d.weekday() < 5:
                        missing.append(ds)
                    d += datetime.timedelta(days=1)
            except (ValueError, TypeError):
                missing = []
        else:
            missing = []
        return ProviderResponse(
            symbol=symbol,
            bars=tuple(filtered),
            provider_id=self.provider_id_val,
            provider_version=self.provider_version_val,
            contract_version=CONTRACT_VERSION,
            fetched_at=datetime.datetime.now(datetime.UTC).isoformat(),
            elapsed_ms=self.latency_ms,
            coverage_start=filtered[0].date if filtered else start,
            coverage_end=filtered[-1].date if filtered else end,
            missing_dates=tuple(missing),
            is_partial=self.partial,
            error=None,
        )


# ── Mock Provider（兼容旧契约）───────────────────────────────────────────────

class MockProviderLegacy:
    """返回旧格式 ProviderResult[dict] 的 mock provider（测试 ContractAdapter 桥接）。"""

    def __init__(self, bars: list[dict] | None = None):
        self._bars = bars or []

    @property
    def provider_id(self) -> str:
        return "mock_legacy"

    @property
    def provider_version(self) -> str:
        return "0.9.0"

    def fetch(self, code: str, start: str, end: str,
              *, adjust: str = "qfq") -> Dict:  # noqa
        """兼容旧接口：必须支持 adjust kwarg。"""
        filtered = [b for b in self._bars
                    if start <= b.get("date", "") <= end]
        return {
            "bars": filtered,
            "request": {
                "provider_id": self.provider_id,
                "coverage": f"{code} {start}~{end}",
                "adjust": adjust,
            },
        }


# ── 熔断器 mock ───────────────────────────────────────────────────────────────

class MockCircuitBreaker:
    """熔断器状态记录器（用于断言）。"""

    def __init__(self):
        self.successes: list[bool] = []

    def record_success(self) -> None:
        self.successes.append(True)

    def record_failure(self) -> None:
        self.successes.append(False)


# ── Pytest Fixtures ──────────────────────────────────────────────────────────

@pytest.fixture
def real_klines_sh600519() -> list[KLine]:
    """贵州茅台真实感模拟数据（20 天）。"""
    return make_klines(
        symbol="sh600519", start="2024-01-02", n=20,
        base_price=1800.0, volatility=0.015, drift=0.001,
    )


@pytest.fixture
def real_klines_sz000001() -> list[KLine]:
    """平安银行真实感模拟数据（20 天）。"""
    return make_klines(
        symbol="sz000001", start="2024-01-02", n=20,
        base_price=12.5, volatility=0.018, drift=-0.0001,
    )


@pytest.fixture
def provider_new_sh600519(real_klines_sh600519) -> MockProviderNew:
    return MockProviderNew("akshare", bars=real_klines_sh600519)


@pytest.fixture
def provider_new_sz000001(real_klines_sz000001) -> MockProviderNew:
    return MockProviderNew("tencent", bars=real_klines_sz000001)


@pytest.fixture
def provider_legacy_sh600519(real_klines_sh600519) -> MockProviderLegacy:
    """返回旧格式 dict 的 mock（测试 ContractAdapter 桥接）。"""
    return MockProviderLegacy(bars=[asdict(b) for b in real_klines_sh600519])


@pytest.fixture
def provider_registry_mock(provider_new_sh600519, provider_new_sz000001):
    """Mock ProviderRegistry（含两个 provider + 熔断）。"""
    from quant.data.registry import ProviderRegistry
    reg = ProviderRegistry(max_retries=1)
    reg.register(provider_new_sh600519, priority=10)
    reg.register(provider_new_sz000001, priority=20)
    return reg


# ── 一致性测试数据 ────────────────────────────────────────────────────────────

@pytest.fixture
def consistency_test_cases() -> list[tuple[str, list[KLine], list[KLine]]]:
    """返回 (symbol, akshare_bars, tencent_bars) 用于一致性测试。"""
    # 同一标的：akshare 和 tencent 数据高度相似（有微小差异）
    base = make_klines("sh600519", "2024-01-02", n=30,
                       base_price=1800.0, volatility=0.015, drift=0.0005)
    # tencent 版本：随机扰动 ±0.1%（模拟数据差异）
    import random
    random.seed(42)
    tencent_bars = []
    for b in base:
        close_perturbed = b.close * (1 + (random.random() - 0.5) * 0.002)
        tencent_bars.append(KLine(
            date=b.date, symbol=b.symbol,
            open=round(b.open * (1 + (random.random() - 0.5) * 0.002), 2),
            high=round(b.high * (1 + (random.random() - 0.5) * 0.002), 2),
            low=round(b.low * (1 + (random.random() - 0.5) * 0.002), 2),
            close=round(close_perturbed, 2),
            volume=int(b.volume * (1 + (random.random() - 0.5) * 0.1)),
            amount=round(b.amount * (1 + (random.random() - 0.5) * 0.002), 2),
            adjust=b.adjust, raw_close=b.raw_close,
        ))
    return [("sh600519", base, tencent_bars)]


# ── 属性测试辅助数据 ──────────────────────────────────────────────────────────

@pytest.fixture
def attribution_random_data():
    """为归因引擎属性测试生成随机输入。"""
    import random
    sectors = ["银行", "白酒", "医药", "科技", "地产"]
    dates = [(datetime.date(2024, 1, 1) + datetime.timedelta(days=i)).isoformat()
             for i in range(30)
             if (datetime.date(2024, 1, 1) + datetime.timedelta(days=i)).weekday() < 5]

    def _weights():
        w = {s: random.random() for s in sectors}
        t = sum(w.values())
        return {s: v / t for s, v in w.items()}

    def _returns():
        return {s: (random.random() - 0.5) * 0.1 for s in sectors}

    return {
        "portfolio_weights": {d: _weights() for d in dates},
        "benchmark_weights": {d: _weights() for d in dates},
        "sector_returns_portfolio": {d: _returns() for d in dates},
        "sector_returns_benchmark": {d: _returns() for d in dates},
    }
