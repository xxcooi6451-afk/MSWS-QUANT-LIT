"""MEDIUM-4: 进程内轻量级指标系统。

提供请求计数、错误计数、延迟直方图，无外部依赖（无Prometheus/StatsD）。
可被 perf_budget.py 读取，或通过 /api/metrics 端点暴露。
"""
from __future__ import annotations

import math
import random
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class Counter:
    value: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def inc(self, n: int = 1) -> None:
        with self._lock:
            self.value += n

    def get(self) -> int:
        return self.value


@dataclass
class Histogram:
    """Approximate percentiles backed by an unbiased reservoir sample."""

    samples: list[float] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    max_samples: int = 10000
    _observations: int = 0

    def observe(self, value: float) -> None:
        with self._lock:
            self._observations += 1
            if len(self.samples) < self.max_samples:
                self.samples.append(value)
            elif self.max_samples > 0:
                # Algorithm R: every observed value has an equal chance to remain.
                replacement = random.randrange(self._observations)
                if replacement < self.max_samples:
                    self.samples[replacement] = value

    def percentiles(self) -> dict[str, float]:
        with self._lock:
            if not self.samples:
                return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
            ordered = sorted(self.samples)
            count = len(ordered)

            def percentile(ratio: float) -> float:
                index = min(count - 1, max(0, math.ceil(count * ratio) - 1))
                return ordered[index]

            return {
                "p50": percentile(0.50),
                "p95": percentile(0.95),
                "p99": percentile(0.99),
                "count": self._observations,
            }


class Metrics:
    """线程安全的进程内指标注册表。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, Counter] = defaultdict(Counter)
        self._histograms: dict[str, Histogram] = defaultdict(Histogram)
        self._start = time.time()

    def inc(self, name: str, n: int = 1) -> None:
        with self._lock:
            self._counters[name].inc(n)

    def observe(self, name: str, value: float) -> None:
        with self._lock:
            self._histograms[name].observe(value)

    def timer(self, name: str) -> _Timer:
        """返回 Timer 实例，用 with 记录耗时。"""
        return _Timer(self, name)

    def snapshot(self) -> dict[str, object]:
        """返回当前所有指标快照（JSON 可序列化）。"""
        now = time.time()
        with self._lock:
            counters = {k: v.get() for k, v in self._counters.items()}
            histograms = {k: v.percentiles() for k, v in self._histograms.items()}
        uptime_s = now - self._start
        return {
            "uptime_s": round(uptime_s, 1),
            "counters": counters,
            "histograms": histograms,
        }


class _Timer:
    __slots__ = ("_m", "_name", "_t0")

    def __init__(self, m: Metrics, name: str) -> None:
        self._m = m
        self._name = name
        self._t0 = time.perf_counter()

    def __enter__(self) -> _Timer:
        return self

    def __exit__(self, *args: object) -> None:
        elapsed_ms = (time.perf_counter() - self._t0) * 1000
        self._m.observe(self._name, elapsed_ms)


# 全局实例
_GLOBAL = Metrics()


def get_metrics() -> Metrics:
    return _GLOBAL
