from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

try:
    from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False
    Counter = Gauge = Histogram = CollectorRegistry = None

log = logging.getLogger(__name__)

# Prometheus metrics (created lazily to avoid import-time side effects)
_prom_metrics = {}
def _get_prom_metrics():
    global _prom_metrics
    if not PROMETHEUS_AVAILABLE:
        return None
    if not _prom_metrics:
        _prom_metrics = {
            'calls_total': Counter('circuit_breaker_calls_total', 'Total circuit breaker calls', ['name', 'result']),
            'state': Gauge('circuit_breaker_state', 'Circuit breaker state (0=closed, 1=half_open, 2=open)', ['name']),
            'failure_rate': Gauge('circuit_breaker_failure_rate', 'Current failure rate', ['name']),
            'call_duration_seconds': Histogram('circuit_breaker_call_duration_seconds', 'Call duration', ['name']),
        }
    return _prom_metrics




class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class CircuitBreakerConfig:
    failure_threshold: int = 5
    success_threshold: int = 2
    timeout_seconds: float = 30.0
    excluded_exceptions: tuple = ()
    expected_exception: type = Exception


@dataclass
class CircuitBreakerStats:
    total_calls: int = 0
    successful_calls: int = 0
    failed_calls: int = 0
    rejected_calls: int = 0
    state_changes: int = 0
    last_failure_time: float | None = None
    last_success_time: float | None = None
    consecutive_failures: int = 0
    consecutive_successes: int = 0


class CircuitBreaker:
    def __init__(
        self,
        name: str,
        config: CircuitBreakerConfig | None = None,
        fallback: Callable | None = None,
    ):
        self.name = name
        self.config = config or CircuitBreakerConfig()
        self.fallback = fallback
        self._state = CircuitState.CLOSED
        self._stats = CircuitBreakerStats()
        self._lock = threading.RLock()
        self._last_state_change = time.time()
        self._recent_calls: deque = deque(maxlen=100)

    @property
    def state(self) -> CircuitState:
        with self._lock:
            self._check_state_transition()
            return self._state

    @property
    def stats(self) -> CircuitBreakerStats:
        with self._lock:
            return self._stats

    def _check_state_transition(self) -> None:
        now = time.time()
        if (
            self._state == CircuitState.OPEN
            and now - self._last_state_change >= self.config.timeout_seconds
        ):
            self._transition_to(CircuitState.HALF_OPEN)
        elif (
            self._state == CircuitState.HALF_OPEN
            and self._stats.consecutive_successes >= self.config.success_threshold
        ):
            self._transition_to(CircuitState.CLOSED)

    def _transition_to(self, new_state: CircuitState) -> None:
        if new_state != self._state:
            log.info(f"Circuit breaker [{self.name}] state change: {self._state.value} -> {new_state.value}")
            self._state = new_state
            self._last_state_change = time.time()
            self._stats.state_changes += 1
            if new_state == CircuitState.CLOSED:
                self._stats.consecutive_failures = 0
                self._stats.consecutive_successes = 0
            elif new_state == CircuitState.HALF_OPEN:
                self._stats.consecutive_successes = 0
            # Emit Prometheus state metric
            metrics = _get_prom_metrics()
            if metrics:
                state_value = {'closed': 0, 'half_open': 1, 'open': 2}.get(new_state.value, 0)
                metrics['state'].labels(name=self.name).set(state_value)

    def _record_success(self) -> None:
        self._stats.total_calls += 1
        self._stats.successful_calls += 1
        self._stats.consecutive_failures = 0
        self._stats.consecutive_successes += 1
        self._stats.last_success_time = time.time()
        self._recent_calls.append((time.time(), True))
        # Emit Prometheus metrics
        metrics = _get_prom_metrics()
        if metrics:
            metrics['calls_total'].labels(name=self.name, result='success').inc()

    def _record_failure(self) -> None:
        self._stats.total_calls += 1
        self._stats.failed_calls += 1
        self._stats.consecutive_successes = 0
        self._stats.consecutive_failures += 1
        self._stats.last_failure_time = time.time()
        self._recent_calls.append((time.time(), False))
        # Emit Prometheus metrics
        metrics = _get_prom_metrics()
        if metrics:
            metrics['calls_total'].labels(name=self.name, result='failure').inc()
        if self._state == CircuitState.CLOSED:
            if self._stats.consecutive_failures >= self.config.failure_threshold:
                self._transition_to(CircuitState.OPEN)
        elif self._state == CircuitState.HALF_OPEN:
            self._transition_to(CircuitState.OPEN)

    def _record_rejected(self) -> None:
        self._stats.rejected_calls += 1
        # Emit Prometheus metrics
        metrics = _get_prom_metrics()
        if metrics:
            metrics['calls_total'].labels(name=self.name, result='rejected').inc()

    def call(self, func: Callable, *args, **kwargs) -> Any:
        with self._lock:
            self._check_state_transition()
            if self._state == CircuitState.OPEN:
                self._record_rejected()
                if self.fallback:
                    return self.fallback(*args, **kwargs)
                raise CircuitBreakerOpenError(f"Circuit breaker [{self.name}] is OPEN")
        try:
            result = func(*args, **kwargs)
            with self._lock:
                self._record_success()
        except self.config.expected_exception:
            with self._lock:
                self._record_failure()
            raise
        else:
            return result

    def __call__(self, func: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            return self.call(func, *args, **kwargs)
        return wrapper

    def reset(self) -> None:
        with self._lock:
            self._transition_to(CircuitState.CLOSED)
            self._stats = CircuitBreakerStats()
            self._recent_calls.clear()

    def get_failure_rate(self) -> float:
        if not self._recent_calls:
            return 0.0
        failures = sum(1 for _, success in self._recent_calls if not success)
        return failures / len(self._recent_calls)


class CircuitBreakerOpenError(Exception):
    pass


class CircuitBreakerRegistry:
    def __init__(self):
        self._breakers: dict[str, CircuitBreaker] = {}
        self._lock = threading.RLock()

    def get_or_create(self, name: str, config: CircuitBreakerConfig | None = None, fallback: Callable | None = None) -> CircuitBreaker:
        with self._lock:
            if name not in self._breakers:
                self._breakers[name] = CircuitBreaker(name, config, fallback)
            return self._breakers[name]

    def get(self, name: str) -> CircuitBreaker | None:
        with self._lock:
            return self._breakers.get(name)

    def remove(self, name: str) -> bool:
        with self._lock:
            if name in self._breakers:
                del self._breakers[name]
                return True
            return False

    def get_all_stats(self) -> dict[str, CircuitBreakerStats]:
        with self._lock:
            return {name: cb.stats for name, cb in self._breakers.items()}

    def reset_all(self) -> None:
        with self._lock:
            for cb in self._breakers.values():
                cb.reset()


_global_registry = CircuitBreakerRegistry()


def get_circuit_breaker(name: str, config: CircuitBreakerConfig | None = None, fallback: Callable | None = None) -> CircuitBreaker:
    return _global_registry.get_or_create(name, config, fallback)


def circuit_breaker(name: str, config: CircuitBreakerConfig | None = None, fallback: Callable | None = None) -> Callable:
    return get_circuit_breaker(name, config, fallback)
