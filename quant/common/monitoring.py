"""Monitoring utilities: Prometheus metrics, structured logging, health checks."""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps

try:
    import structlog
    STRUCTLOG_AVAILABLE = True
except ImportError:
    structlog = None
    STRUCTLOG_AVAILABLE = False

try:
    from prometheus_client import (
        CONTENT_TYPE_LATEST,
        CollectorRegistry,
        Counter,
        Gauge,
        Histogram,
        Summary,
        generate_latest,
    )
    PROMETHEUS_AVAILABLE = True
except ImportError:
    Counter = Gauge = Histogram = Summary = CollectorRegistry = None
    generate_latest = None
    CONTENT_TYPE_LATEST = "text/plain; version=0.0.4; charset=utf-8"
    PROMETHEUS_AVAILABLE = False

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    psutil = None
    PSUTIL_AVAILABLE = False


# ── Prometheus Metrics ──────────────────────────────────────────────────────

if PROMETHEUS_AVAILABLE:
    # Custom registry to avoid conflicts
    REGISTRY = CollectorRegistry()

    # Factor mining metrics
    FACTOR_MINING_RUNS = Counter(
        "factor_mining_runs_total",
        "Total number of factor mining runs",
        ["method", "status"],
        registry=REGISTRY,
    )

    FACTOR_MINING_DURATION = Histogram(
        "factor_mining_duration_seconds",
        "Duration of factor mining runs",
        ["method"],
        buckets=[1, 5, 10, 30, 60, 120, 300, 600, 1800, 3600],
        registry=REGISTRY,
    )

    FACTORS_GENERATED = Counter(
        "factors_generated_total",
        "Total number of factors generated",
        ["method", "effectiveness"],
        registry=REGISTRY,
    )

    FACTOR_EVALUATION_DURATION = Histogram(
        "factor_evaluation_duration_seconds",
        "Duration of factor evaluation",
        ["method"],
        buckets=[0.01, 0.05, 0.1, 0.5, 1, 5, 10, 30, 60],
        registry=REGISTRY,
    )

    FACTOR_STORE_OPERATIONS = Counter(
        "factor_store_operations_total",
        "Total factor store operations",
        ["operation", "status"],
        registry=REGISTRY,
    )

    FACTOR_STORE_DURATION = Histogram(
        "factor_store_duration_seconds",
        "Duration of factor store operations",
        ["operation"],
        buckets=[0.001, 0.01, 0.05, 0.1, 0.5, 1, 5, 10],
        registry=REGISTRY,
    )

    API_REQUESTS = Counter(
        "api_requests_total",
        "Total API requests",
        ["method", "endpoint", "status"],
        registry=REGISTRY,
    )

    API_DURATION = Histogram(
        "api_request_duration_seconds",
        "API request duration",
        ["method", "endpoint"],
        buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10],
        registry=REGISTRY,
    )

    ACTIVE_TASKS = Gauge(
        "active_mining_tasks",
        "Number of active mining tasks",
        ["method"],
        registry=REGISTRY,
    )

    QUEUE_DEPTH = Gauge(
        "mining_queue_depth",
        "Number of pending mining tasks in queue",
        ["priority"],
        registry=REGISTRY,
    )

    CACHE_HITS = Counter(
        "cache_hits_total",
        "Total cache hits",
        ["cache_name"],
        registry=REGISTRY,
    )

    CACHE_MISSES = Counter(
        "cache_misses_total",
        "Total cache misses",
        ["cache_name"],
        registry=REGISTRY,
    )

    # ── Business metrics (plan 5.2) ─────────────────────────────────────────
    BACKTEST_RUNS = Counter(
        "backtest_runs_total",
        "Total backtest runs",
        ["strategy", "status"],
        registry=REGISTRY,
    )

    BACKTEST_DURATION = Histogram(
        "backtest_duration_seconds",
        "Backtest wall-clock duration",
        ["strategy"],
        buckets=[1, 5, 10, 30, 60, 120, 300, 600, 1800, 3600],
        registry=REGISTRY,
    )

    ORDERS_TOTAL = Counter(
        "orders_total",
        "Orders by side and resulting status",
        ["side", "status"],
        registry=REGISTRY,
    )

    DATA_FRESHNESS_SECONDS = Gauge(
        "data_freshness_seconds",
        "Age of the newest available bar per dataset",
        ["dataset"],
        registry=REGISTRY,
    )

    DATA_QUALITY_ISSUES = Counter(
        "data_quality_issues_total",
        "Data quality issues detected",
        ["dataset", "kind"],
        registry=REGISTRY,
    )

    LEDGER_CONSISTENCY = Gauge(
        "ledger_consistency",
        "1 when the latest reconciliation is clean, 0 otherwise",
        ["check"],
        registry=REGISTRY,
    )

    LEDGER_MISMATCHES = Counter(
        "ledger_mismatches_total",
        "Ledger mismatches found during reconciliation",
        ["kind"],
        registry=REGISTRY,
    )

    FACTOR_SCAN_ROWS = Counter(
        "factor_scan_rows_total",
        "Rows scanned by factor scans (throughput counter)",
        ["dataset"],
        registry=REGISTRY,
    )
else:
    # Dummy classes for when prometheus_client is not available
    class _DummyMetric:
        def __init__(self, *args, **kwargs):
            pass
        def __call__(self, *args, **kwargs):
            return self
        def inc(self, *args, **kwargs):
            pass
        def dec(self, *args, **kwargs):
            pass
        def set(self, *args, **kwargs):
            pass
        def observe(self, *args, **kwargs):
            pass
        def labels(self, *args, **kwargs):
            return self

    REGISTRY = None
    FACTOR_MINING_RUNS = _DummyMetric()
    FACTOR_MINING_DURATION = _DummyMetric()
    FACTORS_GENERATED = _DummyMetric()
    FACTOR_EVALUATION_DURATION = _DummyMetric()
    FACTOR_STORE_OPERATIONS = _DummyMetric()
    FACTOR_STORE_DURATION = _DummyMetric()
    API_REQUESTS = _DummyMetric()
    API_DURATION = _DummyMetric()
    ACTIVE_TASKS = _DummyMetric()
    QUEUE_DEPTH = _DummyMetric()
    CACHE_HITS = _DummyMetric()
    CACHE_MISSES = _DummyMetric()
    BACKTEST_RUNS = _DummyMetric()
    BACKTEST_DURATION = _DummyMetric()
    ORDERS_TOTAL = _DummyMetric()
    DATA_FRESHNESS_SECONDS = _DummyMetric()
    DATA_QUALITY_ISSUES = _DummyMetric()
    LEDGER_CONSISTENCY = _DummyMetric()
    LEDGER_MISMATCHES = _DummyMetric()
    FACTOR_SCAN_ROWS = _DummyMetric()


# ── Structured Logging ──────────────────────────────────────────────────────

def configure_logging(
    level: str = "INFO",
    json_format: bool = True,
    service_name: str = "vibe-trading",
) -> None:
    """Configure structured logging with structlog."""
    if not STRUCTLOG_AVAILABLE:
        # Fallback to stdlib logging
        logging.basicConfig(
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
            level=getattr(logging, level.upper()),
        )
        return

    timestamper = structlog.processors.TimeStamper(fmt="iso", utc=True)
    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        timestamper,
        structlog.processors.StackInfoRenderer(),
        structlog.dev.set_exc_info,
    ]

    if json_format:
        processors = shared_processors + [
            structlog.processors.dict_tracebacks,
            structlog.processors.JSONRenderer(),
        ]
    else:
        processors = shared_processors + [
            structlog.dev.ConsoleRenderer(colors=True),
        ]

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Configure stdlib logging
    logging.basicConfig(
        format="%(message)s",
        level=getattr(logging, level.upper()),
        handlers=[logging.StreamHandler()],
    )

    # Add service name to all logs
    structlog.contextvars.bind_contextvars(service=service_name)


def get_logger(name: str):
    """Get a structured logger."""
    if STRUCTLOG_AVAILABLE:
        return structlog.get_logger(name)
    return logging.getLogger(name)


# ── Metric Decorators ───────────────────────────────────────────────────────

def track_duration(metric: Histogram, labels: dict | None = None):
    """Decorator to track function duration with a Histogram metric."""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            label_values = labels or {}
            metric_instance = metric.labels(**label_values) if label_values else metric
            start = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                duration = time.perf_counter() - start
                metric_instance.observe(duration)
        return wrapper
    return decorator


def count_calls(metric: Counter, labels: dict | None = None):
    """Decorator to increment a Counter metric on each call."""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            label_values = labels or {}
            metric_instance = metric.labels(**label_values) if label_values else metric
            metric_instance.inc()
            return func(*args, **kwargs)
        return wrapper
    return decorator


@contextmanager
def track_operation(
    counter: Counter,
    duration_metric: Histogram,
    labels: dict,
    success_label: str = "success",
    failure_label: str = "failed",
):
    """Context manager to track operation count and duration.

    ``labels`` 只描述被观测对象（例如 ``{"stage": "mining"}``）；``status``
    由本函数按成功/失败补上。不能在 ``counter.labels(**base)`` 返回的子指标上
    再调 ``.labels(status=...)`` —— prometheus_client 会抛
    ``ValueError: Incorrect label names``，必须一次性给全标签。
    """
    base_labels = dict(labels)
    duration_instance = duration_metric.labels(**base_labels)
    start = time.perf_counter()
    success = False
    try:
        yield
        success = True
    finally:
        duration = time.perf_counter() - start
        duration_instance.observe(duration)
        status = success_label if success else failure_label
        counter.labels(**{**base_labels, "status": status}).inc()


# ── Business metric helpers (plan 5.2) ──────────────────────────────────────

def record_order(side: str, status: str) -> None:
    """Count an order by side and status.

    Success rate is ``orders_total{status="filled"} / sum(orders_total)``.
    """
    ORDERS_TOTAL.labels(
        side=str(side).lower(), status=str(status).lower()
    ).inc()


def record_backtest(
    strategy: str, status: str, duration: float | None = None
) -> None:
    """Count a backtest run and optionally observe its duration."""
    BACKTEST_RUNS.labels(strategy=str(strategy), status=str(status)).inc()
    if duration is not None:
        BACKTEST_DURATION.labels(strategy=str(strategy)).observe(
            max(float(duration), 0.0)
        )


@contextmanager
def track_backtest(strategy: str):
    """Time a backtest body and record success/failure automatically."""
    start = time.perf_counter()
    status = "success"
    try:
        yield
    except BaseException:
        status = "failed"
        raise
    finally:
        record_backtest(strategy, status, time.perf_counter() - start)


def set_data_freshness(dataset: str, age_seconds: float) -> None:
    """Publish how stale the newest bar of ``dataset`` is (seconds)."""
    DATA_FRESHNESS_SECONDS.labels(dataset=str(dataset)).set(
        max(float(age_seconds), 0.0)
    )


def record_data_quality(dataset: str, kind: str, count: int = 1) -> None:
    """Count data quality problems (missing/duplicate/outlier/mismatch...)."""
    issues = int(count)
    if issues <= 0:
        return
    DATA_QUALITY_ISSUES.labels(dataset=str(dataset), kind=str(kind)).inc(issues)


def record_ledger_check(
    check: str, mismatches: int, *, ok: bool | None = None
) -> None:
    """Record a reconciliation result (1 = clean, 0 = mismatch)."""
    mismatch_count = int(mismatches)
    clean = (mismatch_count == 0) if ok is None else bool(ok)
    LEDGER_CONSISTENCY.labels(check=str(check)).set(1.0 if clean else 0.0)
    if mismatch_count > 0:
        LEDGER_MISMATCHES.labels(kind=str(check)).inc(mismatch_count)


def record_factor_scan(dataset: str, rows: int) -> None:
    """Add scanned rows to the factor scan throughput counter."""
    scanned = int(rows)
    if scanned > 0:
        FACTOR_SCAN_ROWS.labels(dataset=str(dataset)).inc(scanned)


# ── Metrics Export ──────────────────────────────────────────────────────────

def get_metrics() -> bytes:
    """Get Prometheus metrics in text format."""
    if PROMETHEUS_AVAILABLE and REGISTRY:
        return generate_latest(REGISTRY)
    return b"# Prometheus metrics not available\n"


def get_content_type() -> str:
    """Get Prometheus content type."""
    return CONTENT_TYPE_LATEST


# ── Health Checks ───────────────────────────────────────────────────────────

@dataclass
class HealthCheck:
    """Health check result."""
    name: str
    status: str  # healthy, degraded, unhealthy
    message: str = ""
    latency_ms: float = 0.0
    details: dict = field(default_factory=dict)


class HealthChecker:
    """Aggregates multiple health checks."""

    def __init__(self):
        self._checks: dict[str, Callable[[], HealthCheck]] = {}

    def register(self, name: str, check_fn: Callable[[], HealthCheck]) -> None:
        """Register a health check."""
        self._checks[name] = check_fn

    def run_all(self) -> dict[str, HealthCheck]:
        """Run all registered health checks."""
        results = {}
        for name, check_fn in self._checks.items():
            start = time.perf_counter()
            try:
                result = check_fn()
                result.latency_ms = (time.perf_counter() - start) * 1000
                results[name] = result
            except Exception as e:
                results[name] = HealthCheck(
                    name=name,
                    status="unhealthy",
                    message=f"Check failed: {e}",
                    latency_ms=(time.perf_counter() - start) * 1000,
                )
        return results

    def overall_status(self) -> str:
        """Get overall health status."""
        results = self.run_all()
        if all(r.status == "healthy" for r in results.values()):
            return "healthy"
        if any(r.status == "unhealthy" for r in results.values()):
            return "unhealthy"
        return "degraded"


# Default health checker instance
health_checker = HealthChecker()


# ── Example Health Checks ───────────────────────────────────────────────────

def check_factor_store() -> HealthCheck:
    """Check factor store accessibility."""
    try:
        from quant.data.factor_store import list_factors
        factors = list_factors()
        return HealthCheck(
            name="factor_store",
            status="healthy",
            message=f"Factor store accessible ({len(factors)} factors)",
        )
    except Exception as e:
        return HealthCheck(
            name="factor_store",
            status="unhealthy",
            message=f"Factor store error: {e}",
        )


def check_disk_space(path: str = ".", min_free_gb: float = 1.0) -> HealthCheck:
    """Check available disk space."""
    import shutil
    try:
        total, used, free = shutil.disk_usage(path)
        free_gb = free / (1024**3)
        if free_gb < min_free_gb:
            return HealthCheck(
                name="disk_space",
                status="degraded",
                message=f"Low disk space: {free_gb:.1f} GB free",
            )
        return HealthCheck(
            name="disk_space",
            status="healthy",
            message=f"Disk space OK: {free_gb:.1f} GB free",
        )
    except Exception as e:
        return HealthCheck(
            name="disk_space",
            status="unhealthy",
            message=f"Disk check failed: {e}",
        )


def check_memory_usage(max_percent: float = 90.0) -> HealthCheck:
    """Check memory usage."""
    if not PSUTIL_AVAILABLE:
        return HealthCheck(
            name="memory",
            status="healthy",
            message="Memory check skipped (psutil not available)",
        )
    try:
        mem = psutil.virtual_memory()
        if mem.percent > max_percent:
            return HealthCheck(
                name="memory",
                status="degraded",
                message=f"High memory usage: {mem.percent:.1f}%",
            )
        return HealthCheck(
            name="memory",
            status="healthy",
            message=f"Memory usage OK: {mem.percent:.1f}%",
        )
    except Exception as e:
        return HealthCheck(
            name="memory",
            status="unhealthy",
            message=f"Memory check failed: {e}",
        )


# Register default health checks
health_checker = HealthChecker()
health_checker.register("factor_store", check_factor_store)
health_checker.register("disk_space", check_disk_space)
health_checker.register("memory", check_memory_usage)


# ── FastAPI Integration Helper ──────────────────────────────────────────────

try:
    from fastapi import FastAPI, Request, Response
    from fastapi.responses import PlainTextResponse

    def setup_monitoring(app: FastAPI) -> None:
        """Add monitoring endpoints to FastAPI app."""

        @app.get("/metrics")
        async def metrics():
            return PlainTextResponse(
                content=get_metrics().decode(),
                media_type=get_content_type(),
            )

        @app.get("/health")
        async def health():
            results = health_checker.run_all()
            overall = health_checker.overall_status()
            status_code = 200 if overall == "healthy" else (503 if overall == "unhealthy" else 200)
            return Response(
                content=structlog.processors.JSONRenderer()(
                    None, None, {
                        "status": overall,
                        "checks": {k: v.__dict__ for k, v in results.items()},
                    }
                ),
                status_code=status_code,
                media_type="application/json",
            )

        @app.middleware("http")
        async def track_requests(request: Request, call_next):
            start = time.perf_counter()
            response = await call_next(request)
            duration = time.perf_counter() - start

            API_REQUESTS.labels(
                method=request.method,
                endpoint=request.url.path,
                status=response.status_code,
            ).inc()
            API_DURATION.labels(
                method=request.method,
                endpoint=request.url.path,
            ).observe(duration)

            return response

except ImportError:
    def setup_monitoring(app):
        pass
