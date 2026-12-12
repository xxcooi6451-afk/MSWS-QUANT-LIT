"""Business metric helpers for the observability loop (plan 5.2)."""
from __future__ import annotations

import pytest
from prometheus_client import CollectorRegistry, Counter, Histogram

from quant.common import monitoring


def _scrape() -> str:
    return monitoring.get_metrics().decode("utf-8", "replace")


def test_business_helpers_are_exported():
    monitoring.record_order("buy", "filled")
    monitoring.record_order("sell", "rejected")
    monitoring.record_backtest("performance", "success", duration=1.25)
    monitoring.set_data_freshness("daily_bars", 3600.0)
    monitoring.record_data_quality("daily_bars", "duplicate", 2)
    monitoring.record_ledger_check("live_reconcile", 0)
    monitoring.record_factor_scan("daily_bars", 1000)

    text = _scrape()
    for metric in (
        "orders_total",
        "backtest_runs_total",
        "backtest_duration_seconds",
        "data_freshness_seconds",
        "data_quality_issues_total",
        "ledger_consistency",
        "factor_scan_rows_total",
    ):
        assert metric in text, f"{metric} missing from /metrics output"

    assert 'orders_total{side="buy",status="filled"}' in text
    assert 'data_freshness_seconds{dataset="daily_bars"}' in text


def test_ledger_check_records_mismatches():
    monitoring.record_ledger_check("unit_test_check", 3)
    text = _scrape()
    assert 'ledger_consistency{check="unit_test_check"} 0.0' in text
    assert 'ledger_mismatches_total{kind="unit_test_check"} 3.0' in text

    monitoring.record_ledger_check("unit_test_check", 0)
    assert 'ledger_consistency{check="unit_test_check"} 1.0' in _scrape()


def test_ledger_check_ok_flag_overrides_count():
    monitoring.record_ledger_check("unit_test_flag", 5, ok=True)
    assert 'ledger_consistency{check="unit_test_flag"} 1.0' in _scrape()


def test_backtest_context_manager_records_failure():
    with pytest.raises(RuntimeError):
        with monitoring.track_backtest("unit_test_strategy"):
            raise RuntimeError("boom")
    assert 'backtest_runs_total{status="failed",strategy="unit_test_strategy"}' in _scrape()


def test_zero_scan_rows_is_a_noop():
    before = _scrape()
    monitoring.record_factor_scan("daily_bars", 0)
    monitoring.record_data_quality("daily_bars", "noop", 0)
    assert _scrape() == before


def test_metric_helpers_never_raise_on_bad_input():
    # Defensive: helpers are called from hot paths and must be safe.
    monitoring.record_backtest("perf", "success", duration=-1.0)
    monitoring.set_data_freshness("daily_bars", -5.0)
    monitoring.record_ledger_check("x", -2)
    assert _scrape()


# ── 装饰器、上下文管理器与健康检查（此前未覆盖） ─────────────────────────────

@pytest.fixture()
def isolated_metrics():
    """挂在独立 registry 上的指标，避免污染全局 REGISTRY。"""
    registry = CollectorRegistry()
    return {
        "registry": registry,
        "ops": Counter("probe_ops_total", "ops", ["stage", "status"], registry=registry),
        "duration": Histogram("probe_ops_seconds", "dur", ["stage"], registry=registry),
        "calls": Counter("probe_calls_total", "calls", registry=registry),
        "hist": Histogram("probe_deco_seconds", "deco", registry=registry),
    }


def test_track_operation_counts_success(isolated_metrics):
    # 回归：原实现在已绑定的子指标上再调 .labels()，两种用法都会抛
    # ValueError: Incorrect label names，函数从未可用过。
    with monitoring.track_operation(
            isolated_metrics["ops"], isolated_metrics["duration"], {"stage": "mining"}):
        pass
    registry = isolated_metrics["registry"]
    assert registry.get_sample_value(
        "probe_ops_total", {"stage": "mining", "status": "success"}) == 1.0
    assert registry.get_sample_value("probe_ops_seconds_count", {"stage": "mining"}) == 1.0


def test_track_operation_counts_failure_and_reraises(isolated_metrics):
    with pytest.raises(RuntimeError), monitoring.track_operation(
            isolated_metrics["ops"], isolated_metrics["duration"], {"stage": "mining"}):
        raise RuntimeError("boom")
    assert isolated_metrics["registry"].get_sample_value(
        "probe_ops_total", {"stage": "mining", "status": "failed"}) == 1.0


def test_track_duration_observes_and_preserves_result(isolated_metrics):
    @monitoring.track_duration(isolated_metrics["hist"])
    def work():
        return 42

    assert work() == 42
    assert isolated_metrics["registry"].get_sample_value(
        "probe_deco_seconds_count") == 1.0


def test_count_calls_increments_per_call(isolated_metrics):
    @monitoring.count_calls(isolated_metrics["calls"])
    def work():
        return 7

    work()
    work()
    assert isolated_metrics["registry"].get_sample_value("probe_calls_total") == 2.0


class TestHealthChecker:
    def test_all_healthy(self):
        checker = monitoring.HealthChecker()
        checker.register("a", lambda: monitoring.HealthCheck("a", "healthy"))
        checker.register("b", lambda: monitoring.HealthCheck("b", "healthy"))
        assert checker.overall_status() == "healthy"

    def test_unhealthy_wins_over_degraded(self):
        checker = monitoring.HealthChecker()
        checker.register("a", lambda: monitoring.HealthCheck("a", "degraded"))
        checker.register("b", lambda: monitoring.HealthCheck("b", "unhealthy"))
        assert checker.overall_status() == "unhealthy"

    def test_degraded_when_no_failures(self):
        checker = monitoring.HealthChecker()
        checker.register("a", lambda: monitoring.HealthCheck("a", "degraded"))
        assert checker.overall_status() == "degraded"

    def test_raising_check_becomes_unhealthy(self):
        checker = monitoring.HealthChecker()

        def boom():
            raise RuntimeError("down")

        checker.register("boom", boom)
        result = checker.run_all()["boom"]
        assert result.status == "unhealthy"
        assert "down" in result.message

    def test_latency_is_recorded(self):
        checker = monitoring.HealthChecker()
        checker.register("a", lambda: monitoring.HealthCheck("a", "healthy"))
        assert checker.run_all()["a"].latency_ms >= 0.0


def test_content_type_is_prometheus_text():
    assert "text/plain" in monitoring.get_content_type()
