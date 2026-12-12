"""Round 1 SEC-I-01..12 upgrade contracts.

The tests use injected providers, temporary files, and in-memory engines so
none of them depend on network access or mutable global state.
"""
from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final, get_type_hints

import pytest

from quant import costs
from quant.agent.router import IntentRouter, RouteRule
from quant.backtest.slippage import SlippageConfig, compute_slippage_rate
from quant.common import errors
from quant.context import BacktestContext
from quant.data.contract_adapter import ContractAdapter
from quant.data.registry import ProviderRegistry
from quant.ledger.ledger import Ledger
from quant.ledger.paper import PaperLedger
from quant.lineage import RunLineage
from quant.policies import CostPolicy, ExecutionPolicy
from quant.pool.store import PoolStore
from quant.portfolio.engine import PortfolioEngine


class _HealthProvider:
    def __init__(self, available: bool = True):
        self.provider_id = "health"
        self.calls = 0
        self.available = available

    def is_available(self) -> bool:
        self.calls += 1
        return self.available


def test_provider_health_check_is_cached_until_interval_expires():
    now = [100.0]
    provider = _HealthProvider()
    registry = ProviderRegistry(
        health_check_interval_sec=30,
        clock=lambda: now[0],
    )
    registry.register(provider)

    first = registry.health_check()
    second = registry.health_check()
    now[0] += 29.0
    third = registry.health_check()
    now[0] += 1.0
    registry.health_check(force=True)

    assert first["health"]["available"] is True
    assert second is first
    assert third is first
    assert provider.calls == 2


def test_contract_adapter_exposes_delegate_health():
    delegate = _HealthProvider(available=False)
    assert ContractAdapter(delegate).is_available() is False
    assert delegate.calls == 1


def test_registry_exports_circuit_metrics_in_prometheus_format():
    registry = ProviderRegistry()
    registry.register(_HealthProvider(), provider_id="quoted\"provider")
    entry = registry._entries['quoted"provider']
    entry.breaker.state = "OPEN"
    entry.breaker.failure_count = 3
    entry.breaker.record_latency(10)
    entry.breaker.record_latency(20)
    entry.breaker.record_latency(300)

    text = registry.export_prometheus()

    assert 'vibe_circuit_state{provider="quoted\\"provider"} 2' in text
    assert 'vibe_circuit_failure_count{provider="quoted\\"provider"} 3' in text
    assert "vibe_circuit_latency_p99_ms{provider=" in text
    assert text.startswith("# HELP vibe_circuit_state ")


def test_metrics_endpoint_is_registered_in_get_route_layer():
    source = Path("deploy/http_get_routes.py").read_text(encoding="utf-8")
    assert "if p == '/metrics':" in source
    assert "export_prometheus()" in source
    assert "text/plain; version=0.0.4" in source


def test_duckdb_store_uses_bounded_read_connection_pool(tmp_path):
    pytest.importorskip("duckdb")
    store_module = pytest.importorskip("quant.store.duckdb_store")
    store = store_module.DuckRunStore(
        str(tmp_path / "runs.duckdb"), max_read_connections=2)
    try:
        record = {
            "id": "r1", "symbol": "sh600519", "start": "2026-01-01",
            "end": "2026-01-31", "strategy": "test", "strategy_type": "ma_cross",
            "engine_version": "v2", "data_source": "test", "created": "now",
            "metrics": {"sharpe": 1.0},
        }
        store.insert_run(record)
        assert len(store.list_runs()) == 1
        stats = store.pool_stats()
        assert stats == {"read_connections": 2, "max_read_connections": 2}
    finally:
        store.close()

    memory_store = store_module.DuckRunStore(":memory:")
    try:
        assert memory_store.pool_stats() == {
            "read_connections": 0, "max_read_connections": 2,
        }
    finally:
        memory_store.close()


def test_duckdb_read_pool_rejects_non_select_statements(tmp_path):
    pytest.importorskip("duckdb")
    store_module = pytest.importorskip("quant.store.duckdb_store")
    store = store_module.DuckRunStore(str(tmp_path / "runs.duckdb"))
    try:
        read_connection = store._get_read_connection()
        with pytest.raises(RuntimeError, match="SELECT"):
            read_connection.execute("DELETE FROM runs")
    finally:
        store.close()


def test_slippage_limit_is_expressed_in_basis_points():
    config = SlippageConfig()
    assert config.max_slippage_bps == 500
    assert config.max_impact == pytest.approx(0.05)

    bps_config = SlippageConfig(model="sqrt_impact", max_slippage_bps=25,
                                eta=1.0)
    rate = compute_slippage_rate(100_000_000, {"volume": 1}, bps_config)
    assert rate == pytest.approx(0.0025)

    legacy = SlippageConfig(max_impact=0.005)
    assert legacy.max_slippage_bps == 50
    assert "max_slippage_bps" in legacy.to_dict()

    with pytest.raises(ValueError, match="max_slippage_bps.*max_impact"):
        SlippageConfig(max_slippage_bps=100, max_impact=0.005)


def test_available_to_sell_caches_instrument_type(monkeypatch):
    calls = []
    monkeypatch.setattr(costs, "instrument_type", lambda code: calls.append(code) or "stock")
    costs.clear_instrument_type_cache()

    assert costs.available_to_sell(100, 30, True, "sh600519") == 70
    assert costs.available_to_sell(100, 30, True, "sh600519") == 70
    assert calls == ["sh600519"]

    costs.available_to_sell(100, 30, True, "sz000001")
    assert calls == ["sh600519", "sz000001"]
    costs.clear_instrument_type_cache()


@dataclass(frozen=True)
class _IdempotentFill:
    fill_id: str
    security_id: str
    side: str
    quantity: int
    fill_price: float
    commission: float = 0.0


def test_ledger_apply_fill_is_idempotent_by_fill_id():
    ledger = Ledger(1_000)
    fill = _IdempotentFill("F1", "AAA", "buy", 10, 10.0)

    assert ledger.apply_fill(fill) is True
    cash_after_first = ledger.snapshot()["cash"]
    assert ledger.apply_fill(fill) is False
    assert ledger.snapshot()["cash"] == cash_after_first


def test_paper_ledger_persists_fill_id_and_replay_skips_duplicates(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = PaperLedger(1_000, event_log_path=str(path))
    fill = _IdempotentFill("F1", "AAA", "buy", 10, 10.0)
    assert ledger.apply_fill(fill) is True
    assert ledger.apply_fill(fill) is False

    lines = [json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()]
    assert [line["type"] for line in lines] == ["header", "fill"]
    assert lines[1]["fill_id"] == "F1"

    duplicated = path.read_text(encoding="utf-8") + json.dumps(
        lines[1], ensure_ascii=False, sort_keys=True) + "\n"
    path.write_text(duplicated, encoding="utf-8")
    restored = PaperLedger.replay(str(path))
    assert restored.snapshot() == ledger.snapshot()


def test_pool_store_update_uses_optimistic_version(tmp_path):
    store = PoolStore(str(tmp_path / "pools.json"))
    pool = store.create("backtest", "pool")
    assert pool["version"] == 1

    with pytest.raises(ValueError, match="expected_version"):
        store.update(pool["id"], {"name": "stale"}, expected_version=99)
    assert store.get(pool["id"])["name"] == "pool"

    updated = store.update(pool["id"], {"name": "fresh"}, expected_version=1)
    assert updated["version"] == 2
    assert updated["name"] == "fresh"

    with pytest.raises(ValueError, match="expected_version"):
        store.update(pool["id"], {"name": "conflict"}, expected_version=1)


def test_intent_router_returns_auditable_route_result():
    router = IntentRouter()
    router.add(RouteRule(tool="quote", keywords=("行情", "现价"), priority=10))
    router.add(RouteRule(tool="backtest", keywords=("回测",), priority=1))

    result = router.route_result("600519 现在行情多少")
    assert result.tool == "quote"
    assert result.confidence > 0
    assert "行情" in result.matched_keywords

    miss = router.route_result("今天天气怎么样")
    assert miss.tool is None
    assert miss.confidence == 0.0
    assert miss.matched_keywords == ()
    assert router.route("600519 现在行情多少") == "quote"


def test_quant_errors_carry_stable_error_codes():
    custom = errors.QuantError("custom failure", error_code="CUSTOM_CODE")
    assert custom.error_code == "CUSTOM_CODE"

    assert errors.DataError("data failure").error_code == "DATA_ERROR"
    unavailable = errors.DataProviderUnavailableError("provider unavailable")
    assert unavailable.error_code == "DATA_PROVIDER_UNAVAILABLE"


def _portfolio_context(cost_policy):
    dates = ["2024-01-01", "2024-01-02", "2024-01-03"]
    return BacktestContext(
        run_id="r-sec-i", strategy_id="st", strategy_version="1",
        snapshot_id="s1", universe_id="u1", universe_version="1",
        calendar_id="CN_A", timezone="Asia/Shanghai",
        start_date=dates[0], end_date=dates[-1],
        execution_policy=ExecutionPolicy(timing="next_open", max_wait_bars=5),
        cost_policy=cost_policy, random_seed=0,
        simulation_time=dates[0] + "T15:00:00",
        data={"bars": {"AAA": [
            {"date": date, "open": 10.0, "close": 10.0}
            for date in dates
        ]}},
        lineage=RunLineage(run_id="r-sec-i", created_at=dates[0] + "T00:00:00"),
    )


def _run_portfolio(targets, *, cost_policy=None, cash=100_000, **strategy):
    config = {"targets": {"AAA": targets}, "cash": cash, **strategy}
    return PortfolioEngine().run(
        context=_portfolio_context(cost_policy or CostPolicy(
            fee_rate=0.0, slippage_rate=0.0)),
        strategy_config=config,
    )


def test_cost_policy_has_default_order_value_cap():
    assert CostPolicy().max_order_value_pct == 0.1
    with pytest.raises(ValueError, match="max_order_value_pct"):
        CostPolicy(max_order_value_pct=1.5)


def test_portfolio_engine_blocks_orders_above_value_cap():
    result = _run_portfolio([2000, 2000, 2000])
    assert result.trades == ()
    assert len(result.cancelled) == 1
    assert result.cancelled[0]["reason"] == "max_order_value_pct"


def test_portfolio_engine_blocks_positions_above_default_position_cap():
    policy = CostPolicy(
        fee_rate=0.0, slippage_rate=0.0, max_order_value_pct=1.0)
    result = _run_portfolio(
        [3000, 3000, 3000], cost_policy=policy)
    assert result.trades == ()
    assert len(result.cancelled) == 1
    assert result.cancelled[0]["reason"] == "max_position_pct"


def test_portfolio_engine_risk_caps_can_be_relaxed_for_legacy_tests():
    policy = CostPolicy(
        fee_rate=0.0, slippage_rate=0.0, max_order_value_pct=1.0)
    result = _run_portfolio(
        [3000, 3000, 3000], cost_policy=policy, max_position_pct=1.0)
    assert len(result.trades) == 1
    assert result.cancelled == ()


def test_security_boundary_constants_are_declared_final():
    from quant.backtest import reproducibility, strategy_parser
    from quant.data import bars, contract
    from quant.pool import filters, service, store

    expected = {
        contract: {"CONTRACT_VERSION": Final[str]},
        bars: {"VALID_GRANULARITIES": Final[tuple[str, ...]]},
        strategy_parser: {"STRATEGY_TYPES": Final[tuple[str, ...]]},
        filters: {"FILTER_TYPES": Final[tuple[str, ...]]},
        service: {"METRICS": Final[tuple[str, ...]]},
        store: {"KINDS": Final[tuple[str, ...]]},
        reproducibility: {
            "REPRODUCIBLE": Final[str],
            "NOT_REPRODUCIBLE": Final[str],
            "UNKNOWN": Final[str],
            "L1_FIELDS": Final[tuple[str, ...]],
            "ARTIFACT_KEYS": Final[tuple[str, ...]],
        },
    }
    for module, annotations in expected.items():
        hints = get_type_hints(module)
        for name, annotation in annotations.items():
            assert hints[name] == annotation, (module.__name__, name)
    from quant.backtest import slippage
    from quant.engine_v2 import ENGINE_VERSION
    from quant.portfolio import engine as portfolio_engine
    from quant.services import llm_client

    assert slippage.__annotations__["DEFAULT_ETA"] == Final[float]
    assert slippage.__annotations__["DEFAULT_MAX_SLIPPAGE_BPS"] == Final[float]
    assert ENGINE_VERSION == "engine_v2-1.1"
    assert portfolio_engine.__annotations__["DEFAULT_MAX_POSITION_PCT"] == Final[float]
    assert llm_client.__annotations__["MAX_REQUEST_BYTES"] == Final[int]
    assert llm_client.__annotations__["MAX_RESPONSE_BYTES"] == Final[int]
    assert llm_client.__annotations__["DEFAULT_MAX_TOKENS"] == Final[int]

    from quant.services import backtest_service
    assert get_type_hints(backtest_service)["ALLOWED_DATA_SOURCES"] == Final[frozenset[str]]


def test_security_boundary_constants_are_not_rebound_in_production_sources():
    """SEC-I-12: Final constants must have one source assignment and no rebinding."""
    root = Path(__file__).resolve().parents[2]
    canonical = {
        "quant/data/contract.py": {"CONTRACT_VERSION"},
        "quant/data/bars.py": {"VALID_GRANULARITIES"},
        "quant/backtest/strategy_parser.py": {"STRATEGY_TYPES"},
        "quant/backtest/reproducibility.py": {
            "REPRODUCIBLE", "NOT_REPRODUCIBLE", "UNKNOWN", "L1_FIELDS", "ARTIFACT_KEYS",
        },
        "quant/backtest/slippage.py": {
            "DEFAULT_ETA", "DEFAULT_MAX_SLIPPAGE_BPS",
        },
        "quant/engine_v2.py": {"ENGINE_VERSION"},
        "quant/pool/filters.py": {"FILTER_TYPES"},
        "quant/pool/service.py": {"METRICS"},
        "quant/pool/store.py": {"KINDS"},
        "quant/portfolio/engine_config.py": {"DEFAULT_MAX_POSITION_PCT"},
        "quant/services/backtest_service_config.py": {"ALLOWED_DATA_SOURCES"},
        "quant/services/llm_client.py": {
            "MAX_REQUEST_BYTES", "MAX_RESPONSE_BYTES", "DEFAULT_MAX_TOKENS",
        },
    }
    canonical_modules = {
        rel_path[:-3].replace("/", "."): names for rel_path, names in canonical.items()
    }
    compatibility_reexports = {
        "quant/portfolio/engine.py": {"DEFAULT_MAX_POSITION_PCT"},
        "quant/services/backtest_service.py": {"ALLOWED_DATA_SOURCES"},
    }
    violations = []

    for rel_path, names in canonical.items():
        path = root / rel_path
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        assignments = []
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if node.target.id in names:
                    assignments.append(node)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in names:
                        assignments.append(node)
                        break
        if len(assignments) != len(names):
            violations.append(f"{rel_path}: expected {len(names)} source assignments, found {len(assignments)}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Global) and set(node.names) & names:
                violations.append(f"{rel_path}:{node.lineno}: global rebinding of {sorted(set(node.names) & names)}")

    production_files = [*(root / "quant").rglob("*.py"), *(root / "deploy").rglob("*.py")]
    for path in production_files:
        rel_path = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        module_aliases = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.asname:
                        module_aliases[alias.asname] = alias.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                for alias in node.names:
                    local_name = alias.asname or alias.name
                    module_aliases[local_name] = f"{node.module}.{alias.name}"
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if not (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)):
                        continue
                    module_path = module_aliases.get(target.value.id)
                    if module_path not in canonical_modules:
                        continue
                    if target.attr in canonical_modules[module_path]:
                        violations.append(f"{rel_path}:{node.lineno}: rebinding {module_path}.{target.attr}")
        if rel_path in compatibility_reexports:
            for node in tree.body:
                if not isinstance(node, ast.AnnAssign) or not isinstance(node.target, ast.Name):
                    continue
                if node.target.id not in compatibility_reexports[rel_path]:
                    continue
                if not isinstance(node.value, (ast.Name, ast.Attribute)):
                    violations.append(f"{rel_path}:{node.lineno}: compatibility export must be an alias")

    assert not violations, "\n".join(violations)
