"""Section 7.4 layer-boundary guard: a lower layer must not import a higher one.

Tiers (a lower tier may not import a higher one):

* 0 foundation     exceptions / config / common / policies / context / db /
                   lineage / events
* 1 data           data / store
* 2 domain         factors / factors_zoo / portfolio / risk / derivatives / sector
* 3 engine         backtest / execution / ledger / ml / selection / ump
* 4 orchestration  services / agent / analysis / pool

New upward imports fail immediately. Edges in ``KNOWN_BOUNDARY_DEBT`` are
reviewed existing debt, each with a reason; fixing one requires deleting its
entry, so the list can only ratchet down.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUANT = ROOT / "quant"

TIERS: dict[str, int] = {
    # 0 - foundation
    "exceptions": 0,
    "config": 0,
    "common": 0,
    "policies": 0,
    "context": 0,
    "db": 0,
    "lineage": 0,
    "events": 0,
    # 1 - data
    "data": 1,
    "store": 1,
    # 2 - domain
    "factors": 2,
    "factors_zoo": 2,
    "portfolio": 2,
    "risk": 2,
    "derivatives": 2,
    "sector": 2,
    # 3 - engine
    "backtest": 3,
    "execution": 3,
    "ledger": 3,
    "ml": 3,
    "selection": 3,
    "ump": 3,
    # 4 - orchestration
    "services": 4,
    "agent": 4,
    "analysis": 4,
    "pool": 4,
}

# Reviewed existing debt: source (lower tier) importing target (higher tier).
KNOWN_BOUNDARY_DEBT: dict[tuple[str, str], str] = {
    (
        "factors",
        "backtest",
    ): "factor scoring reuses backtest.performance.PerformanceEngine",
    ("factors", "services"): "LLM-seeded baselines call the services.llm_client",
    (
        "data",
        "backtest",
    ): "factor_registry reuses backtest.multi_factor_model.FactorReturns",
    ("store", "backtest"): "store reuses the backtest.hashes utility",
    ("common", "data"): "monitoring defers a quant.data.factor_store import",
    ("backtest", "services"): "walk-forward execution calls the backtest service",
    ("execution", "services"): "commission broker reuses services.broker_http session",
    ("risk", "services"): "daily-risk breaches are pushed through services.alerting",
    ("factors", "ml"): "LightGBM factor research reuses validated ML models and splits",
}


def _upward_imports() -> dict[tuple[str, str], list[str]]:
    """Map ``(lower_layer, higher_layer) -> ['path:line', ...]``."""
    found: dict[tuple[str, str], list[str]] = {}
    for path in QUANT.rglob("*.py"):
        parts = path.relative_to(QUANT).parts
        if not parts or parts[0].startswith("_"):
            continue
        source = parts[0]
        if source not in TIERS:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            modules: list[str] = []
            if isinstance(node, ast.ImportFrom) and node.module:
                modules.append(node.module)
            elif isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            for module in modules:
                if not module.startswith("quant."):
                    continue
                target = module.split(".")[1]
                if target not in TIERS or target == source:
                    continue
                if TIERS[source] < TIERS[target]:
                    location = f"{path.relative_to(ROOT).as_posix()}:{node.lineno}"
                    found.setdefault((source, target), []).append(location)
    return found


def test_no_new_upward_layer_imports():
    unexpected = {
        edge: locations
        for edge, locations in _upward_imports().items()
        if edge not in KNOWN_BOUNDARY_DEBT
    }
    assert not unexpected, (
        "new upward layer import(s): keep lower layers free of higher ones, or "
        f"add a reviewed KNOWN_BOUNDARY_DEBT entry: {unexpected}"
    )


def test_boundary_debt_list_is_not_stale():
    actual = set(_upward_imports())
    stale = sorted(set(KNOWN_BOUNDARY_DEBT) - actual)
    assert not stale, (
        f"these edges no longer exist, delete them from KNOWN_BOUNDARY_DEBT: {stale}"
    )
