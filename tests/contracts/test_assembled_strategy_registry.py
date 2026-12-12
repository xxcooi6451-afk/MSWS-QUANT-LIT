"""契约：已装配策略的注册表读取、重建、API 与回测接入。"""
from __future__ import annotations

import sys
from pathlib import Path
from urllib.parse import urlparse

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from quant.backtest.strategies.adapters import make_entry, make_exit
from quant.backtest.strategies.spec import SizingSpec, StrategySpec
from quant.backtest.strategies.validated_registry import (
    StrategyDescriptor,
    ValidatedStrategyRegistry,
    build_assembled_strategy,
    list_assembled_strategies,
    load_default_registry,
)
from quant.exceptions import ConfigurationError


class _Report:
    def __init__(self, passed: bool = True):
        self.passed = passed

    def to_dict(self) -> dict:
        return {"passed": self.passed, "checks": []}


def _spec(name: str = "demo-trend") -> StrategySpec:
    return StrategySpec(
        name=name, style="trend",
        entries=(make_entry("dual_ma", {"short": 5, "long": 20}),),
        exits=(make_exit("stop_loss"),), cash=1_000_000.0)


def _registry_file(tmp_path: Path) -> Path:
    registry = ValidatedStrategyRegistry()
    registry.register(StrategyDescriptor.from_spec(_spec()), _Report())
    return registry.dump(tmp_path / "validated.json")


def test_missing_registry_file_returns_empty(tmp_path):
    registry = load_default_registry(tmp_path / "nope.json")

    assert registry.names() == []
    assert list_assembled_strategies(tmp_path / "nope.json") == []


def test_list_assembled_strategies_summarises_descriptor(tmp_path):
    path = _registry_file(tmp_path)

    rows = list_assembled_strategies(path)

    assert len(rows) == 1
    assert rows[0]["name"] == "demo-trend"
    assert rows[0]["style"] == "trend"
    assert rows[0]["entries"] == ["dual_ma"]
    assert rows[0]["exits"] == ["stop_loss"]
    assert rows[0]["sizing"] is None          # 未指定 → 继承默认 fixed_fraction
    assert rows[0]["entry_sizing"] == {}
    assert rows[0]["passed"] is True


def test_list_assembled_strategies_exposes_sizing(tmp_path):
    """UI 需要看到策略级定量与各买入因子的定量覆盖。"""
    entry = make_entry("dual_ma", {"short": 5, "long": 20},
                       sizing=SizingSpec(mode="equity_fraction"))
    spec = StrategySpec(name="sized", style="trend", entries=(entry,),
                        exits=(make_exit("stop_loss"),),
                        sizing=SizingSpec(mode="vol_target"), cash=100_000.0)
    registry = ValidatedStrategyRegistry()
    registry.register(StrategyDescriptor.from_spec(spec), _Report())
    path = registry.dump(tmp_path / "validated.json")

    row = list_assembled_strategies(path)[0]

    assert row["sizing"]["mode"] == "vol_target"
    assert row["entry_sizing"]["dual_ma"]["mode"] == "equity_fraction"


def test_build_assembled_strategy_rebuilds_spec(tmp_path):
    path = _registry_file(tmp_path)

    spec = build_assembled_strategy("demo-trend", path)

    assert spec.name == "demo-trend"
    assert spec.entries[0].params == {"short": 5, "long": 20}
    assert [x.name for x in spec.exits] == ["stop_loss"]


def test_build_unknown_assembled_strategy_is_rejected(tmp_path):
    path = _registry_file(tmp_path)

    with pytest.raises(ConfigurationError):
        build_assembled_strategy("nope", path)


def test_assembled_strategies_route(monkeypatch):
    from deploy import http_get_routes

    monkeypatch.setattr(
        "quant.backtest.strategies.assembled_presets.list_preset_summaries",
        lambda *_args, **_kwargs: [],
    )
    monkeypatch.setattr(
        "quant.backtest.strategies.validated_registry.list_assembled_strategies",
        lambda *a, **k: [{"name": "demo-trend", "style": "trend",
                          "entries": ["dual_ma"], "exits": ["stop_loss"],
                          "passed": True}],
    )
    captured = []

    class FakeHandler(http_get_routes.GetRouteMixin):
        def _runtime(self):
            return None          # 该路由不需要 app

        def _json(self, obj, code=200):
            captured.append((obj, code))

    handled = FakeHandler()._handle_catalog_get(
        "/api/strategies/assembled", urlparse(""))

    assert handled is True
    body, code = captured[-1]
    assert code == 200
    assert body["strategies"][0]["name"] == "demo-trend"


def test_assembled_strategies_route_merges_presets(monkeypatch):
    from deploy import http_get_routes

    monkeypatch.setattr(
        "quant.backtest.strategies.assembled_presets.list_preset_summaries",
        lambda *_args, **_kwargs: [
            {"name": "trend_blend", "kind": "single", "passed": True},
        ],
    )
    monkeypatch.setattr(
        "quant.backtest.strategies.validated_registry.list_assembled_strategies",
        lambda *_args, **_kwargs: [
            {"name": "demo-trend", "style": "trend", "passed": True},
        ],
    )
    captured = []

    class FakeHandler(http_get_routes.GetRouteMixin):
        def _runtime(self):
            return None

        def _json(self, obj, code=200):
            captured.append((obj, code))

    FakeHandler()._handle_catalog_get("/api/strategies/assembled", urlparse(""))
    names = [row["name"] for row in captured[-1][0]["strategies"]]
    assert names == ["trend_blend", "demo-trend"]


def test_service_builds_from_assembled_name(tmp_path, monkeypatch):
    """回测配置里给 strategy_name 时，service 应从注册表重建装配策略。"""
    from quant.backtest.strategies import validated_registry as vr
    from quant.services.backtest_service_execution import BacktestExecutionMixin

    path = _registry_file(tmp_path)
    monkeypatch.setattr(vr, "default_registry_path", lambda: path)

    bars = [{"date": f"2026-09-{10 + i:02d}", "open": 10.0, "close": 10.0,
             "high": 10.0, "low": 10.0, "volume": 10000} for i in range(4)]
    prepared = {
        "port": {"strategy_name": "demo-trend"},
        "cash0": 100_000.0,
        "max_position_pct": 1.0,
        "bars_map": {"sh600000": bars},
    }
    service = object.__new__(BacktestExecutionMixin)

    config = service._build_portfolio_strategy_config(None, prepared)

    assert "sh600000" in config["targets"]
    assert config["strategy_name"] == "demo-trend"


def test_frontend_has_assembled_strategy_selector():
    view = (ROOT / "deploy" / "frontend" / "views" / "app.html").read_text(
        encoding="utf-8")
    frontend = (ROOT / "deploy" / "frontend" / "js" / "backtest.js").read_text(
        encoding="utf-8")

    assert "bt-assembled" in view
    assert "loadAssembledStrategies" in frontend
    assert "'/api/strategies/assembled'" in frontend
    assert "portfolio.strategy_name" in frontend


def test_frontend_assembled_label_shows_sizing_mode():
    """下拉标签带上策略级定量方式（来自 API 的 sizing.mode）。"""
    frontend = (ROOT / "deploy" / "frontend" / "js" / "backtest.js").read_text(
        encoding="utf-8")

    assert "s.sizing.mode" in frontend
    assert "·${esc(mode)}" in frontend
