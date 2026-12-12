"""契约：UMP 裁判在回测侧的接入（模型发现 + 配置启用 + 拦截留痕）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from quant.ump.integration import list_ump_models  # noqa: E402
from quant.ump.main import UmpConfig, UmpMain  # noqa: E402


def _bars(closes):
    return [
        {
            "date": f"2026-09-{10 + i:02d}",
            "open": c,
            "close": c,
            "high": c,
            "low": c,
            "volume": 10000,
        }
        for i, c in enumerate(closes)
    ]


def _dump_main_model(path: Path) -> Path:
    """造一个最小可用的主裁模型（两个簇的平凡参数即可满足加载契约）。"""
    import numpy as np

    from quant.ump.dataset import TradeSample

    samples = []
    for i in range(20):
        good = i % 2 == 0
        samples.append(
            TradeSample(
                "AAA",
                f"e{i}",
                f"x{i}",
                {"price_rank_20": 0.2 if good else 0.9, "vol_5": 0.01},
                pnl=100.0 if good else -100.0,
                label=1 if good else 0,
            )
        )
    model = UmpMain(UmpConfig(n_components=2, bad_ratio_threshold=0.6))
    model.fit(samples)
    assert np is not None
    return model.dump(path)


def test_list_ump_models_finds_main_and_committee(tmp_path):
    _dump_main_model(tmp_path / "solo.json")
    committee = tmp_path / "combo"
    committee.mkdir()
    (committee / "manifest.json").write_text(
        json.dumps({"version": 1, "mode": "any", "main": "main.json"}), encoding="utf-8"
    )
    (committee / "main.json").write_text(json.dumps({"version": 1}), encoding="utf-8")

    models = list_ump_models(tmp_path)

    kinds = {m["name"]: m["kind"] for m in models}
    assert kinds == {"solo": "main", "combo": "committee"}
    solo = next(m for m in models if m["name"] == "solo")
    assert solo["blocked_clusters"], "单主裁应带出拦截簇信息"


def test_list_ump_models_ignores_broken_files(tmp_path):
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    _dump_main_model(tmp_path / "ok.json")

    names = [m["name"] for m in list_ump_models(tmp_path)]

    assert names == ["ok"]


def test_list_ump_models_missing_dir_returns_empty(tmp_path):
    assert list_ump_models(tmp_path / "nope") == []


def test_ump_models_route_returns_model_list(monkeypatch):
    from deploy import http_get_routes

    monkeypatch.setattr(
        "quant.ump.integration.list_ump_models",
        lambda *_args, **_kwargs: [{"name": "demo", "path": "/x", "kind": "main"}],
    )
    captured = []

    class FakeHandler(http_get_routes.GetRouteMixin):
        def _json(self, obj, code=200):
            captured.append((obj, code))

        def _err(self, code, msg):
            captured.append((msg, code))

    handled = FakeHandler()._handle_backtest_ump_models_get(
        "/api/backtest/ump-models", urlparse("")
    )

    assert handled is True
    body, code = captured[-1]
    assert code == 200 and body["models"][0]["name"] == "demo"


def test_ump_models_route_ignores_other_paths():
    from deploy import http_get_routes

    class FakeHandler(http_get_routes.GetRouteMixin):
        def _json(self, _obj, _code=200):  # pragma: no cover - 不应被调用
            raise AssertionError("不应产生响应")

    assert (
        FakeHandler()._handle_backtest_ump_models_get(
            "/api/backtest/history", urlparse("")
        )
        is False
    )


def test_service_enables_ump_from_portfolio_config(tmp_path):
    """配置里给出模型路径时，service 层应把裁判挂进风控链。"""
    from quant.services.backtest_service_execution import BacktestExecutionMixin

    model_path = _dump_main_model(tmp_path / "main.json")
    bars = _bars([10.0, 10.5, 11.0])
    prepared = {
        "port": {"ump": {"model_path": str(model_path)}},
        "cash0": 100_000.0,
        "max_position_pct": 1.0,
        "bars_map": {"sh600000": bars},
    }
    service = object.__new__(BacktestExecutionMixin)

    class _App:
        @staticmethod
        def _core():  # pragma: no cover - 走 targets 分支时不需要
            raise AssertionError

    # 无 spec/strategies → 走 targets 分支，需要 _build_portfolio_targets
    service._build_portfolio_targets = lambda _app, _prep: {"sh600000": [0, 0, 0]}

    config = service._build_portfolio_strategy_config(None, prepared)

    assert config["ump"]["model_path"] == str(model_path)
    assert len(config["risk_chain"]) == 1


def _dump_committee_with_meta(tmp_path: Path) -> Path:
    """落盘一个二级裁判（meta 模式）的综合裁决目录。"""
    from quant.ump.committee import UmpCommittee
    from quant.ump.dataset import TradeSample
    from quant.ump.edge import EdgeJudge, EdgeRule
    from quant.ump.hierarchy import MetaJudge

    rules = [
        EdgeRule(
            name="a",
            feature="fa",
            direction="above",
            threshold=0.5,
            bad_ratio=0.5,
            support=60,
        ),
        EdgeRule(
            name="b",
            feature="fb",
            direction="above",
            threshold=0.5,
            bad_ratio=0.5,
            support=60,
        ),
    ]
    samples = (
        [
            TradeSample("AAA", f"b{i}", f"x{i}", {"fa": 1.0, "fb": 1.0}, -9.0, 0)
            for i in range(30)
        ]
        + [
            TradeSample("AAA", f"ga{i}", f"x{i}", {"fa": 1.0, "fb": 0.0}, 9.0, 1)
            for i in range(30)
        ]
        + [
            TradeSample("AAA", f"gb{i}", f"x{i}", {"fa": 0.0, "fb": 1.0}, 9.0, 1)
            for i in range(30)
        ]
    )
    committee = UmpCommittee(
        edges=EdgeJudge(rules=rules),
        meta=MetaJudge.fit(samples, rules),
        mode="meta",
    )
    return committee.dump(tmp_path / "combo")


def test_list_ump_models_reports_meta_part(tmp_path):
    _dump_committee_with_meta(tmp_path)

    entry = next(m for m in list_ump_models(tmp_path) if m["name"] == "combo")

    assert entry["kind"] == "committee"
    assert entry["mode"] == "meta"
    assert entry["parts"] == ["edges", "meta"]


def test_committee_directory_is_loadable_and_attachable(tmp_path):
    """UI 下拉会给出综合裁决**目录**，service 层必须能加载而不是报错。"""
    from quant.ump.integration import attach_ump_risk_chain, load_ump_model

    base = _dump_committee_with_meta(tmp_path)

    model = load_ump_model(base)
    assert model.mode == "meta"

    config = attach_ump_risk_chain(
        {}, model_path=base, bars_map={"AAA": _bars([10.0, 10.5, 11.0])}
    )

    assert config["ump"]["kind"] == "committee"
    assert config["ump"]["parts"] == ["edges", "meta"]
    assert len(config["risk_chain"]) == 1


class _OosReport:
    """登记表测试用的轻量样本外报告桩。"""

    def __init__(self, *, improved=True, pnl_delta=12.5, precision=1.0):
        self.improved = improved
        self.train_size = 80
        self.test_size = 20
        self.out_of_sample = {"pnl_delta": pnl_delta, "block_precision": precision}


def test_list_ump_models_annotates_registry_verdict(tmp_path, monkeypatch):
    """未登记 → proven 为 None（未知）；登记后带出认证结论与样本外指标。"""
    from quant.ump import registry as ump_registry

    model_path = _dump_main_model(tmp_path / "solo.json")
    registry_path = tmp_path / "registry.json"
    monkeypatch.setattr(ump_registry, "default_registry_path", lambda: registry_path)

    before = next(m for m in list_ump_models(tmp_path) if m["name"] == "solo")
    assert before["registered"] is False and before["proven"] is None

    registry = ump_registry.UmpModelRegistry()
    registry.register(ump_registry.build_record("solo", model_path, _OosReport()))
    registry.dump(registry_path)

    after = next(m for m in list_ump_models(tmp_path) if m["name"] == "solo")
    assert after["registered"] is True and after["proven"] is True
    assert after["pnl_delta"] == 12.5
    assert after["block_precision"] == 1.0
    assert after["test_size"] == 20


def test_list_ump_models_matches_registry_by_path(tmp_path, monkeypatch):
    """登记名与磁盘文件名不同时，仍按产物路径匹配出认证结论。"""
    from quant.ump import registry as ump_registry

    model_path = _dump_main_model(tmp_path / "solo.json")
    registry_path = tmp_path / "registry.json"
    monkeypatch.setattr(ump_registry, "default_registry_path", lambda: registry_path)
    registry = ump_registry.UmpModelRegistry()
    registry.register(
        ump_registry.build_record("renamed", model_path, _OosReport(pnl_delta=3.0))
    )
    registry.dump(registry_path)

    entry = next(m for m in list_ump_models(tmp_path) if m["name"] == "solo")

    assert entry["registered"] is True and entry["proven"] is True
    assert entry["pnl_delta"] == 3.0


def test_list_ump_models_tolerates_broken_registry(tmp_path, monkeypatch):
    """登记表损坏时只是不带结论，模型列表照常返回。"""
    from quant.ump import registry as ump_registry

    _dump_main_model(tmp_path / "solo.json")
    registry_path = tmp_path / "registry.json"
    registry_path.write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(ump_registry, "default_registry_path", lambda: registry_path)

    entry = next(m for m in list_ump_models(tmp_path) if m["name"] == "solo")

    assert entry["registered"] is False and entry["proven"] is None


# ── 裁判影响：拦前 vs 拦后 ────────────────────────────────────────────────


def test_without_ump_strips_the_referee_plugin():
    from quant.portfolio.risk import PositionCap
    from quant.services.backtest_service_execution import BacktestExecutionMixin
    from quant.ump.plugin import UmpRiskPlugin

    cap = PositionCap(max_qty=1_000)
    config = {
        "targets": {},
        "risk_chain": [cap, UmpRiskPlugin(None, {})],
        "ump": {"model_path": "x"},
    }

    plain = BacktestExecutionMixin._without_ump(config)

    assert plain["risk_chain"] == [cap]
    assert "ump" not in plain
    # 原配置不被就地修改
    assert "ump" in config and len(config["risk_chain"]) == 2


def test_without_ump_returns_none_without_a_referee():
    from quant.portfolio.risk import PositionCap
    from quant.services.backtest_service_execution import BacktestExecutionMixin

    assert (
        BacktestExecutionMixin._without_ump({"risk_chain": [PositionCap(max_qty=1)]})
        is None
    )
    assert BacktestExecutionMixin._without_ump({}) is None


def test_without_ump_drops_the_key_when_the_referee_was_the_only_plugin():
    """引擎把空风控链判为非法，所以裁判是唯一插件时必须整键摘掉。"""
    from quant.services.backtest_service_execution import BacktestExecutionMixin
    from quant.ump.plugin import UmpRiskPlugin

    config = {
        "targets": {},
        "risk_chain": [UmpRiskPlugin(None, {})],
        "ump": {"model_path": "x"},
    }

    plain = BacktestExecutionMixin._without_ump(config)

    assert "risk_chain" not in plain
    assert "ump" not in plain


def test_plain_baseline_config_is_accepted_by_the_real_engine(tmp_path):
    """真实引擎口径：空 risk_chain 非法，摘掉整键后的对照配置才跑得起来。"""
    from quant.context import BacktestContext
    from quant.exceptions import ConfigurationError
    from quant.lineage import RunLineage
    from quant.policies import CostPolicy, ExecutionPolicy
    from quant.portfolio.engine import PortfolioEngine
    from quant.services.backtest_service_execution import BacktestExecutionMixin
    from quant.ump.integration import load_ump_model
    from quant.ump.plugin import UmpRiskPlugin

    bars = _bars([10.0, 10.0, 10.0, 10.0])
    model = load_ump_model(_dump_main_model(tmp_path / "main.json"))
    context = BacktestContext(
        run_id="r",
        strategy_id="st",
        strategy_version="1",
        snapshot_id="s",
        universe_id="u",
        universe_version="1",
        calendar_id="CN_A",
        timezone="Asia/Shanghai",
        start_date=bars[0]["date"],
        end_date=bars[-1]["date"],
        execution_policy=ExecutionPolicy(timing="same_close", max_wait_bars=5),
        cost_policy=CostPolicy(
            fee_rate=0.0, slippage_rate=0.0, max_order_value_pct=1.0
        ),
        random_seed=0,
        simulation_time=bars[0]["date"] + "T15:00:00",
        data={"bars": {"sh600000": bars}},
        lineage=RunLineage(run_id="r", created_at=bars[0]["date"] + "T00:00:00"),
    )
    config = {
        "targets": {"sh600000": [0, 100, 100, 0]},
        "cash": 100_000.0,
        "max_position_pct": 1.0,
        "risk_chain": [UmpRiskPlugin(model, {})],
        "ump": {"model_path": "x"},
    }

    with pytest.raises(ConfigurationError):
        PortfolioEngine().run(
            context=context, strategy_config={**config, "risk_chain": []}
        )

    result = PortfolioEngine().run(
        context=context, strategy_config=BacktestExecutionMixin._without_ump(config)
    )

    assert len(result.trades) == 2


class _StubPerf:
    @staticmethod
    def compute(nav, _bench):
        values = [float(row["value"]) for row in nav] or [1.0]
        return {"total_return": (values[-1] / values[0] - 1.0) * 100.0, "sharpe": 1.5}


class _StubApp:
    RUNS_D = "runs"
    PerformanceEngine = _StubPerf()

    def __init__(self):
        self.saved = None

    def _perf_to_dict(self, metrics):
        return dict(metrics)

    def build_known_biases(self, **_kwargs):
        return {}

    def log_event(self, **_kwargs):
        return None

    def _js(self, _path, payload):
        self.saved = payload

    def _jd(self, path, default=None):
        import json
        from pathlib import Path

        path_obj = Path(path)
        if not path_obj.exists():
            return default
        try:
            return json.loads(path_obj.read_text(encoding="utf-8"))
        except Exception:
            return default


class _StubResult:
    engine_version = "portfolio-v1"

    def __init__(self, values, *, rejected=()):
        self.nav = [
            {"date": f"2026-09-{10 + i:02d}", "value": v} for i, v in enumerate(values)
        ]
        self.trades = []
        self.cancelled = []
        self.metrics = {"rejected": list(rejected)}


def _stub_prepared(bars):
    return {
        "port": {"ump": {"model_path": "x"}},
        "cash0": 100_000.0,
        "max_position_pct": 1.0,
        "fee": 0.0,
        "slip": 0.0,
        "data_source": "synthetic",
        "codes": ["sh600000"],
        "start": bars[0]["date"],
        "end": bars[-1]["date"],
        "bars_map": {"sh600000": bars},
        "fetch_fn": lambda *_args, **_kwargs: None,
    }


_STUB_CONTEXT = SimpleNamespace(execution_policy=SimpleNamespace(timing="next_open"))


def test_finalize_records_ump_impact_against_the_plain_baseline(tmp_path, monkeypatch):
    from quant.services.backtest_service_execution import BacktestExecutionMixin
    from quant.ump import registry as ump_registry

    monkeypatch.setattr(
        ump_registry, "default_registry_path", lambda: tmp_path / "registry.json"
    )

    bars = _bars([10.0, 10.5, 11.0])
    service = object.__new__(BacktestExecutionMixin)
    result = _StubResult(
        [1.0, 1.05, 1.10],
        rejected=[
            {
                "security_id": "sh600000",
                "plugin": "ump_main",
                "reason": "edge:vol",
                "date": bars[1]["date"],
            }
        ],
    )

    record = service._finalize_portfolio_run(
        _StubApp(),
        {},
        "run-1",
        _stub_prepared(bars),
        _STUB_CONTEXT,
        result,
        ump_baseline=_StubResult([1.0, 1.02, 1.03]),
    )

    impact = record["ump_impact"]
    assert impact["blocked"] == 1
    assert impact["with"]["total_return"] == pytest.approx(10.0)
    assert impact["without"]["total_return"] == pytest.approx(3.0)
    assert [row["value"] for row in impact["without_nav"]] == [1.0, 1.02, 1.03]
    assert len(record["ump_rejected"]) == 1
    assert record["ump_enabled"] is True
    # 未登记的模型也要留下身份卡（registered=False），报告据此提示「没有上线凭据」
    assert record["ump_model"] == {
        "registered": False,
        "path": "x",
        "artifact_digest": None,
    }


def test_finalize_without_baseline_leaves_impact_empty():
    from quant.services.backtest_service_execution import BacktestExecutionMixin

    bars = _bars([10.0, 10.5, 11.0])
    service = object.__new__(BacktestExecutionMixin)

    record = service._finalize_portfolio_run(
        _StubApp(),
        {},
        "run-2",
        _stub_prepared(bars),
        _STUB_CONTEXT,
        _StubResult([1.0, 1.05, 1.10]),
    )

    assert record["ump_impact"] is None


def test_frontend_has_ump_impact_panel():
    view = (ROOT / "deploy" / "frontend" / "views" / "app.html").read_text(
        encoding="utf-8"
    )
    frontend = (ROOT / "deploy" / "frontend" / "js" / "backtest.js").read_text(
        encoding="utf-8"
    )

    assert "bt-ump-panel" in view
    assert "bt-ump-impact" in view
    assert "renderUmpImpact" in frontend
    assert "r.ump_impact" in frontend


def test_frontend_chart_uses_the_bench_key_and_draws_the_counterfactual():
    """记录字段是 ``bench``（旧代码只认 benchmark/bench_nav → 基准线一直是空的）。"""
    frontend = (ROOT / "deploy" / "frontend" / "js" / "backtest.js").read_text(
        encoding="utf-8"
    )

    assert "r.benchmark||r.bench||r.bench_nav" in frontend
    assert "without_nav" in frontend
    assert "不挂裁判" in frontend
