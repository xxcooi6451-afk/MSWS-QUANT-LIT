"""Contracts for the factor DSL / template engine mining integration."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.factors.mining.dsl.parser import (
    compile_expression,
    evaluate_expression,
    parse_expression,
)
from quant.factors.mining.dsl.templates.engine import (
    FactorTemplate,
    TemplateBuilder,
    get_default_registry,
    reset_default_registry,
)
from quant.factors.mining.operators import OperatorSpec, get_operator
from quant.services.factor_mining import (
    build_dsl_candidates,
    mine_generated_factors,
    mine_generated_factors_async,
)


def _panel(n_days: int = 180, n_symbols: int = 8, seed: int = 2026):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="B")
    symbols = [f"stock_{i}" for i in range(n_symbols)]
    drifts = np.linspace(0.0005, 0.0035, n_symbols)
    close_data, volume_data = {}, {}
    for symbol, drift in zip(symbols, drifts, strict=False):
        returns = rng.normal(drift, 0.0015, n_days)
        close_data[symbol] = 100.0 * np.cumprod(1.0 + returns)
        volume_data[symbol] = rng.integers(1_000_000, 5_000_000, n_days)
    close = pd.DataFrame(close_data, index=dates)
    volume = pd.DataFrame(volume_data, index=dates)
    return {"close": close, "volume": volume}, close.pct_change(5).shift(-5)


@pytest.mark.parametrize("literal", ["1e-9", "2.5E-3", "1e5", "0.5"])
def test_lexer_accepts_scientific_notation(literal):
    program = parse_expression(literal)
    assert program.statements


@pytest.mark.parametrize(
    "func",
    ["ts_mean", "ts_std", "ts_min", "ts_max", "ts_median", "ts_rank", "ts_zscore"],
)
def test_rolling_unary_functions_evaluate(func):
    dates = pd.date_range("2024-01-01", periods=40, freq="B")
    panel = {"close": pd.DataFrame({"A": np.arange(40, dtype=float) + 1.0}, index=dates)}
    result = evaluate_expression(f"{func}(close, 5)", panel)
    assert result.shape == (40, 1)
    assert float(result.iloc[-1, 0]) == float(result.iloc[-1, 0])  # not NaN


def test_builtin_templates_all_compile():
    reset_default_registry()
    registry = get_default_registry()
    templates = registry.list_templates()
    assert templates
    for template in templates:
        op = template.compile(template.get_default_params())
        assert isinstance(op, OperatorSpec)
        assert op.family == "template"
        assert op.panel_apply is not None
        assert op.metadata.get("rendered_expression")


def test_template_builder_compiles_to_panel_operator():
    reset_default_registry()
    template = (
        TemplateBuilder("test_rank")
        .expression("ts_rank(close, {{window}})")
        .param("window", "int", 20, "window", min_value=5, max_value=120)
        .category("technical")
        .build()
    )
    op = template.compile({"window": 30})
    assert op.name.endswith("30")
    assert op.metadata["rendered_expression"] == "ts_rank(close, 30)"

    panel, _ = _panel()
    out = op.apply(panel["close"], None)
    assert isinstance(out, pd.DataFrame)
    assert out.shape == panel["close"].shape


def test_template_rejects_invalid_parameter_definition_type():
    with pytest.raises(TypeError, match="Parameter window"):
        FactorTemplate(name="invalid", parameters={"window": 20})


def test_build_dsl_candidates_returns_usable_operators():
    panel, _ = _panel()
    candidates = build_dsl_candidates(
        ["ts_rank(close, 20)", "ts_returns(close, 10)"],
        panel=panel,
    )
    assert [c.family for c in candidates] == ["dsl", "dsl"]
    for op in candidates:
        assert op.panel_apply is not None
        assert op.metadata["rendered_expression"]
        result = op.apply(panel["close"], None)
        assert result.shape == panel["close"].shape


def test_invalid_dsl_expression_is_skipped():
    panel, _ = _panel()
    candidates = build_dsl_candidates(
        ["this is not valid ((", "ts_rank(close, 20)"],
        panel=panel,
    )
    assert len(candidates) == 1


def test_operator_spec_supports_panel_apply_dispatch():
    dates = pd.date_range("2024-01-01", periods=10, freq="B")
    wide = pd.DataFrame({"A": np.arange(10, dtype=float)}, index=dates)

    def panel_fn(close, volume=None):
        return close * 2.0

    op = OperatorSpec(
        name="doubler",
        family="dsl",
        panel_apply=panel_fn,
        metadata={"rendered_expression": "close * 2"},
    )
    out = op.apply(wide, None)
    assert out.equals(wide * 2.0)


def test_builtin_operator_still_works_after_extension():
    op = get_operator("momentum")
    dates = pd.date_range("2024-01-01", periods=60, freq="B")
    series = pd.Series(np.linspace(1.0, 2.0, 60), index=dates)
    expected = series / series.shift(20) - 1.0
    assert np.allclose(
        op.apply(series, None).dropna().to_numpy(),
        expected.dropna().to_numpy(),
    )


def test_mine_generated_factors_surfaces_dsl_candidates():
    panel, forward_returns = _panel()
    result = mine_generated_factors(
        panel,
        forward_returns,
        max_factors=5,
        min_icir=0.05,
        max_pair_corr=1.0,
        window_step=20,
        dsl_expressions=["ts_rank(close, 20)", "ts_returns(close, 10)"],
        root=None,
    )
    assert result["ok"] is True
    assert result["candidates_evaluated"] > 0
    names = [item["name"] for item in result["evaluated"]]
    assert any(name.startswith("dsl_") for name in names)
    dsl_entry = next(item for item in result["evaluated"] if item["name"].startswith("dsl_"))
    assert dsl_entry["formula"].startswith("ts_")


def test_compile_expression_callable_round_trip():
    dates = pd.date_range("2024-01-01", periods=30, freq="B")
    panel = {"close": pd.DataFrame({"A": np.arange(30, dtype=float) + 1.0}, index=dates)}
    fn = compile_expression("ts_returns(close, 5)")
    out = fn(panel)
    assert out.shape == (30, 1)


def test_mine_generated_factors_can_include_templates():
    reset_default_registry()
    panel, forward_returns = _panel()
    result = mine_generated_factors(
        panel,
        forward_returns,
        max_factors=5,
        min_icir=0.05,
        max_pair_corr=1.0,
        window_step=20,
        include_templates=True,
        template_limit=2,
        root=None,
    )
    assert result["ok"] is True
    template_entries = [
        item for item in result["evaluated"] if item["name"].startswith("mean_reversion_")
    ]
    assert template_entries
    assert template_entries[0]["formula"]


@pytest.mark.parametrize("bad_limit", [0, 11, "x"])
def test_template_limit_is_bounded(bad_limit):
    from quant.common.errors import ConfigurationError

    panel, forward_returns = _panel(n_days=60)
    with pytest.raises((ConfigurationError, ValueError)):
        mine_generated_factors(
            panel,
            forward_returns,
            include_templates=True,
            template_limit=bad_limit,
            root=None,
        )


def test_async_mining_accepts_dsl_and_template_switches():
    from quant.services.factor_mining import MiningTaskManager

    panel, forward_returns = _panel(n_days=90)
    manager = MiningTaskManager()
    task_id = mine_generated_factors_async(
        panel=panel,
        forward_returns=forward_returns,
        max_factors=3,
        min_icir=0.05,
        max_pair_corr=1.0,
        window_step=20,
        dsl_expressions=["ts_rank(close, 20)"],
        include_templates=True,
        template_limit=1,
        root=None,
        task_manager=manager,
    )
    assert task_id
    tasks = manager.list_tasks()
    assert tasks and tasks[-1].input_params["include_templates"] is True
    assert tasks[-1].input_params["dsl_expressions"] == ["ts_rank(close, 20)"]


def test_mining_request_accepts_dsl_and_template_flags():
    from deploy.http_post_routes import PostRouteMixin

    validated = PostRouteMixin._validate_factor_mining_request(
        {
            "symbols": ["600519", "000001", "300750"],
            "dsl_expressions": [" ts_rank(close, 20) ", "ts_returns(close, 10)"],
            "include_templates": True,
            "template_limit": 4,
        }
    )
    assert validated["dsl_expressions"] == [
        "ts_rank(close, 20)",
        "ts_returns(close, 10)",
    ]
    assert validated["include_templates"] is True
    assert validated["template_limit"] == 4


def test_mining_request_rejects_unbounded_dsl_expressions():
    from deploy.http_post_routes import PostRouteMixin

    with pytest.raises(ValueError):
        PostRouteMixin._validate_factor_mining_request(
            {
                "symbols": ["600519", "000001", "300750"],
                "dsl_expressions": ["x" * 501],
            }
        )

    with pytest.raises(ValueError):
        PostRouteMixin._validate_factor_mining_request(
            {
                "symbols": ["600519", "000001", "300750"],
                "dsl_expressions": ["ts_rank(close, 20)"] * 21,
            }
        )


def test_mining_request_defaults_have_no_dsl_or_templates():
    from deploy.http_post_routes import PostRouteMixin

    validated = PostRouteMixin._validate_factor_mining_request(
        {"symbols": ["600519", "000001", "300750"]}
    )
    assert validated["dsl_expressions"] == []
    assert validated["include_templates"] is False
    assert validated["template_limit"] == 3


def test_deploy_routes_share_one_default_task_manager():
    """提交端与查询端必须复用同一 MiningTaskManager，否则状态查询恒 404。"""
    from deploy import http_factor_post_routes, http_factor_routes
    from quant.services.factor_mining import get_default_task_manager

    assert http_factor_post_routes.get_default_task_manager is get_default_task_manager
    assert http_factor_routes.get_default_task_manager is get_default_task_manager
    assert (
        http_factor_post_routes.get_default_task_manager()
        is http_factor_routes.get_default_task_manager()
    )


def test_async_mining_without_manager_uses_shared_default(monkeypatch):
    import time

    from quant.services import factor_mining

    monkeypatch.setattr(
        factor_mining,
        "mine_generated_factors",
        lambda **kwargs: {"saved_count": 0, "candidates_evaluated": 0},
    )
    panel, forward_returns = _panel(n_days=30)
    task_id = factor_mining.mine_generated_factors_async(
        panel=panel,
        forward_returns=forward_returns,
        max_factors=1,
        window_step=20,
    )
    assert task_id

    manager = factor_mining.get_default_task_manager()
    assert manager.get_task(task_id) is not None
    for _ in range(60):
        task = manager.get_task(task_id)
        if task is not None and task.status in ("completed", "failed"):
            break
        time.sleep(0.05)
    final = manager.get_task(task_id)
    assert final is not None and final.status == "completed"


def test_async_mining_http_roundtrip_status_is_queryable(monkeypatch):
    """POST 提交后，GET 状态接口必须能查到同一任务（共享管理器 + 端到端链路）。"""
    import time
    from urllib.parse import urlparse

    from deploy import http_factor_routes
    from deploy.http_factor_post_routes import FactorPostRouteMixin
    from quant.services import factor_mining

    monkeypatch.setattr(
        factor_mining,
        "mine_generated_factors",
        lambda **kwargs: {"saved_count": 0, "candidates_evaluated": 0},
    )

    posted = []

    class PostHandler(FactorPostRouteMixin):
        def _json(self, obj, code=200):
            posted.append((obj, code))

        def _err(self, code, msg):
            posted.append((msg, code))

    panel, forward_returns = _panel(n_days=60)
    mining_request = {
        "max_factors": 1,
        "min_icir": 0.05,
        "max_pair_corr": 1.0,
        "window_step": 20,
    }
    PostHandler().mine_factors_async({}, mining_request, panel, forward_returns)
    payload, submit_code = posted[0]
    assert submit_code == 200
    task_id = payload.get("task_id")
    assert task_id

    fetched = []

    class GetHandler(http_factor_routes.FactorRouteMixin):
        def _json(self, obj, code=200):
            fetched.append((obj, code))

        def _err(self, code, msg):
            fetched.append((msg, code))

    for _ in range(60):
        GetHandler()._handle_factor_mine_status(
            urlparse(f"/api/factors/mine/status?id={task_id}")
        )
        body, status_code = fetched[-1]
        if status_code == 200 and body.get("status") in ("completed", "failed"):
            break
        time.sleep(0.05)

    body, status_code = fetched[-1]
    assert status_code == 200, body
    assert body["status"] == "completed"


def test_template_candidates_do_not_duplicate_base_factors():
    """模板候选与内置生成器重名时必须消重，且模板仍要带来新增变体。"""
    from quant.factors.mining.dsl.templates.engine import build_template_candidates
    from quant.services.factor_mining import (
        _dedupe_candidates,
        build_candidate_operators,
    )

    base = build_candidate_operators(window_step=20)
    template = build_template_candidates(
        get_default_registry(), max_per_template=10
    )
    base_names = {spec.name for spec in base}
    template_names = {spec.name for spec in template}

    merged = _dedupe_candidates(list(base) + list(template))
    merged_names = [spec.name for spec in merged]

    assert len(merged_names) == len(set(merged_names))
    assert template_names - base_names, "模板应带来新增因子变体"
    assert len(merged_names) < len(base) + len(template)


def test_mine_generated_factors_dedupes_evaluated_names(monkeypatch):
    from quant.services import factor_mining

    # 本用例只验证候选消重，不落盘（避免写入默认因子目录）。
    monkeypatch.setattr(
        factor_mining, "_save_selected_factors", lambda *args, **kwargs: ([], {})
    )
    panel, forward_returns = _panel(n_days=120)
    result = factor_mining.mine_generated_factors(
        panel,
        forward_returns,
        max_factors=3,
        min_icir=0.05,
        max_pair_corr=1.0,
        window_step=20,
        dsl_expressions=["ts_rank(close, 20)"],
        include_templates=True,
        template_limit=10,
    )
    ids = [item["id"] for item in result["evaluated"]]
    assert len(ids) == len(set(ids))
    # DSL 与模板候选确实进入了评估集合
    assert any(str(i).endswith("dsl_0") for i in ids)
