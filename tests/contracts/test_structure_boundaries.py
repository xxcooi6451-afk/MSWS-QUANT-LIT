"""Round 11 结构边界契约：巨型入口必须按功能路由/阶段拆分。"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP_SERVER = ROOT / "deploy" / "app_server.py"
UPDATE_SECTORS = ROOT / "home" / "update_sectors.py"
HTTP_METADATA = ROOT / "deploy" / "http_metadata.py"
HTTP_CORE = ROOT / "deploy" / "http_core.py"
HTTP_GET_ROUTES = ROOT / "deploy" / "http_get_routes.py"
HTTP_POST_ROUTES = ROOT / "deploy" / "http_post_routes.py"
HTTP_CHAT_ROUTES = ROOT / "deploy" / "http_chat_routes.py"
BACKTEST_SERVICE = ROOT / "quant" / "services" / "backtest_service.py"
BACKTEST_SERVICE_LAYERS = {
    "config": ROOT / "quant" / "services" / "backtest_service_config.py",
    "execution": ROOT / "quant" / "services" / "backtest_service_execution.py",
    "storage": ROOT / "quant" / "services" / "backtest_service_storage.py",
    "attribution": ROOT / "quant" / "services" / "backtest_service_attribution.py",
    "reporting": ROOT / "quant" / "services" / "backtest_service_reporting.py",
}
WALK_FORWARD = ROOT / "quant" / "backtest" / "walk_forward.py"
WALK_FORWARD_LAYERS = {
    "types": ROOT / "quant" / "backtest" / "walk_forward_types.py",
    "search": ROOT / "quant" / "backtest" / "walk_forward_search.py",
    "execution": ROOT / "quant" / "backtest" / "walk_forward_execution.py",
    "metrics": ROOT / "quant" / "backtest" / "walk_forward_metrics.py",
    "utils": ROOT / "quant" / "backtest" / "walk_forward_utils.py",
}
REPORT = ROOT / "quant" / "backtest" / "report.py"
REPORT_LAYERS = {
    "common": ROOT / "quant" / "backtest" / "report_common.py",
    "html": ROOT / "quant" / "backtest" / "report_html.py",
    "markdown": ROOT / "quant" / "backtest" / "report_markdown.py",
    "pdf": ROOT / "quant" / "backtest" / "report_pdf.py",
    "backtest": ROOT / "quant" / "backtest" / "report_backtest.py",
    "cli": ROOT / "quant" / "backtest" / "report_cli.py",
}
PORTFOLIO_ENGINE = ROOT / "quant" / "portfolio" / "engine.py"
PORTFOLIO_ENGINE_LAYERS = {
    "types": ROOT / "quant" / "portfolio" / "engine_types.py",
    "config": ROOT / "quant" / "portfolio" / "engine_config.py",
    "execution": ROOT / "quant" / "portfolio" / "engine_execution.py",
    "summary": ROOT / "quant" / "portfolio" / "engine_summary.py",
}


def _functions(path: Path) -> dict[str, tuple[int, int]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    functions: dict[str, tuple[int, int]] = {}

    def visit(node: ast.AST, prefix: str = "") -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = prefix + child.name
                functions[name] = (child.lineno, child.end_lineno or child.lineno)
            child_prefix = child.name + "." if isinstance(child, ast.ClassDef) else prefix
            visit(child, child_prefix)

    visit(tree)
    return functions


def test_app_server_entrypoint_is_split_into_route_layers():
    """Round 12: app_server must remain a compatibility entrypoint, not a monolith."""
    source = APP_SERVER.read_text(encoding="utf-8")
    assert len(source.splitlines()) <= 650
    required_modules = (
        HTTP_METADATA, HTTP_CORE, HTTP_GET_ROUTES, HTTP_POST_ROUTES, HTTP_CHAT_ROUTES,
    )
    for module in required_modules:
        assert module.exists(), f"missing route layer: {module}"
        assert len(module.read_text(encoding="utf-8").splitlines()) <= 900
    assert "class H(HTTPCoreMixin, GetRouteMixin, PostRouteMixin" in source
    assert "from deploy.http_get_routes import GetRouteMixin" in source
    assert "from deploy.http_post_routes import PostRouteMixin" in source


def test_app_server_do_get_is_dispatched_to_small_handlers():
    functions = _functions(APP_SERVER)
    start, end = functions["H.do_GET"]
    assert end - start + 1 <= 80, "do_GET 必须保持为小型分发器"
    expected = {
        "H._handle_static_get",
        "H._handle_catalog_get",
        "H._handle_pool_get",
        "H._handle_backtest_get",
        "H._handle_audit_get",
        "H._handle_sector_get",
        "H._handle_hotspot_get",
        "H._handle_misc_get",
    }
    assert expected <= set(functions)
    for name in expected:
        start, end = functions[name]
        assert end - start + 1 <= 80, f"{name} 超过 80 行"


def test_backtest_service_is_split_into_service_layers():
    """Round 12: service orchestration must stay separate from execution details."""
    source = BACKTEST_SERVICE.read_text(encoding="utf-8")
    assert len(source.splitlines()) <= 600
    for name, path in BACKTEST_SERVICE_LAYERS.items():
        assert path.exists(), f"missing BacktestService layer: {name}"
        assert len(path.read_text(encoding="utf-8").splitlines()) <= 700

    main_functions = _functions(BACKTEST_SERVICE)
    start, end = main_functions["BacktestService.run"]
    assert end - start + 1 <= 80, "BacktestService.run 必须保持为小型编排入口"

    execution_functions = _functions(BACKTEST_SERVICE_LAYERS["execution"])
    assert {
        "BacktestExecutionMixin.run",
        "BacktestExecutionMixin._run_portfolio",
    } <= set(execution_functions)
    storage_functions = _functions(BACKTEST_SERVICE_LAYERS["storage"])
    assert "BacktestStorageMixin._submit_to_store" in storage_functions
    attribution_functions = _functions(BACKTEST_SERVICE_LAYERS["attribution"])
    assert "BacktestAttributionMixin.run_with_attribution" in attribution_functions
    reporting_functions = _functions(BACKTEST_SERVICE_LAYERS["reporting"])
    assert {"run_walk_forward", "render_unified_dashboard"} <= set(reporting_functions)


def test_walk_forward_is_split_into_engine_layers():
    """Round 12: WF must separate search, execution, aggregation, and I/O."""
    source = WALK_FORWARD.read_text(encoding="utf-8")
    assert len(source.splitlines()) <= 600
    for name, path in WALK_FORWARD_LAYERS.items():
        assert path.exists(), f"missing walk-forward layer: {name}"
        assert len(path.read_text(encoding="utf-8").splitlines()) <= 700

    functions = _functions(WALK_FORWARD)
    start, end = functions["walk_forward"]
    assert end - start + 1 <= 80, "walk_forward 必须保持为小型编排器"

    types = _functions(WALK_FORWARD_LAYERS["types"])
    assert {"WFWindow.to_dict", "WFResult.to_dict"} <= set(types)
    search = _functions(WALK_FORWARD_LAYERS["search"])
    assert {"search_best_params", "search_best_factors", "_direct_factor_search"} <= set(search)
    execution = _functions(WALK_FORWARD_LAYERS["execution"])
    assert {"_run_single_backtest", "_metrics_from_nav", "_execute_folds"} <= set(execution)
    metrics = _functions(WALK_FORWARD_LAYERS["metrics"])
    assert {"_stitch_oos_equity", "_aggregate_folds", "deflated_sharpe_score"} <= set(metrics)
    utils = _functions(WALK_FORWARD_LAYERS["utils"])
    assert {"_persist", "_sim_result_to_dict", "_sim_analysis_to_dict"} <= set(utils)


def test_report_is_split_into_rendering_layers():
    """Round 12: report must separate safety, data, rendering, export, and CLI."""
    source = REPORT.read_text(encoding="utf-8")
    assert len(source.splitlines()) <= 600
    for name, path in REPORT_LAYERS.items():
        assert path.exists(), f"missing report layer: {name}"
        assert len(path.read_text(encoding="utf-8").splitlines()) <= 700

    functions_by_layer = {name: _functions(path) for name, path in REPORT_LAYERS.items()}
    expected = {
        "common": {"_safe_text", "_safe_html", "_safe_path", "_result_to_dict", "_extract_chart_data"},
        "html": {"generate_html", "_build_meta", "_build_summary_cards", "_build_sector_table"},
        "markdown": {"generate_markdown"},
        "pdf": {"generate_pdf", "_reportlab_pdf"},
        "backtest": {"generate_backtest_html", "generate_backtest_markdown", "_build_single_symbol_report"},
        "cli": {"_validate_run_id", "main"},
    }
    for layer, required_functions in expected.items():
        assert required_functions <= set(functions_by_layer[layer]), f"missing {layer} functions"
        for function_name in required_functions:
            start, end = functions_by_layer[layer][function_name]
            assert end - start + 1 <= 80, f"{layer}.{function_name} exceeds 80 lines"

    import quant.backtest.report as report
    assert {
        "generate_html", "generate_markdown", "generate_pdf",
        "generate_backtest_html", "generate_backtest_markdown",
        "_safe_text", "_safe_html", "_safe_path", "_validate_run_id",
        "_result_to_dict", "_extract_chart_data", "_running_product",
    } <= set(dir(report))

def _function_complexity(path: Path, qualified_name: str) -> int:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    node = next(
        child
        for child in ast.walk(tree)
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
        and (child.name == qualified_name or qualified_name.endswith("." + child.name))
    )
    complexity = 1
    for child in ast.walk(node):
        if isinstance(child, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.IfExp)):
            complexity += 1
        elif isinstance(child, ast.BoolOp):
            complexity += max(len(child.values) - 1, 1)
        elif isinstance(child, (ast.ListComp, ast.SetComp, ast.DictComp)):
            complexity += 1
    return complexity


def test_portfolio_engine_run_is_split_into_pipeline_layers():
    """Round 12: portfolio execution separates setup, matching, and summary."""
    source = PORTFOLIO_ENGINE.read_text(encoding="utf-8")
    assert len(source.splitlines()) <= 600
    for name, path in PORTFOLIO_ENGINE_LAYERS.items():
        assert path.exists(), f"missing portfolio-engine layer: {name}"
        assert len(path.read_text(encoding="utf-8").splitlines()) <= 700

    functions = _functions(PORTFOLIO_ENGINE)
    start, end = functions["PortfolioEngine.run"]
    assert end - start + 1 <= 80, "PortfolioEngine.run 必须保持为小型编排器"
    assert _function_complexity(PORTFOLIO_ENGINE, "PortfolioEngine.run") <= 15

    config_functions = _functions(PORTFOLIO_ENGINE_LAYERS["config"])
    assert {
        "build_execution_setup", "validate_targets", "validate_cash_and_policies"
    } <= set(config_functions)
    execution_functions = _functions(PORTFOLIO_ENGINE_LAYERS["execution"])
    assert {
        "PortfolioExecution.execute",
        "PortfolioExecution._process_bar",
        "PortfolioExecution._apply_fill",
        "PortfolioExecution._create_intent",
    } <= set(execution_functions)
    summary_functions = _functions(PORTFOLIO_ENGINE_LAYERS["summary"])
    assert {"append_nav", "build_metrics", "build_result"} <= set(summary_functions)

    import quant.portfolio.engine as portfolio_engine
    assert hasattr(portfolio_engine, "PortfolioResult")

def test_update_sectors_main_is_split_into_pipeline_stages():
    functions = _functions(UPDATE_SECTORS)
    start, end = functions["main"]
    assert end - start + 1 <= 80, "main 必须保持为小型流水线编排器"
    expected = {
        "_initial_status",
        "_fetch_sector_inputs",
        "_resolve_volume_maps",
        "_normalize_sector_items",
        "_persist_l3_outputs",
    }
    assert expected <= set(functions)
    for name in expected:
        start, end = functions[name]
        assert end - start + 1 <= 80, f"{name} 超过 80 行"
