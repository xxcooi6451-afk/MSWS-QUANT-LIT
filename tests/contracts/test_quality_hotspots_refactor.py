from pathlib import Path

from tools.code_quality_gate import scan_file

ROOT = Path(__file__).resolve().parents[2]


def test_hotspot_scores_is_decomposed():
    findings = scan_file(ROOT / "deploy" / "app_server.py", root=ROOT)
    assert not any(
        finding.qualified_name == "_hotspot_scores" for finding in findings
    )
def test_pool_service_optimize_is_decomposed():
    findings = scan_file(ROOT / "quant" / "pool" / "service.py", root=ROOT)
    assert not any(f.qualified_name == "PoolService.optimize" for f in findings)


def test_strategy_parser_parse_rule_is_decomposed():
    findings = scan_file(ROOT / "quant" / "backtest" / "strategy_parser.py", root=ROOT)
    assert not any(f.qualified_name == "StrategyParser.parse_rule" for f in findings)


def test_ols_regression_fit_is_decomposed():
    findings = scan_file(ROOT / "quant" / "backtest" / "regression.py", root=ROOT)
    assert not any(f.qualified_name == "OLSRegression.fit" for f in findings)


def test_hotspot_html_renderer_is_decomposed():
    findings = scan_file(ROOT / "quant" / "sector" / "n_pattern_analyzer.py", root=ROOT)
    assert not any(f.qualified_name == "render_hotspot_html" for f in findings)

def test_data_consistency_analyzer_is_decomposed():
    findings = scan_file(ROOT / "deploy" / "data_consistency.py", root=ROOT)
    assert not any(
        finding.qualified_name == "analyze_case" for finding in findings
    )

def test_sector_rankings_is_decomposed():
    findings = scan_file(ROOT / "quant" / "sector" / "n_pattern_analyzer.py", root=ROOT)
    assert not any(
        finding.qualified_name == "analyze_sector_rankings" for finding in findings
    )

def test_two_leg_n_pattern_detector_is_decomposed():
    findings = scan_file(ROOT / "quant" / "sector" / "n_pattern_analyzer.py", root=ROOT)
    assert not any(
        finding.qualified_name == "detect_two_leg_n_pattern" for finding in findings
    )

def test_sector_radar_api_is_decomposed():
    findings = scan_file(ROOT / "deploy" / "sector_radar.py", root=ROOT)
    assert not any(
        finding.qualified_name == "get_sector_radar" for finding in findings
    )

def test_chat_archive_api_is_decomposed():
    findings = scan_file(ROOT / "deploy" / "http_post_routes.py", root=ROOT)
    assert not any(
        finding.qualified_name == "PostRouteMixin.chat_archive" for finding in findings
    )

def test_pools_api_is_decomposed():
    findings = scan_file(ROOT / "deploy" / "http_post_routes.py", root=ROOT)
    assert not any(
        finding.qualified_name == "PostRouteMixin.pools_api" for finding in findings
    )


def test_chat_route_is_decomposed():
    findings = scan_file(ROOT / "deploy" / "http_post_routes.py", root=ROOT)
    assert not any(
        finding.qualified_name == "PostRouteMixin.chat" for finding in findings
    )

def test_post_route_do_post_is_decomposed():
    findings = scan_file(ROOT / "deploy" / "http_post_routes.py", root=ROOT)
    assert not any(
        finding.qualified_name == "PostRouteMixin.do_POST" for finding in findings
    )
def test_merge_daily_main_is_decomposed():
    findings = scan_file(ROOT / "home" / "merge_daily.py", root=ROOT)
    assert not any(f.qualified_name == "main" for f in findings)


def test_provider_registry_fetch_is_decomposed():
    findings = scan_file(ROOT / "quant" / "data" / "registry.py", root=ROOT)
    assert not any(
        finding.qualified_name == "ProviderRegistry.fetch" for finding in findings
    )


def test_zoo_screener_segment_attribution_is_decomposed():
    findings = scan_file(ROOT / "quant" / "factors" / "zoo_screener.py", root=ROOT)
    assert not any(
        finding.qualified_name == "segment_attribution" for finding in findings
    )


def test_backfill_history_rebuild_csv_is_decomposed():
    findings = scan_file(ROOT / "home" / "backfill_history.py", root=ROOT)
    assert not any(
        finding.qualified_name == "rebuild_csv" for finding in findings
    )


def test_backfill_history_fetch_kline_ths_is_decomposed():
    findings = scan_file(ROOT / "home" / "backfill_history.py", root=ROOT)
    assert not any(
        finding.qualified_name == "fetch_kline_ths" for finding in findings
    )


def test_local_download_crosscheck_is_decomposed():
    findings = scan_file(ROOT / "quant" / "data" / "local_download.py", root=ROOT)
    assert not any(finding.qualified_name == "_crosscheck" for finding in findings)


def test_multi_factor_attribution_compute_is_decomposed():
    findings = scan_file(
        ROOT / "quant" / "backtest" / "multi_factor_attribution.py", root=ROOT
    )
    assert not any(
        finding.qualified_name == "MultiFactorAttributionEngine.compute"
        for finding in findings
    )


def test_attribution_compute_brinson_is_decomposed():
    findings = scan_file(ROOT / "quant" / "backtest" / "attribution.py", root=ROOT)
    assert not any(
        finding.qualified_name == "AttributionEngine.compute_brinson"
        for finding in findings
    )


def test_zoo_screener_holding_segments_is_decomposed():
    findings = scan_file(ROOT / "quant" / "factors" / "zoo_screener.py", root=ROOT)
    assert not any(
        finding.qualified_name == "_holding_segments" for finding in findings
    )


def test_factor_mining_combine_factors_is_decomposed():
    findings = scan_file(
        ROOT / "quant" / "factors" / "mining" / "search.py", root=ROOT
    )
    assert not any(
        finding.qualified_name == "combine_factors" for finding in findings
    )


def test_factor_mining_greedy_search_is_decomposed():
    findings = scan_file(
        ROOT / "quant" / "factors" / "mining" / "search.py", root=ROOT
    )
    assert not any(
        finding.qualified_name == "greedy_search" for finding in findings
    )


def test_wf_visualizer_equity_svg_is_decomposed():
    findings = scan_file(ROOT / "quant" / "backtest" / "wf_visualizer.py", root=ROOT)
    assert not any(
        finding.qualified_name == "_render_equity_svg" for finding in findings
    )


def test_local_download_download_and_verify_is_decomposed():
    findings = scan_file(ROOT / "quant" / "data" / "local_download.py", root=ROOT)
    assert not any(
        finding.qualified_name == "download_and_verify" for finding in findings
    )


def test_sector_radar_cumulative_api_is_decomposed():
    findings = scan_file(ROOT / "deploy" / "sector_radar.py", root=ROOT)
    assert not any(
        finding.qualified_name == "get_sector_radar_cumulative" for finding in findings
    )


def test_report_chart_data_extraction_is_decomposed():
    findings = scan_file(ROOT / "quant" / "backtest" / "report_common.py", root=ROOT)
    assert not any(f.qualified_name == "_extract_chart_data" for f in findings)


def test_interactive_chart_data_extraction_is_decomposed():
    findings = scan_file(ROOT / "quant" / "backtest" / "report_interactive.py", root=ROOT)
    assert not any(f.qualified_name == "_extract_interactive_data" for f in findings)


def test_cumulative_attribution_chart_is_decomposed():
    findings = scan_file(ROOT / "quant" / "backtest" / "report_charts.py", root=ROOT)
    assert not any(
        f.qualified_name == "chart_cumulative_attribution" for f in findings
    )


def test_unified_dashboard_html_builder_is_decomposed():
    findings = scan_file(
        ROOT / "quant" / "backtest" / "unified_dashboard.py", root=ROOT
    )
    assert not any(f.qualified_name == "_build_html" for f in findings)


def test_unified_wf_renderer_is_decomposed():
    findings = scan_file(
        ROOT / "quant" / "backtest" / "unified_dashboard.py", root=ROOT
    )
    assert not any(
        f.qualified_name == "_render_wf_content" for f in findings
    )


def test_unified_dashboard_equity_svg_is_decomposed():
    findings = scan_file(
        ROOT / "quant" / "backtest" / "unified_dashboard.py", root=ROOT
    )
    assert not any(f.qualified_name == "_equity_svg" for f in findings)


def test_unified_mfa_renderer_is_decomposed():
    findings = scan_file(
        ROOT / "quant" / "backtest" / "unified_dashboard.py", root=ROOT
    )
    assert not any(
        f.qualified_name == "_render_mfa_content" for f in findings
    )


def test_unified_similarity_renderer_is_decomposed():
    findings = scan_file(
        ROOT / "quant" / "backtest" / "unified_dashboard.py", root=ROOT
    )
    assert not any(
        f.qualified_name == "_render_similarity_content" for f in findings
    )


def test_run_diff_is_decomposed():
    findings = scan_file(ROOT / "quant" / "backtest" / "run_diff.py", root=ROOT)
    assert not any(f.qualified_name == "diff_runs" for f in findings)


def test_portfolio_targets_allocator_is_decomposed():
    findings = scan_file(ROOT / "quant" / "portfolio" / "allocators.py", root=ROOT)
    assert not any(f.qualified_name == "build_targets" for f in findings)


def test_pool_factor_filter_is_decomposed():
    findings = scan_file(ROOT / "quant" / "pool" / "filters.py", root=ROOT)
    assert not any(f.qualified_name == "_filter_factor" for f in findings)


def test_pool_news_filter_is_decomposed():
    findings = scan_file(ROOT / "quant" / "pool" / "filters.py", root=ROOT)
    assert not any(f.qualified_name == "_filter_news" for f in findings)


def test_engine_v2_loop_is_decomposed():
    findings = scan_file(ROOT / "quant" / "engine_v2.py", root=ROOT)
    assert not any(f.qualified_name == "_loop" for f in findings)


def test_engine_v2_fill_pending_is_decomposed():
    findings = scan_file(ROOT / "quant" / "engine_v2.py", root=ROOT)
    assert not any(f.qualified_name == "_fill_pending" for f in findings)


def test_kline_similarity_find_similar_in_window_is_decomposed():
    findings = scan_file(ROOT / "quant" / "backtest" / "kline_similarity.py", root=ROOT)
    assert not any(
        finding.qualified_name == "_find_similar_in_window" for finding in findings
    )


def test_kline_similarity_analyze_wf_is_decomposed():
    findings = scan_file(ROOT / "quant" / "backtest" / "kline_similarity.py", root=ROOT)
    assert not any(
        finding.qualified_name == "analyze_wf_similarity" for finding in findings
    )


def test_kline_similarity_find_similar_is_decomposed():
    findings = scan_file(ROOT / "quant" / "backtest" / "kline_similarity.py", root=ROOT)
    assert not any(
        finding.qualified_name == "find_similar" for finding in findings
    )


def test_kline_similarity_render_dashboard_is_decomposed():
    findings = scan_file(ROOT / "quant" / "backtest" / "kline_similarity.py", root=ROOT)
    assert not any(
        finding.qualified_name == "render_similarity_dashboard" for finding in findings
    )


def test_mfa_report_html_builder_is_decomposed():
    findings = scan_file(ROOT / "quant" / "backtest" / "mfa_report.py", root=ROOT)
    assert not any(
        finding.qualified_name == "_build_html" for finding in findings
    )


def test_mfa_visualizer_chart_cumulative_is_decomposed():
    findings = scan_file(
        ROOT / "quant" / "backtest" / "mfa_visualizer.py", root=ROOT
    )
    assert not any(
        finding.qualified_name == "_chart_cumulative" for finding in findings
    )


def test_wf_report_equity_svg_is_decomposed():
    findings = scan_file(ROOT / "quant" / "backtest" / "wf_report.py", root=ROOT)
    assert not any(f.qualified_name == "_equity_svg" for f in findings)


def test_wf_visualizer_degradation_heatmap_is_decomposed():
    findings = scan_file(ROOT / "quant" / "backtest" / "wf_visualizer.py", root=ROOT)
    assert not any(
        finding.qualified_name == "_render_degradation_heatmap" for finding in findings
    )


def test_wf_visualizer_factor_icir_heatmap_is_decomposed():
    findings = scan_file(ROOT / "quant" / "backtest" / "wf_visualizer.py", root=ROOT)
    assert not any(
        finding.qualified_name == "_render_factor_icir_heatmap" for finding in findings
    )


def test_wf_visualizer_is_oos_bar_svg_is_decomposed():
    findings = scan_file(ROOT / "quant" / "backtest" / "wf_visualizer.py", root=ROOT)
    assert not any(
        finding.qualified_name == "_render_is_oos_bar_svg" for finding in findings
    )


def test_contract_adapter_fetch_is_decomposed():
    findings = scan_file(ROOT / "quant" / "data" / "contract_adapter.py", root=ROOT)
    assert not any(
        finding.qualified_name == "ContractAdapter.fetch" for finding in findings
    )


def test_akshare_provider_fetch_is_decomposed():
    findings = scan_file(
        ROOT / "quant" / "data" / "providers" / "akshare.py", root=ROOT
    )
    assert not any(
        finding.qualified_name == "AkshareProvider.fetch" for finding in findings
    )


def test_rds_provider_fetch_is_decomposed():
    findings = scan_file(
        ROOT / "quant" / "data" / "providers" / "rds.py", root=ROOT
    )
    assert not any(
        finding.qualified_name == "RdsProvider.fetch" for finding in findings
    )
