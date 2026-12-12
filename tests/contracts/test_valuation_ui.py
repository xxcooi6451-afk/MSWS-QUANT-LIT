"""Security and C15 contracts for the valuation frontend."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_valuation_ui_uses_safe_dom_rendering():
    frontend = (ROOT / "deploy" / "frontend" / "js" / "valuation.js").read_text(
        encoding="utf-8"
    )

    assert ".innerHTML" not in frontend
    assert "replaceChildren" in frontend


def test_valuation_ui_distinguishes_proxy_and_dual_status():
    frontend = (ROOT / "deploy" / "frontend" / "js" / "valuation.js").read_text(
        encoding="utf-8"
    )
    html = (ROOT / "deploy" / "frontend" / "views" / "app.html").read_text(
        encoding="utf-8"
    )

    assert "PROFIT_CAP_PROXY" in frontend
    assert "代理参考" in frontend
    assert "待校准复核" in frontend
    assert "REVIEW_REQUIRED" in frontend
    assert "calibration_status" in frontend
    assert "DIVIDEND_A" in frontend
    assert "DIVIDEND_B" in frontend
    assert "NO_SIMPLE_AVERAGE" in frontend or "禁止简单平均" in frontend or "主模型" in frontend
    assert "compute_status" in frontend
    assert "review_status" in frontend
    assert "时点不完整不得出正式结论" in frontend or "PIT 不完整不得出正式结论" in frontend
    assert "formal_conclusion_allowed" in frontend
    assert "process_checklist" in frontend
    assert "不可抵消" in frontend
    assert "NO_SIMPLE_AVERAGE" in frontend or "主模型" in frontend
    assert "<th>层级</th>" in html
    assert "<th>计算</th>" in html
    assert "<th>审核</th>" in html
    # 文案不再把简化资本化称为正式 DCF
    assert "PE/PB/股息/DCF ·" not in html
    assert "zhStatus" in frontend
    assert "zhModel" in frontend
    assert "zhSharesBasis" in frontend
    assert "zhCurrency" in frontend
    assert "zhConsolidation" in frontend
    assert "zhProfitKey" in frontend
    assert "报告归母净利润" in frontend
    assert "title: 'P1 " not in frontend
    assert "title: 'P2 " not in frontend
    assert "title: 'P5 " not in frontend
    assert "WARN=" not in frontend
    assert "FAIL=" not in frontend
    assert "假设 PE" not in frontend
    assert "PIT匹配" not in frontend
    assert "run / 参数" not in html


def test_valuation_workbench_v2_centers_and_repro_tools():
    frontend = (ROOT / "deploy" / "frontend" / "js" / "valuation.js").read_text(
        encoding="utf-8"
    )
    html = (ROOT / "deploy" / "frontend" / "views" / "app.html").read_text(
        encoding="utf-8"
    )

    assert "研究工作台 V2.0" in html
    assert "数据质量中心" in html
    assert "利润标准化中心" in html
    assert "历史复现中心" in html
    assert "val-admit-data-status" in html
    assert "通过 / 待复核 / 阻断" in html
    assert "mapDataAdmission" in frontend
    assert "valuationScenarioEquities" in frontend
    assert "scanFingerprintDiffs" in frontend
    assert "compareRuns" in frontend
    assert "copyCompareMd" in frontend
    assert "downloadMd" in frontend
    assert "data_cutoff_date" in frontend
    assert "val-range-chart" in html
    assert "计算成功 ≠ 数据可靠" in html or "计算成功≠数据可靠" in html
    assert "中枢=主模型" in frontend or "主模型三情景" in frontend
    assert 'id="val-alert"' in html
    assert "renderAlertBanner" in frontend
    assert "val-primary-row" in frontend
    assert "val-row-drill" in frontend
    assert "val-id-admit" in html
    assert "val-id-primary" in html
    assert 'data-range-unit="ps"' in html
    assert "fmtRangeValue" in frontend or "perShare" in frontend
    assert "<th>估值日</th>" in html
    assert 'id="val-approve-btn"' in html
    assert "approveValuation" in frontend
    assert "/api/valuation/approve" in frontend
    assert "input_hash" in frontend
    assert "git_commit" in frontend
    assert "val-sop-banner" in html
    assert 'id="val-exec-qa"' in html
    assert "renderExecutiveQa" in frontend
    assert "executive_answers" in frontend
    assert "<th>输入指纹</th>" in html or "<th>输入哈希</th>" in html
    assert "fingerprintKeyFromListItem" in frontend
    assert "市盈率" in frontend
    assert "置为已核准" in html


def test_valuation_approve_route_registered():
    meta = (ROOT / "deploy" / "http_metadata.py").read_text(encoding="utf-8")
    post = (ROOT / "deploy" / "http_post_routes.py").read_text(encoding="utf-8")
    assert "/api/valuation/approve" in meta
    assert "def valuation_approve" in post
    assert "set_review_approved" in post
    assert "overwrite=True" in post


def test_report_sop_and_header_mark_pit_proxy():
    from quant.valuation.report import render_markdown

    md = render_markdown(
        {
            "symbol": "600519",
            "compute_status": "SUCCESS",
            "review_status": "DRAFT",
            "valuation_date": "2026-12-01",
            "data_cutoff_date": "2026-06-30",
            "company": {"symbol": "600519", "name": "测试"},
            "company_type": {"primary": "稳定成熟型"},
            "versions": {
                "model_version": "1.0.0",
                "parameter_version": "2026.12",
                "parameter_hash": "abc123def456",
            },
            "inputs": {
                "pit_status": "PIT_INCOMPLETE",
                "shares_basis": "total",
                "report_date": "2025-12-31",
            },
            "market_state": {},
            "data_quality": {"status": "WARN", "warnings": []},
            "profit": {"P4_normalized": 1e8},
            "forecast": {},
            "valuations": {
                "PE": {"status": "PASS"},
                "CYCLE_PE": {"status": "N/A"},
                "PB": {"status": "PASS"},
                "DIVIDEND_YIELD": {"status": "N/A", "reason": "缺"},
                "DCF": {
                    "status": "PROXY",
                    "model_code": "PROFIT_CAP_PROXY",
                    "equity_value": 1e9,
                    "applicability": "C",
                    "note": "非正式 DCF",
                },
            },
            "reverse": {},
            "risks": [],
            "hard_stops": [],
            "run_id": "val_test",
        }
    )
    assert "SOP" in md
    assert "PIT 完整性：`PIT_INCOMPLETE`" in md
    assert "非正式结论" in md
    assert "PROFIT_CAP_PROXY" in md
    assert "PROXY参考" in md
    assert "正式 DCF" not in md or "非正式 DCF" in md
