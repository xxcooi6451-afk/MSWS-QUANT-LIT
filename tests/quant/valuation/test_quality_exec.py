"""Tests for financial quality engine and executive summary 15.2."""
from __future__ import annotations

from quant.valuation.quality import evaluate_financial_quality
from quant.valuation.report import build_executive_answers, render_markdown


def test_evaluate_financial_quality_has_five_categories_and_signals():
    out = evaluate_financial_quality(
        {
            "gross_margin_pct": 40.0,
            "net_margin_pct": 12.0,
            "roe": 18.0,
            "cfo_to_np_pct": 30.0,
            "cfo_to_sales_pct": 8.0,
            "ar_days": 150.0,
            "inventory_days": 200.0,
            "debt_to_asset": 72.0,
            "interest_cover": 1.5,
            "current_ratio": 1.1,
            "expense_ratio_pct": 25.0,
            "fixed_asset_pct": 35.0,
            "np_parent": 100.0,
            "np_adj": 60.0,
        }
    )
    assert out["status"] == "PASS"
    assert set(out["categories"]) == {
        "profitability",
        "cashflow",
        "operating",
        "leverage",
        "rd_capex",
    }
    for items in out["categories"].values():
        assert len(items) >= 2
    ids = {s["signal_id"] for s in out["signals"]}
    assert "Q_CFO_NP_LOW" in ids
    assert "Q_AR_DAYS_HIGH" in ids
    assert "Q_INV_DAYS_HIGH" in ids
    assert "Q_LEVERAGE_HIGH" in ids
    assert "Q_INTEREST_COVER_LOW" in ids
    assert "Q_NONREC_GAP" in ids
    # 流动比率 1.1 不触发；再测 <1
    low_cr = evaluate_financial_quality(
        {"current_ratio": 0.8, "np_parent": 1.0, "cfo_to_np_pct": 80.0}
    )
    assert any(s["signal_id"] == "Q_CURRENT_RATIO_LOW" for s in low_cr["signals"])


def test_executive_answers_cover_all_15_2_questions():
    answers = build_executive_answers(
        {
            "company_type": {"primary": "成长制造型"},
            "profit": {"P4_normalized": 1e8, "P2_deducted": None},
            "forecast": {
                "scenarios": {
                    "base": {"assumptions": ["需求改善"]},
                }
            },
            "valuations": {
                "PE": {
                    "status": "PASS",
                    "model_code": "PE",
                    "scenarios": {
                        "bear": {"equity_value": 1e9},
                        "base": {"equity_value": 2e9},
                        "bull": {"equity_value": 3e9},
                    },
                },
                "DCF": {
                    "status": "PROXY",
                    "model_code": "PROFIT_CAP_PROXY",
                },
                "PB": {"status": "N/A"},
                "CYCLE_PE": {"status": "N/A"},
                "DIVIDEND_YIELD": {"status": "N/A"},
            },
            "reverse": {
                "implied_profit": 1.2e8,
                "implied_cagr_3y": 0.06,
                "expectation_gap": "预期大致匹配",
            },
            "risks": [{"risk_type": "数据风险", "evidence": "缺股本"}],
            "inputs": {"pit_status": "PIT_INCOMPLETE"},
            "financial_quality": {"signals": []},
        }
    )
    qs = [a["q"] for a in answers]
    required = [
        "企业是什么类型？",
        "使用什么利润口径？",
        "标准化利润是多少？",
        "未来三年关键驱动是什么？",
        "采用哪些估值模型？为什么？",
        "悲观、中性、乐观估值分别是多少？",
        "当前市值隐含了什么增长要求？",
        "最大风险是什么？",
        "哪些假设失效会推翻结论？",
        "哪些数据还需要人工核实？",
    ]
    assert len(qs) == len(required)
    for got, want in zip(qs, required, strict=True):
        assert got.startswith(want)
    assert "成长制造型" in answers[0]["a"]
    assert "PROFIT_CAP_PROXY" in answers[4]["a"]
    assert "PIT=" in answers[8]["a"] or "正式结论失效" in answers[8]["a"]
    assert "扣非利润 P2" in answers[9]["a"]
    assert "悲观" in answers[5]["a"] and "PE" in answers[5]["a"]


def test_executive_answers_prefer_primary_model_band():
    answers = build_executive_answers(
        {
            "company_type": {"primary": "资产沉淀型"},
            "profit": {"P4_normalized": 5e8, "P2_deducted": 5e8},
            "forecast": {"scenarios": {}},
            "cross_validation": {
                "primary": {"key": "PB", "model_code": "PB", "equity_value": 5.4e11},
            },
            "valuations": {
                "PB": {
                    "status": "PASS",
                    "model_code": "PB",
                    "equity_value": 5.4e11,
                },
                "PE": {
                    "status": "PASS",
                    "model_code": "PE",
                    "scenarios": {
                        "bear": {"equity_value": 1e11},
                        "base": {"equity_value": 2e11},
                        "bull": {"equity_value": 3e11},
                    },
                },
            },
            "reverse": {},
            "risks": [],
            "inputs": {"pit_status": "PIT_OK", "shares": 1e8},
            "financial_quality": {},
        }
    )
    band = next(a for a in answers if a["q"].startswith("悲观、中性、乐观"))
    assert "5400.00 亿" in band["a"] or "主模型 PB" in band["a"]
    assert "中枢=主模型" in band["a"] or "仅中枢" in band["a"] or "参考带" in band["a"]


def test_render_includes_quality_and_executive_section():
    md = render_markdown(
        {
            "symbol": "600519",
            "compute_status": "SUCCESS",
            "review_status": "DRAFT",
            "company": {"symbol": "600519", "name": "测试"},
            "company_type": {"primary": "稳定成熟型"},
            "versions": {"model_version": "1.0.0", "parameter_version": "t"},
            "inputs": {"pit_status": "PIT_OK", "shares_basis": "total"},
            "market_state": {},
            "data_quality": {"status": "PASS", "warnings": []},
            "profit": {"P4_normalized": 1e8, "P2_deducted": 1e8},
            "forecast": {"scenarios": {}},
            "valuations": {
                "PE": {"status": "PASS", "scenarios": {}},
                "CYCLE_PE": {"status": "N/A"},
                "PB": {"status": "PASS"},
                "DIVIDEND_YIELD": {"status": "N/A", "reason": "x"},
                "DCF": {
                    "status": "PROXY",
                    "model_code": "PROFIT_CAP_PROXY",
                    "equity_value": 1,
                    "applicability": "C",
                },
            },
            "reverse": {},
            "risks": [
                {
                    "severity": "HIGH",
                    "risk_type": "财务质量·利润现金含量偏低",
                    "evidence": "CFO/NP=30%",
                }
            ],
            "financial_quality": evaluate_financial_quality(
                {"cfo_to_np_pct": 30.0, "np_parent": 100.0, "roe": 10.0, "gross_margin_pct": 20.0}
            ),
            "hard_stops": [],
            "run_id": "val_t",
        }
    )
    assert "### 1.1 方案 15.2 必答题" in md
    assert "企业是什么类型？" in md
    assert "## 8.5 财务质量" in md
    assert "财务质量·利润现金含量偏低" in md
