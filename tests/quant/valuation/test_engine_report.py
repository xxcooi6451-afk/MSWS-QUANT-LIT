"""Characterization tests for the valuation engine and report assembly."""
from __future__ import annotations

from quant.valuation import models
from quant.valuation.engine import run_valuation
from quant.valuation.report import render_markdown


def test_run_valuation_composes_models_and_save(monkeypatch):
    monkeypatch.setattr(
        "quant.valuation.engine.load_valuation_inputs",
        lambda _code, **_kw: {
            "ok": True,
            "status": "PASS",
            "warnings": [],
            "source": "test",
            "name": "测试股份",
            "close": 20.0,
            "shares": 100_000_000,
            "shares_wan": 10000.0,
            "market_cap": 2_000_000_000.0,
            "trade_date": "2026-12-01",
            "report_date": "2026-09-30",
            "eps": 2.0,
            "bps": 10.0,
            "np_parent": 200_000_000.0,
            "np_adj": 200_000_000.0,
            "pe_ratio": 10.0,
            "pb_ratio": 2.0,
            "roe": 15.0,
            "revenue_growth": 12.0,
            "debt_to_equity": 30.0,
            "cache_path": "",
        },
    )
    monkeypatch.setattr(
        "quant.valuation.engine.load_parameters_result",
        lambda: {
            "ok": True,
            "params": {
                "system": {"model_version": "1.0.0", "parameter_version": "default"},
                "valuation": {"pe": {}, "pb": {}, "dividend": {}, "dcf": {}},
                "company_type_rules": {},
            },
            "content_hash": "testhash",
            "path": "test.yaml",
            "error": None,
            "source": "test",
        },
    )
    monkeypatch.setattr(
        models,
        "classify_company",
        lambda *_args: {"primary": "growth", "source": "test"},
    )
    monkeypatch.setattr(
        models,
        "normalize_profit",
        lambda _inputs: {"P4_normalized": 200_000_000.0, "status": "PASS"},
    )
    monkeypatch.setattr(
        models,
        "build_scenarios",
        lambda *_args, **_kw: {"scenarios": {"base": {"np": 200_000_000.0}}},
    )
    monkeypatch.setattr(
        models,
        "run_pe_scenarios",
        lambda *_args, **_kw: {
            "status": "PASS",
            "scenarios": {
                "base": {"pe": 10.0, "equity_value": 2_000_000_000.0},
            },
        },
    )
    for name in ("run_pb", "run_dcf_simple", "run_cycle_pe", "run_ev_ebitda"):
        monkeypatch.setattr(
            models,
            name,
            lambda *_args, **_kw: {"status": "PASS", "equity_value": 1_000_000_000.0},
        )
    monkeypatch.setattr(
        "quant.valuation.engine.run_dcf_formal",
        lambda *_a, **_k: {
            "status": "N/A",
            "model_code": "DCF_FORMAL",
            "reason": "test stub",
        },
    )
    monkeypatch.setattr(
        models,
        "run_dividend_models",
        lambda *_args, **_kw: {
            "DIVIDEND_A": {
                "status": "N/A",
                "model_code": "DIVIDEND_A",
                "reason": "无实际分红",
            },
            "DIVIDEND_B": {
                "status": "PASS",
                "model_code": "DIVIDEND_B",
                "equity_value": 1_000_000_000.0,
            },
            "DIVIDEND_YIELD": {
                "status": "PASS",
                "model_code": "DIVIDEND_YIELD",
                "alias_of": "DIVIDEND_B",
                "equity_value": 1_000_000_000.0,
            },
        },
    )
    monkeypatch.setattr(models, "pe_base_for_type", lambda *_args: 10.0)
    monkeypatch.setattr(
        models,
        "run_reverse",
        lambda *_args: {"status": "PASS", "implied_profit": 200_000_000.0},
    )
    monkeypatch.setattr(
        "quant.valuation.engine.store.new_run_id", lambda: "val_test_run"
    )
    monkeypatch.setattr(
        "quant.valuation.engine.report.render_markdown", lambda _result: "# report"
    )
    monkeypatch.setattr(
        "quant.valuation.engine.store.save_run", lambda result: result
    )

    result = run_valuation("600519", valuation_date="2026-12-02")

    assert result["status"] == "SUCCESS"
    assert result["compute_status"] == "SUCCESS"
    assert result["review_status"] == "DRAFT"
    assert result["run_id"] == "val_test_run"
    assert result["company_type"]["primary"] == "growth"
    assert result["market_state"]["market_cap"] == 2_000_000_000.0
    assert result["valuations"]["PE"]["status"] == "PASS"
    assert result["report_markdown"] == "# report"
    assert result["intent_flag"] == "NOT_INVESTMENT_ADVICE"


def test_render_markdown_preserves_sections_and_values():
    result = {
        "run_id": "val_test_run",
        "status": "SUCCESS",
        "compute_status": "SUCCESS",
        "review_status": "DRAFT",
        "symbol": "600519",
        "valuation_date": "2026-12-02",
        "data_cutoff_date": "2026-12-01",
        "created_at": "2026-12-02T00:00:00Z",
        "company": {"symbol": "600519", "name": "测试股份"},
        "company_type": {"primary": "growth"},
        "versions": {"model_version": "1.0.0", "parameter_version": "default"},
        "data_quality": {"status": "PASS", "warnings": []},
        "inputs": {
            "report_date": "2026-09-30",
            "history_n": 3,
            "history_total_n": 5,
            "annual_history": [{}, {}],
            "ledger_path": "ledger.json",
            "shares_basis": "total",
        },
        "market_state": {
            "market_cap": 2_000_000_000.0,
            "market_cap_total": 2_000_000_000.0,
            "market_cap_float": 1_500_000_000.0,
            "shares_basis": "total",
        },
        "profit": {
            "P1_reported": 100_000_000.0,
            "P2_deducted": 110_000_000.0,
            "p2_proxy": None,
            "P3_adjusted": 120_000_000.0,
            "P4_normalized": 200_000_000.0,
            "P5_cycle_mid": None,
            "note": "标准化说明",
            "adjustments_applied": [
                {
                    "id": "a1",
                    "direction": "add",
                    "amount_after_tax": 100_000_000.0,
                    "evidence": "doc",
                },
            ],
        },
        "forecast": {
            "scenarios": {
                "base": {"np": 200_000_000.0, "assumptions": ["增长 10%"]},
            },
            "note": "预测说明",
        },
        "valuations": {
            "PE": {
                "status": "PASS",
                "parameter_source": "test",
                "scenarios": {
                    "base": {
                        "pe": 10.0,
                        "profit": 200_000_000.0,
                        "equity_value": 2_000_000_000.0,
                    },
                },
            },
            "PB": {"status": "PASS", "equity_value": 1_000_000_000.0},
            "DIVIDEND_YIELD": {"status": "N/A", "reason": "缺分红"},
            "DCF": {
                "status": "PROXY",
                "model_code": "PROFIT_CAP_PROXY",
                "applicability": "C",
                "equity_value": 1_500_000_000.0,
                "note": "非正式 DCF",
            },
            "CYCLE_PE": {
                "status": "PASS",
                "note": "周期说明",
                "scenarios": {
                    "base": {
                        "pe": 8.0,
                        "profit": 150_000_000.0,
                        "equity_value": 1_200_000_000.0,
                    },
                },
            },
        },
        "reverse": {
            "status": "PASS",
            "market_cap": 2_000_000_000.0,
            "assumed_pe": 10.0,
            "implied_profit": 200_000_000.0,
            "implied_cagr_3y": 0.1,
            "expectation_gap": "gap",
        },
        "risks": [],
    }

    markdown = render_markdown(result)

    assert "# 企业估值报告 · 600519 测试股份" in markdown
    assert "P4 标准化 = 2.00 亿" in markdown
    assert "计算状态：`SUCCESS`" in markdown
    assert "审核状态：`DRAFT`" in markdown
    assert "参数哈希：" in markdown
    assert "## 4. 三情景盈利预测" in markdown
    assert "增长 10%" in markdown
    assert "## 5. 主估值 · PE 三情景" in markdown
    assert "20.00 亿" in markdown
    assert "缺分红" in markdown
    assert "PROFIT_CAP_PROXY" in markdown
    assert "PROXY参考" in markdown
    assert "隐含 3 年 CAGR：10.0%" in markdown
    assert "run_id：`val_test_run`" in markdown
    assert "多期报告条数：`3` / 全量 `5`" in markdown
    assert "年报中枢样本：`2` 年" in markdown
    assert "`a1` add 1.00 亿 · doc" in markdown
    assert "## 6. 周期 PE" in markdown
    assert "12.00 亿" in markdown
    assert "周期说明" in markdown
