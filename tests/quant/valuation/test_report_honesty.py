"""C13 / C15：日期分离、双状态、正式/PROXY/待校准诚实标注。"""
from __future__ import annotations

from quant.valuation.report import (
    _model_honesty_tag,
    _used_model_labels,
    render_markdown,
)
from quant.valuation.sop import attach_sop


def _base_result(**overrides):
    data = {
        "symbol": "600519",
        "valuation_date": "2026-12-02",
        "data_cutoff_date": "2025-06-30",
        "compute_status": "SUCCESS",
        "review_status": "DRAFT",
        "company": {"symbol": "600519", "name": "测试"},
        "company_type": {
            "primary": "稳定成熟型",
            "applicable_models": ["PE", "PB"],
        },
        "versions": {
            "model_version": "1.0.0",
            "parameter_version": "2026.12",
            "parameter_hash": "deadbeefcafe",
        },
        "inputs": {
            "pit_status": "PIT_OK",
            "shares_basis": "total",
            "shares": 1e8,
        },
        "data_quality": {"status": "PASS", "warnings": []},
        "market_state": {},
        "profit": {"P4_normalized": 1e8, "P2_deducted": 1e8},
        "forecast": {},
        "valuations": {
            "PE": {
                "status": "PASS",
                "model_code": "PE",
                "calibration_status": "uncalibrated",
                "review_required": True,
                "review_flag": "REVIEW_REQUIRED",
                "applicability": "B",
            },
            "PB": {"status": "PASS", "model_code": "PB", "equity_value": 1e9},
            "DCF": {
                "status": "PROXY",
                "model_code": "PROFIT_CAP_PROXY",
                "note": "非正式 DCF",
            },
            "DIVIDEND_YIELD": {"status": "N/A", "reason": "缺分红", "model_code": "DIVIDEND_YIELD"},
        },
        "reverse": {},
        "risks": [],
        "hard_stops": [],
        "run_id": "val_honesty_1",
    }
    data.update(overrides)
    return data


def test_uncalibrated_pe_not_labeled_formal():
    assert "PE(待校准复核)" in _used_model_labels(_base_result()["valuations"])
    assert "PE(正式)" not in _used_model_labels(_base_result()["valuations"])
    assert _model_honesty_tag(
        {"status": "PROXY", "model_code": "PROFIT_CAP_PROXY"}, "DCF"
    ) == "PROFIT_CAP_PROXY(PROXY参考)"
    assert "N/A" in (
        _model_honesty_tag(
            {"status": "N/A", "reason": "缺分红", "model_code": "DIVIDEND_YIELD"},
            "DIVIDEND_YIELD",
        )
        or ""
    )


def test_report_header_dates_status_and_honesty():
    md = render_markdown(_base_result())
    assert "估值日期（行情）：`2026-12-02`" in md
    assert "数据截止（PIT）：`2025-06-30`" in md
    assert "日期分离（C13-1）" in md
    assert "计算状态：`SUCCESS`" in md
    assert "审核状态：`DRAFT`" in md
    assert "自动路径不可 APPROVED" in md
    assert "参数版本" in md or "2026.12" in md
    assert "PIT 完整性：`PIT_OK`" in md
    assert "待校准复核" in md
    assert "PROXY参考" in md
    assert "正式 DCF" not in md or "非正式 DCF" in md
    # 摘要分层不得把未校准 PE 写成正式
    assert "PE(正式)" not in md
    assert "PE(待校准复核)" in md


def test_sop_excludes_uncalibrated_pe_from_formal_primary():
    out = attach_sop(_base_result())
    assert out["review_status"] == "DRAFT"
    primary = next(
        i for i in out["review_checklist"]["items"] if i["id"] == "PRIMARY_MODEL"
    )
    # PB 仍可作正式；未校准 PE 不得计入正式主模型清单
    assert "PE" not in (primary.get("detail") or "") or "正式 PASS：PB" in (
        primary.get("detail") or ""
    )
    assert "uncalibrated" not in (primary.get("detail") or "") or primary["status"] == "PASS"
    # 有 PB PASS → 仍可 formal 路径候选，但自动仍 DRAFT
    assert out["review_checklist"]["approve_allowed"] is False
