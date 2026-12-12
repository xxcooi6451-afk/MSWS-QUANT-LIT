"""Tushare 聚合资金与东财概念资金的对账和质量门禁。"""
from __future__ import annotations

import pytest

from quant.analysis.theme_fund_reconcile import (
    evaluate_quality_gate,
    reconcile_theme_moneyflow,
)


def ts_item(name, net, *, coverage=1.0, large=None):
    return {
        "name": name,
        "concept_id": f"GN:{name}",
        "net_inflow": net,
        "large_force_inflow": net if large is None else large,
        "super_inflow": None if net is None else net / 2,
        "big_inflow": None if net is None else net / 2,
        "mid_inflow": 0.0,
        "small_inflow": 0.0,
        "coverage": coverage,
        "n_members": 10,
        "n_covered": round(10 * coverage),
    }


def em_item(name, net, *, large=None):
    return {
        "name": name,
        "net_inflow": net,
        "large_force_inflow": net if large is None else large,
        "super_inflow": None if net is None else net / 2,
        "big_inflow": None if net is None else net / 2,
        "mid_inflow": 0.0,
        "small_inflow": 0.0,
    }


def test_reconcile_matches_alias_and_computes_per_field_metrics():
    ts_rows = [
        ts_item("机器人", 2.0),
        ts_item("AI应用", 4.0, coverage=0.8),
        ts_item("新能源", -2.0),
        ts_item("半导体", 8.0),
        ts_item("医药", 10.0),
        ts_item("仅通达信", 99.0),
    ]
    em_rows = [
        em_item("机器人概念", 1.0),
        em_item("人工智能", 2.0),
        em_item("新能源", 2.0),
        em_item("半导体", 4.0),
        em_item("医药", 5.0),
        em_item("仅东财", 1.0),
    ]

    report = reconcile_theme_moneyflow(ts_rows, em_rows, trade_date="20261119")

    assert report["counts"]["n_tdx"] == 6
    assert report["counts"]["n_em"] == 6
    assert report["counts"]["n_matched"] == 5
    assert report["counts"]["n_compare"] == 5
    assert report["name_match_rate"] == pytest.approx(5 / 6)
    assert report["metrics"]["net_inflow"]["sign_agree_rate"] == 0.8
    assert report["metrics"]["net_inflow"]["pearson"] == 1.0
    assert report["metrics"]["net_inflow"]["median_abs_amount_ratio"] == 2.0
    assert report["metrics"]["large_force_inflow"]["n_compare"] == 5
    assert report["coverage"]["median"] == 1.0
    assert report["unmatched_em"] == ["仅东财"]
    assert report["unmatched_tdx"] == ["仅通达信"]


def test_reconcile_does_not_use_substring_for_unsafe_name_matching():
    report = reconcile_theme_moneyflow(
        [ts_item("机器人", 1.0), ts_item("机器人减速器", 2.0)],
        [em_item("人形机器人", 1.0)],
    )
    assert report["counts"]["n_matched"] == 0
    assert report["unmatched_em"] == ["人形机器人"]


def test_reconcile_treats_missing_values_as_uncomparable_not_zero():
    report = reconcile_theme_moneyflow(
        [ts_item("机器人", None), ts_item("AI应用", 2.0, coverage=0.0)],
        [em_item("机器人概念", 1.0), em_item("人工智能", None)],
    )
    assert report["counts"]["n_matched"] == 2
    assert report["counts"]["n_compare"] == 0
    assert report["metrics"]["net_inflow"]["sign_agree_rate"] is None
    assert report["metrics"]["net_inflow"]["pearson"] is None


def test_quality_gate_reports_each_failed_check_and_insufficient_samples():
    report = reconcile_theme_moneyflow(
        [ts_item("机器人", -2.0, coverage=0.5)],
        [em_item("机器人概念", 1.0)],
    )

    gate = evaluate_quality_gate(report, min_samples=2)

    assert gate["passed"] is False
    assert gate["mode"] == "observation_only"
    checks = {check["name"]: check for check in gate["checks"]}
    assert checks["sample_count"]["passed"] is False
    assert checks["name_match_rate"]["passed"] is True
    assert checks["median_coverage"]["passed"] is False
    assert checks["net_sign_agreement"]["passed"] is False
    assert checks["net_pearson"]["passed"] is False
    assert report["ranking_integration"]["enabled"] is False
