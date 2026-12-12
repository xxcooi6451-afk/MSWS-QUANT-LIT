"""Tushare 个股资金按通达信概念成分聚合的契约。"""
from __future__ import annotations

import pytest

from quant.analysis.tushare_fund_flow import normalize_moneyflow_rows
from quant.analysis.tushare_theme_aggregate import aggregate_theme_moneyflow
from quant.data.tdx_concept_store import TdxConceptStore


def stock_row(code: str, value_wan: float) -> dict:
    suffix = "SH" if code.startswith("6") else "SZ"
    raw = {
        "ts_code": f"{code}.{suffix}",
        "trade_date": "20261119",
        "buy_sm_amount": 0.0,
        "sell_sm_amount": 0.0,
        "buy_md_amount": 0.0,
        "sell_md_amount": 0.0,
        "buy_lg_amount": 0.0,
        "sell_lg_amount": 0.0,
        "buy_elg_amount": value_wan,
        "sell_elg_amount": 0.0,
    }
    return normalize_moneyflow_rows([raw], trade_date="20261119")[0]


def make_store(tmp_path):
    store = TdxConceptStore(tmp_path / "concept.db")
    for code in ("000001", "000002", "000003"):
        store.conn.execute(
            "INSERT INTO stock(code, market, name, board, updated_at) "
            "VALUES (?, 'sz', ?, '', 't')",
            (code, f"股票{code[-1]}"),
        )
    for name in ("完整", "部分", "无资金"):
        store.conn.execute(
            "INSERT INTO concept(concept_id, name, kind, source, "
            "member_count, updated_at) "
            "VALUES (?, ?, 'GN', 'test', 2, 't')",
            (f"GN:{name}", name),
        )
    memberships = {
        "完整": ("000001", "000002"),
        "部分": ("000001", "000003"),
        "无资金": ("000003",),
    }
    for name, codes in memberships.items():
        for code in codes:
            store.conn.execute(
                "INSERT INTO stock_concept(code, concept_id) VALUES (?, ?)",
                (code, f"GN:{name}"),
            )
    store.conn.commit()
    return store


def test_aggregate_sums_only_covered_members_and_exposes_coverage(tmp_path):
    store = make_store(tmp_path)
    try:
        rows = aggregate_theme_moneyflow(
            store,
            [stock_row("000001", 2.0), stock_row("000002", -0.5)],
            trade_date="20261119",
        )
    finally:
        store.close()

    by_name = {row["name"]: row for row in rows}
    full = by_name["完整"]
    assert full["n_members"] == 2
    assert full["n_covered"] == 2
    assert full["coverage"] == 1.0
    assert full["super_inflow"] == 15_000.0
    assert full["net_inflow"] == 15_000.0
    assert full["large_force_inflow"] == 15_000.0
    assert full["is_complete"] is True
    assert full["source"] == "tushare_moneyflow+tdx_membership"

    partial = by_name["部分"]
    assert partial["n_members"] == 2
    assert partial["n_covered"] == 1
    assert partial["coverage"] == 0.5
    assert partial["missing_codes"] == ["000003"]
    assert partial["super_inflow"] == 20_000.0
    assert partial["is_complete"] is False

    empty = by_name["无资金"]
    assert empty["n_covered"] == 0
    assert empty["coverage"] == 0.0
    assert empty["net_inflow"] is None
    assert empty["super_inflow"] is None


def test_aggregate_rejects_duplicate_stock_rows(tmp_path):
    store = make_store(tmp_path)
    try:
        with pytest.raises(ValueError, match="duplicate.*000001"):
            aggregate_theme_moneyflow(
                store,
                [stock_row("000001", 1.0), stock_row("000001", 2.0)],
                trade_date="20261119",
            )
    finally:
        store.close()


def test_aggregate_can_filter_broad_concepts(tmp_path):
    store = make_store(tmp_path)
    try:
        rows = aggregate_theme_moneyflow(
            store,
            [stock_row("000001", 1.0)],
            trade_date="20261119",
            max_members=1,
        )
    finally:
        store.close()
    assert [row["name"] for row in rows] == ["无资金"]
