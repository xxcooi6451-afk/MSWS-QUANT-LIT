"""C3-4：CORE 事实表 DDL + 1 家公司 3 年三表导入。"""
from __future__ import annotations

from quant.valuation.core_db import (
    DDL,
    connect,
    fetch_statement_pivot,
    init_schema,
    list_periods,
    seed_demo_chemical_3y,
)


def test_ddl_defines_core_tables():
    assert "company_master" in DDL
    assert "financial_statement" in DDL
    assert "operating_metrics" in DDL


def test_seed_one_company_three_years_three_statements(tmp_path):
    db = tmp_path / "core.sqlite"
    conn = connect(db)
    try:
        info = seed_demo_chemical_3y(conn)
        assert info["company_id"] == "cn_000792"
        periods = list_periods(conn, info["company_id"])
        assert periods == ["2022-12-31", "2023-12-31", "2024-12-31"]
        for period in periods:
            for stype in ("income", "balance", "cashflow"):
                pivot = fetch_statement_pivot(conn, info["company_id"], period, stype)
                assert pivot, f"empty {stype} @ {period}"
                if stype == "income":
                    assert pivot.get("np_parent") is not None
                    assert pivot.get("revenue") is not None
                if stype == "balance":
                    assert pivot.get("total_assets") is not None
                if stype == "cashflow":
                    assert pivot.get("cfo") is not None
        # 幂等：再导入不炸
        seed_demo_chemical_3y(conn)
        assert len(list_periods(conn, info["company_id"])) == 3
    finally:
        conn.close()


def test_init_schema_alone(tmp_path):
    conn = connect(tmp_path / "empty.sqlite")
    try:
        init_schema(conn)
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "company_master" in tables
        assert "financial_statement" in tables
        assert "operating_metrics" in tables
    finally:
        conn.close()


def test_loader_enriches_empty_fields_from_core(tmp_path, monkeypatch):
    from quant.valuation import data_loader as dl
    from quant.valuation.core_db import connect, seed_demo_chemical_3y

    db = tmp_path / "core.sqlite"
    conn = connect(db)
    try:
        seed_demo_chemical_3y(conn)
    finally:
        conn.close()

    monkeypatch.setenv("VIBE_VALUATION_CORE_DB", str(db))
    monkeypatch.setattr(
        dl,
        "_load_valuation_core",
        lambda *_a, **_k: {
            "raw": {},
            "pit_rows": [],
            "all_rows": [],
            "source": "empty",
            "pit_status": "PIT_INCOMPLETE",
        },
    )
    monkeypatch.setattr(
        dl,
        "load_close_and_name",
        lambda *_a, **_k: {"close": 10.0, "name": "", "trade_date": "2026-01-01"},
    )
    monkeypatch.setattr(dl, "load_shares_maps", lambda: ({"000792": 10000.0}, {"000792": 12000.0}))

    out = dl.load_valuation_inputs("000792", data_cutoff_date="2025-12-31")
    assert out.get("np_parent") is not None
    assert out.get("core_db", {}).get("company_id") == "cn_000792"
    assert "np_parent" in (out.get("core_db") or {}).get("filled_fields", [])
    assert out.get("pit_status") == "PIT_OK"
