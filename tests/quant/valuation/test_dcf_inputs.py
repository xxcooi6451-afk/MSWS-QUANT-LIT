"""阶段 E：正式 DCF CAPEX/ΔNWC 输入解析链路。"""
from __future__ import annotations

import json

from quant.valuation.core_db import (
    connect,
    init_schema,
    load_core_snapshot,
    seed_demo_chemical_3y,
)
from quant.valuation.dcf_formal import run_dcf_formal
from quant.valuation.dcf_inputs import (
    load_manual_dcf_inputs,
    resolve_dcf_formal_inputs,
)
from quant.valuation.report import render_markdown


def test_resolve_missing_stays_missing():
    out = resolve_dcf_formal_inputs({"symbol": "600000"}, symbol="600000")
    assert out.get("capex") is None
    assert out.get("delta_nwc") is None
    assert "capex" in out["dcf_input_trace"]["missing"]
    assert "delta_nwc" in out["dcf_input_trace"]["missing"]


def test_manual_confirmed_fills_and_enables_formal(tmp_path, monkeypatch):
    monkeypatch.setenv("VIBE_VALUATION_DCF_INPUTS_DIR", str(tmp_path))
    path = tmp_path / "600519.json"
    path.write_text(
        json.dumps(
            {
                "code": "600519",
                "items": [
                    {
                        "field": "capex",
                        "value": 2e7,
                        "review_status": "CONFIRMED",
                        "source": "年报附注",
                    },
                    {
                        "field": "delta_nwc",
                        "value": 5e6,
                        "review_status": "CONFIRMED",
                    },
                    {
                        "field": "da",
                        "value": 1e7,
                        "review_status": "DRAFT",
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    manual = load_manual_dcf_inputs("600519")
    assert "capex" in manual["fields"]
    assert "da" not in manual["fields"]  # DRAFT 不计

    resolved = resolve_dcf_formal_inputs({}, symbol="600519")
    assert resolved["capex"] == 2e7
    assert resolved["delta_nwc"] == 5e6
    formal = run_dcf_formal(
        {**resolved, "nopat": 1.2e8, "net_debt": 0.0},
        {},
        {"wacc": 0.09, "g": 0.02, "years": 3},
    )
    assert formal["status"] == "PASS"
    assert formal["model_code"] == "DCF_FORMAL"


def test_core_snapshot_provides_capex_and_delta_nwc(tmp_path):
    db = tmp_path / "core.sqlite"
    conn = connect(db)
    try:
        init_schema(conn)
        seed_demo_chemical_3y(conn)
        snap = load_core_snapshot(conn, "000792", cutoff="2025-12-31")
    finally:
        conn.close()
    assert snap is not None
    assert snap.get("capex") is not None
    assert snap.get("delta_nwc") is not None

    resolved = resolve_dcf_formal_inputs(
        {},
        symbol="000792",
        core_snapshot=snap,
    )
    assert resolved.get("capex") == snap["capex"]
    assert resolved.get("delta_nwc") == snap["delta_nwc"]
    assert "capex" in resolved["dcf_input_trace"]["filled"]

    formal = run_dcf_formal(
        {**resolved, "nopat": 2.8e9},
        {"P4_normalized": 2.8e9},
        {"wacc": 0.10, "g": 0.02, "years": 5},
    )
    assert formal["status"] == "PASS"


def test_report_shows_dcf_input_trace():
    md = render_markdown(
        {
            "symbol": "000792",
            "inputs": {
                "capex": -1.5e9,
                "delta_nwc": -3e8,
                "da": 1.3e9,
                "dcf_input_trace": {
                    "filled": {"capex": {"source": "core_db.cashflow.capex"}},
                    "missing": [],
                },
            },
            "valuations": {},
            "profit": {},
        }
    )
    assert "正式 DCF 输入" in md
    assert "DCF 输入来源" in md
