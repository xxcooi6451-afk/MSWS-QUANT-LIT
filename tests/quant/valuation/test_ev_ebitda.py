"""Stage C：EV/EBITDA 首期。"""
from __future__ import annotations

from quant.valuation.models import run_ev_ebitda


def test_ev_ebitda_na_without_ebitda():
    out = run_ev_ebitda({}, {"P4_normalized": 1e8}, {})
    assert out["status"] == "N/A"
    assert "EBITDA" in (out.get("reason") or "")


def test_ev_ebitda_pass_with_bridge():
    out = run_ev_ebitda(
        {"ebitda": 5e8, "net_debt": 1e8},
        {},
        {"multiple": 10.0},
    )
    assert out["status"] == "PASS"
    assert out["enterprise_value"] == 5e9
    assert out["equity_value"] == 4.9e9
