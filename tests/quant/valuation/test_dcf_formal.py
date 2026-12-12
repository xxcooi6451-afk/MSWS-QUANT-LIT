"""C9-3：正式 DCF 与 PROXY 分离。"""
from __future__ import annotations

from quant.valuation.dcf_formal import run_dcf_formal
from quant.valuation.models import run_dcf_simple


def test_formal_na_without_capex_dnwc():
    out = run_dcf_formal(
        {},
        {"P4_normalized": 1e8},
        {"wacc": 0.09, "g": 0.03, "years": 5},
    )
    assert out["status"] == "N/A"
    assert out["model_code"] == "DCF_FORMAL"
    assert "capex" in (out.get("reason") or "")


def test_proxy_still_runs_without_capex():
    proxy = run_dcf_simple({"P4_normalized": 1e8}, {"wacc": 0.09, "g": 0.03, "years": 5})
    assert proxy["status"] == "PROXY"
    assert proxy["model_code"] == "PROFIT_CAP_PROXY"


def test_wacc_le_g_blocked():
    out = run_dcf_formal(
        {"fcff": 1e8, "net_debt": 0.0},
        {},
        {"wacc": 0.03, "g": 0.03},
    )
    assert out["status"] == "N/A"
    assert out.get("hard_stop") == "WACC_LE_G"


def test_formal_pass_with_fcff_and_bridge():
    out = run_dcf_formal(
        {"fcff": 1e8, "net_debt": 2e8},
        {},
        {"wacc": 0.10, "g": 0.02, "years": 5, "terminal_value_warn_ratio": 0.5},
    )
    assert out["status"] == "PASS"
    assert out["model_code"] == "DCF_FORMAL"
    assert out["enterprise_value"] > out["equity_value"]
    assert out["bridge"]["complete"] is True
    assert out.get("terminal_value_share") is not None
    # 终值占比通常较高 → 应有警告
    assert any("终值占比" in w for w in (out.get("warnings") or []))


def test_built_fcff_from_nopat_capex_dnwc():
    out = run_dcf_formal(
        {
            "nopat": 1.2e8,
            "capex": 2e7,
            "delta_nwc": 5e6,
            "da": 1e7,
            "net_debt": 0.0,
        },
        {},
        {"wacc": 0.09, "g": 0.02, "years": 3},
    )
    assert out["status"] == "PASS"
    # FCFF0 = 1.2e8 + 1e7 - 2e7 - 5e6 = 1.05e8
    assert abs(out["fcff0"] - 1.05e8) < 1.0
