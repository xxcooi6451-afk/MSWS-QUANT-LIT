"""C3-3：指标字典 Schema 校验。"""
from __future__ import annotations

from quant.valuation.schema import (
    apply_schema_to_data_quality,
    load_indicator_dictionary,
    validate_inputs_against_dictionary,
)


def test_dictionary_loads_with_required_levels():
    dic = load_indicator_dictionary()
    assert dic.get("version")
    assert "np_parent" in (dic.get("fields") or {})
    assert (dic["fields"]["np_parent"].get("required_level")) == "R0"
    assert (dic["fields"]["np_adj"].get("required_level")) == "R1"


def test_r0_missing_fails_and_holds_data_quality():
    schema = validate_inputs_against_dictionary(
        {"close": 10.0, "shares": 1e8}  # 缺 report_date / np_parent
    )
    assert schema["status"] == "FAIL"
    assert "np_parent" in schema["missing_r0"]
    assert schema["blocks_formal"] is True
    dq = apply_schema_to_data_quality({"status": "PASS", "warnings": []}, schema)
    assert dq["status"] == "HOLD"
    assert any("SCHEMA_R0" in w for w in dq["warnings"])


def test_full_r0_passes_with_r1_warn():
    schema = validate_inputs_against_dictionary(
        {
            "close": 20.0,
            "shares": 1e8,
            "report_date": "2025-12-31",
            "np_parent": 1e8,
            # 缺 np_adj / publish_date / float_shares / bps → R1
        }
    )
    assert schema["status"] == "WARN"
    assert not schema["missing_r0"]
    assert "np_adj" in schema["missing_r1"]
    assert schema["currency"] == "CNY"
    assert schema["consolidation"] == "consolidated"


def test_complete_core_fields_pass():
    schema = validate_inputs_against_dictionary(
        {
            "close": 20.0,
            "total_shares": 1e8,
            "float_shares": 8e7,
            "report_date": "2025-12-31",
            "publish_date": "2026-03-31",
            "np_parent": 1e8,
            "np_adj": 9e7,
            "bps": 10.0,
            "currency": "CNY",
        }
    )
    assert schema["status"] == "PASS"
    assert schema["blocks_formal"] is False
