"""Contract tests for params loading and run_id path safety."""
from __future__ import annotations

import json
from pathlib import Path

from quant.valuation import params, store


def test_load_parameters_result_ok_has_hash():
    params.clear_params_cache()
    res = params.load_parameters_result()
    assert res["ok"] is True
    assert res["content_hash"]
    assert isinstance(res["params"], dict)
    assert "valuation" in res["params"]


def test_bad_yaml_blocks(tmp_path, monkeypatch):
    bad = tmp_path / "bad.yaml"
    bad.write_text("valuation: [not, a, mapping]\n", encoding="utf-8")
    params.clear_params_cache()
    monkeypatch.setenv("VIBE_VALUATION_PARAMS", str(bad))
    res = params.load_parameters_result()
    assert res["ok"] is False
    assert res["error"]
    params.clear_params_cache()


def test_get_run_handler_requires_run_id():
    """C14-2 / C17-5：无 run_id 的 GET 不得触发计算（源码契约）。"""
    src = Path(__file__).resolve().parents[3] / "deploy" / "http_get_routes.py"
    text = src.read_text(encoding="utf-8")
    assert "run_id 必填" in text
    assert "新建估值请使用 POST" in text
    # GET 分支不再调用 run_valuation
    start = text.find("def _handle_valuation_get")
    end = text.find("def _handle_misc_get", start)
    block = text[start:end]
    assert "run_valuation(" not in block


def test_load_run_rejects_path_traversal(tmp_path, monkeypatch):
    monkeypatch.setenv("VIBE_VALUATION_RUNS_DIR", str(tmp_path))
    assert store.load_run("../secret") is None
    assert store.load_run("val_../../../etc/passwd") is None
    assert store.load_run("val_ok_abc") is None  # missing file

    rid = "val_20260101T000000Z_deadbeef"
    (tmp_path / f"{rid}.json").write_text(
        json.dumps({"run_id": rid, "status": "SUCCESS"}), encoding="utf-8"
    )
    data = store.load_run(rid)
    assert data is not None
    assert data["run_id"] == rid


def test_save_run_is_immutable_and_hashed(tmp_path, monkeypatch):
    monkeypatch.setenv("VIBE_VALUATION_RUNS_DIR", str(tmp_path))
    rid = "val_20260102T000000Z_cafebabe"
    payload = {
        "run_id": rid,
        "symbol": "600519",
        "valuation_date": "2026-01-02",
        "data_cutoff_date": "2026-01-01",
        "inputs": {"close": 10.0, "shares": 100.0},
        "profit": {"P4_normalized": 1.0},
        "versions": {"parameter_version": "t", "parameter_hash": "abc"},
        "report_markdown": "# hi",
    }
    saved = store.save_run(payload)
    assert saved["immutable"] is True
    assert saved["versions"]["input_hash"]
    assert saved["versions"]["snapshot_readonly"] is True
    lr = saved.get("lineage_ref") or {}
    assert lr.get("schema") == "lineage_ref_v1"
    assert lr.get("input_hash") == saved["versions"]["input_hash"]
    assert "P4_normalized" in (lr.get("fields") or {})
    assert (tmp_path / f"{rid}.json").is_file()
    assert (tmp_path / f"{rid}.md").is_file()

    try:
        store.save_run(payload)
        raised = False
    except store.RunExistsError:
        raised = True
    assert raised is True


def test_list_runs_exposes_repro_and_summary_fields(tmp_path, monkeypatch):
    monkeypatch.setenv("VIBE_VALUATION_RUNS_DIR", str(tmp_path))
    rid = "val_20261203T120000Z_abcd1234"
    payload = {
        "run_id": rid,
        "symbol": "002815",
        "valuation_date": "2026-12-03",
        "data_cutoff_date": "2026-12-01",
        "compute_status": "SUCCESS",
        "review_status": "DRAFT",
        "created_at": "2026-12-03T12:00:00Z",
        "company": {"name": "崇达技术"},
        "company_type": {"primary": "稳定成熟型"},
        "data_quality": {"status": "WARN"},
        "profit": {"P4_normalized": 3.88e8},
        "valuations": {
            "PE": {
                "status": "PASS",
                "scenarios": {"base": {"equity_value": 6.99e9}},
            }
        },
        "cross_validation": {
            "primary": {"model_code": "PE", "equity_value": 6.99e9}
        },
        "reverse": {"expectation_gap": "预期偏高"},
        "versions": {
            "model_version": "1.0.0",
            "parameter_version": "2026.12",
            "parameter_hash": "c30e6e4044b43cc3915f9e46801ca5ed",
        },
    }
    store.save_run(payload)
    items = store.list_runs(limit=10)
    assert items
    row = next(x for x in items if x["run_id"] == rid)
    assert row["data_cutoff_date"] == "2026-12-01"
    assert row["P4_normalized"] == 3.88e8
    assert row["primary_equity"] == 6.99e9
    assert row["expectation_gap"] == "预期偏高"
    assert row["data_quality_status"] == "WARN"
    assert row["company_type"] == "稳定成熟型"
    assert row["parameter_version"] == "2026.12"
    assert row["parameter_hash"] == "c30e6e4044b4"
    assert row["model_version"] == "1.0.0"


def test_liquidity_does_not_alter_p4():
    from quant.valuation.liquidity import (
        assert_liquidity_does_not_touch_profit,
        build_market_liquidity,
    )

    profit = {"P4_normalized": 100.0, "P1_reported": 90.0}
    liq = build_market_liquidity(
        {"close": 10.0, "amount": 1e8, "volume": 1e6},
        float_shares=1e8,
    )
    assert liq["affects_fundamental_value"] is False
    assert liq["liquidity_band"] in ("thin", "normal", "liquid")
    assert_liquidity_does_not_touch_profit(profit, dict(profit))
