"""Replayable challenger reports and fail-closed rollout gates."""

import builtins
import json

import pandas as pd
import pytest

from quant.factors.mining.lightgbm.benchmark import BenchmarkResult
from quant.factors.mining.lightgbm.reporting import (
    evaluate_promotion_gate,
    write_challenger_report,
)


def _result():
    index = pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2025-01-02"), "A")], names=["date", "symbol"]
    )
    return BenchmarkResult(
        predictions={"ridge": pd.Series([0.1], index=index, name="ridge")},
        metrics={"ridge": {
            "rank_ic_mean": 0.1,
            "rank_icir": 0.2,
            "quantile_spread_mean": 0.01,
            "selection_turnover": 0.3,
            "estimated_net_quantile_spread": 0.009,
            "n_dates": 1,
        }},
        manifest={
            "data_fingerprint": "abc123",
            "folds": [],
            "models": ("ridge",),
        },
    )


def test_report_writes_manifest_oof_predictions_and_html(tmp_path):
    outputs = write_challenger_report(
        _result(),
        tmp_path,
        backtest_results={"ridge": {"total_return": 0.02, "max_drawdown": -0.01}},
        backtest_contract={
            "engine": "quant.backtest",
            "enforce_t1": True,
            "costs_included": True,
        },
    )

    manifest = json.loads(outputs["manifest"].read_text(encoding="utf-8"))
    assert manifest["rollout"]["status"] == "pending"
    assert manifest["rollout"]["observed_trading_days"] == 0
    assert manifest["backtest"]["ridge"]["total_return"] == 0.02
    assert "abc123" in outputs["html"].read_text(encoding="utf-8")
    assert len(pd.read_csv(outputs["predictions"]["ridge"])) == 1


def test_promotion_gate_requires_observation_and_every_business_gate():
    pending = evaluate_promotion_gate({})
    assert pending["eligible"] is False
    assert pending["reasons"]

    complete = evaluate_promotion_gate({
        "rollout": {
            "observed_trading_days": 20,
            "required_trading_days": 20,
            "gates": {
                "statistical": True,
                "net_value": True,
                "capacity": True,
                "resources": True,
                "operations": True,
            },
        },
    })
    assert complete == {"eligible": True, "reasons": []}


def test_report_rejects_backtests_without_explicit_t1_and_costs(tmp_path):
    with pytest.raises(ValueError, match=r"T\+1|cost"):
        write_challenger_report(
            _result(),
            tmp_path,
            backtest_results={"ridge": {"total_return": 0.02}},
            backtest_contract={"engine": "quant.backtest"},
        )


def test_pdf_falls_back_to_reportlab_without_weasyprint_system_libraries(
    tmp_path, monkeypatch
):
    pytest.importorskip("reportlab")
    original_import = builtins.__import__

    def no_weasyprint(name, *args, **kwargs):
        if name == "weasyprint":
            raise OSError("missing libgobject")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_weasyprint)

    outputs = write_challenger_report(_result(), tmp_path, write_pdf=True)

    assert outputs["pdf"].read_bytes().startswith(b"%PDF")
