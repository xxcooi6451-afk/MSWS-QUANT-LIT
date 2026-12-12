"""C16-2：预测误差与分组指标。"""
from __future__ import annotations

from quant.valuation.forecast_errors import (
    evaluate_forecast_errors,
    filter_records,
)


def test_strict_excludes_pit_incomplete():
    records = [
        {
            "symbol": "A",
            "predicted": 100,
            "actual": 90,
            "pit_status": "PIT_OK",
            "backtest_eligibility": "STRICT",
            "bucket": "成长制造",
        },
        {
            "symbol": "B",
            "predicted": 100,
            "actual": 80,
            "pit_status": "PIT_INCOMPLETE",
            "backtest_eligibility": "EXCLUDED_PIT_INCOMPLETE",
            "bucket": "周期制造",
        },
    ]
    filtered = filter_records(records, tier="STRICT")
    assert len(filtered) == 1
    assert filtered[0]["symbol"] == "A"


def test_evaluate_mae_mape_by_bucket():
    records = [
        {
            "symbol": "A",
            "predicted": 110,
            "actual": 100,
            "bucket": "消费",
            "horizon": "Y1",
            "pit_status": "PIT_OK",
            "backtest_eligibility": "STRICT",
        },
        {
            "symbol": "B",
            "predicted": 80,
            "actual": 100,
            "bucket": "周期",
            "horizon": "Y1",
            "pit_status": "PIT_OK",
            "backtest_eligibility": "STRICT",
        },
    ]
    out = evaluate_forecast_errors(records, tier="STRICT")
    assert out["used_n"] == 2
    assert out["summary"]["status"] == "PASS"
    assert out["summary"]["overall"]["n"] == 2
    assert abs(out["summary"]["overall"]["mae"] - 15.0) < 1e-9
    assert "消费" in out["summary"]["by_bucket"]
    assert "周期" in out["summary"]["by_bucket"]
