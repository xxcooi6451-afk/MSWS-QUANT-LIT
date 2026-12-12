"""C16-2：预测误差与分组汇总。"""
from __future__ import annotations

from quant.valuation.backtest_metrics import (
    evaluate_observations,
    profit_errors,
    render_error_report,
    valuation_band_metrics,
    write_error_report,
)


def test_profit_errors_skip_mape_when_actual_near_zero():
    out = profit_errors(1e7, 0.0, epsilon=1e6)
    assert out["ok"] is True
    assert out["mape_applicable"] is False
    assert out["mape"] is None
    assert out["absolute_error"] == 1e7
    assert out["smape"] is not None


def test_direction_and_smape():
    out = profit_errors(100.0, 80.0, epsilon=1.0)
    assert out["direction_hit"] is True
    assert abs(out["smape"] - (2 * 20 / 180)) < 1e-9
    assert out["mape_applicable"] is True


def test_band_coverage():
    ok = valuation_band_metrics(
        actual_equity=1.2e9, bear=1e9, base=1.1e9, bull=1.3e9
    )
    assert ok["coverage"] is True
    miss = valuation_band_metrics(
        actual_equity=2e9, bear=1e9, base=1.1e9, bull=1.3e9
    )
    assert miss["coverage"] is False


def test_evaluate_groups_and_skips_non_strict():
    obs = [
        {
            "symbol": "A",
            "bucket": "稳定消费",
            "tier": "STRICT",
            "forecast_profit": 1.0e8,
            "actual_profit": 0.9e8,
            "equity_bear": 1e9,
            "equity_base": 1.2e9,
            "equity_bull": 1.4e9,
            "actual_equity": 1.15e9,
        },
        {
            "symbol": "B",
            "bucket": "周期制造",
            "tier": "STRICT",
            "forecast_profit": 5e7,
            "actual_profit": 8e7,
            "equity_bear": 4e8,
            "equity_base": 5e8,
            "equity_bull": 6e8,
            "actual_equity": 7e8,
        },
        {
            "symbol": "C",
            "bucket": "成长制造",
            "tier": "EXCLUDED",
            "forecast_profit": 1e8,
            "actual_profit": 1e8,
        },
    ]
    res = evaluate_observations(obs, strict_only=True)
    assert res["n_scored"] == 2
    assert res["n_skipped"] == 1
    assert "稳定消费" in res["by_bucket"]
    assert "周期制造" in res["by_bucket"]
    assert res["overall"]["n"] == 2
    md = render_error_report(res)
    assert "回测误差报告（C16-2）" in md
    assert "分组（bucket）" in md


def test_write_error_report_pair(tmp_path):
    res = evaluate_observations(
        [
            {
                "symbol": "X",
                "bucket": "金融",
                "tier": "STRICT",
                "forecast_profit": 2e8,
                "actual_profit": 2.2e8,
            }
        ]
    )
    path = write_error_report(res, tmp_path / "err.md")
    assert path.is_file()
    assert path.with_suffix(".json").is_file()
    assert "金融" in path.read_text(encoding="utf-8")
