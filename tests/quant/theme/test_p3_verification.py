"""P3：多周期验证 + 归因。"""
from __future__ import annotations

from quant.theme.services.p3_verify import run_verification_bundle
from quant.theme.verification.attribution import attribute_verification
from quant.theme.verification.multi_horizon import (
    run_multi_horizon_verification,
    verify_mainline_judgement,
    verify_theme_judgement,
)


def test_theme_and_mainline_horizons():
    asof = {
        "theme_id": "THM_T",
        "theme_name": "算力",
        "daily_heat_score": 70,
        "persistence_score": 60,
        "zt_count": 5,
        "mainline": {"mainline_level": "CONFIRMED", "lifecycle": "FERMENT"},
    }
    # H1 仍强；H3 变弱 → 确认可能过早
    futures = [
        {"daily_heat_score": 65, "persistence_score": 55, "zt_count": 4, "mainline": {"mainline_level": "CONFIRMED"}},
        {"daily_heat_score": 30, "persistence_score": 25, "zt_count": 1, "mainline": {"mainline_level": "DECLINING"}},
        {"daily_heat_score": 20, "persistence_score": 20, "zt_count": 0, "mainline": {"mainline_level": "ENDED"}},
        {"daily_heat_score": 15, "persistence_score": 10, "zt_count": 0, "mainline": {"mainline_level": "ENDED"}},
    ]
    t1 = verify_theme_judgement(asof, futures[0], horizon=1)
    assert t1["status"] == "DONE"
    assert t1["passed"] is True

    m3 = verify_mainline_judgement(asof, futures[2], horizon=3)
    assert m3["status"] == "DONE"
    # CONFIRMED + 后续弱 → not_premature 失败
    assert any(
        c["name"] == "not_premature" and c["pass"] is False for c in m3["checks"]
    )

    bundle = run_multi_horizon_verification(
        asof="2026-12-01",
        asof_theme=asof,
        future_themes=futures,
        candidates=[
            {
                "candidate_id": "CAD_X",
                "stock_code": "600519",
                "relative_strength": 70,
                "invalidation_condition": "断板",
                "confirmation_condition": "回封",
            }
        ],
        future_stocks_by_horizon={
            1: {"600519": {"relative_strength": 60, "pct_chg": 2}},
            3: {"600519": {"relative_strength": 40, "pct_chg": -5, "invalidated": True}},
        },
        asof_risk={"level": "NORMAL"},
        future_markets=[
            {"market_state": "EXPANSION"},
            {"market_state": "RETREAT"},
            {"market_state": "RETREAT"},
            {"market_state": "CHAOTIC"},
        ],
        horizons=(1, 3, 5, 10),
    )
    assert bundle["n_done"] > 0
    attr = attribute_verification(
        bundle,
        market_asof={"market_state": "EXPANSION"},
        market_future={"market_state": "RETREAT"},
    )
    codes = {a["code"] for a in attr["attributions"]}
    assert "MARKET_REGIME_CHANGE" in codes
    assert codes & {
        "THEME_TIMING_ERROR",
        "THEME_DIRECTION_ERROR",
        "STOCK_SELECTION_ERROR",
        "EXECUTION_CONDITION_ERROR",
        "STRUCTURE_IDENTIFICATION_ERROR",
    }


def test_dual_track_and_daily_report():
    from quant.theme.services.daily_report import build_daily_theme_report
    from quant.theme.services.dual_track import compare_dual_track

    radar = {
        "asof": "2026-12-03",
        "fund_ready": True,
        "zt_count": 40,
        "max_lbts": 3,
        "themes": [
            {
                "label": "算力",
                "score": 80,
                "zt_count": 4,
                "max_lbts": 3,
                "streak": 3,
                "stocks": [
                    {
                        "code": "600519",
                        "lbts": 3,
                        "amount_wan": 90000,
                        "first_limit_rank": 1,
                        "pct_chg": 10,
                        "turnover_pct": 10,
                    }
                ],
            }
        ],
    }
    dual = compare_dual_track(radar)
    assert dual["n"] >= 1
    assert "disclaimer" in dual
    report = build_daily_theme_report(radar)
    assert report["summary"]["asof"] == "2026-12-03"
    assert "mainlines" in report
    assert report["disclaimer"]


def test_verification_bundle_envelope(tmp_path, monkeypatch):
    monkeypatch.setenv("VIBE_THEME_MASTER_DB", str(tmp_path / "tm.sqlite"))
    ledger = tmp_path / "samples.jsonl"
    monkeypatch.setenv("VIBE_THEME_VERIFY_SAMPLES", str(ledger))
    env = run_verification_bundle(
        asof="2026-12-01",
        asof_theme={
            "theme_id": "THM_T",
            "daily_heat_score": 50,
            "persistence_score": 50,
            "zt_count": 2,
            "mainline": {"mainline_level": "CANDIDATE"},
        },
        future_themes=[
            {"daily_heat_score": 48, "persistence_score": 49, "zt_count": 2},
            {"daily_heat_score": 45, "persistence_score": 40, "zt_count": 1},
            {"daily_heat_score": 40, "persistence_score": 35, "zt_count": 1},
            {"daily_heat_score": 30, "persistence_score": 30, "zt_count": 0},
        ],
        record=True,
    )
    assert env["ok"] is True
    assert env["data"]["verification"]["pass_rate"] is not None
    assert "attribution" in env["data"]
    assert env["data"].get("sample_ledger") is True
    assert ledger.is_file()


def test_long_sample_reconciliation_report(tmp_path, monkeypatch):
    from quant.theme.verification.sample_report import (
        append_sample_ledger,
        build_long_sample_report,
        build_report_from_ledger,
        compact_verification_sample,
    )

    asof = {
        "theme_id": "THM_T",
        "theme_name": "算力",
        "daily_heat_score": 70,
        "persistence_score": 60,
        "zt_count": 5,
        "mainline": {"mainline_level": "CONFIRMED", "lifecycle": "FERMENT"},
    }
    futures = [
        {"daily_heat_score": 65, "persistence_score": 55, "zt_count": 4, "mainline": {"mainline_level": "CONFIRMED"}},
        {"daily_heat_score": 30, "persistence_score": 25, "zt_count": 1, "mainline": {"mainline_level": "DECLINING"}},
        {"daily_heat_score": 20, "persistence_score": 20, "zt_count": 0, "mainline": {"mainline_level": "ENDED"}},
        {"daily_heat_score": 15, "persistence_score": 10, "zt_count": 0, "mainline": {"mainline_level": "ENDED"}},
    ]
    samples = []
    for i in range(5):
        bundle = run_multi_horizon_verification(
            asof=f"2026-11-{10 + i:02d}",
            asof_theme=asof,
            future_themes=futures,
            horizons=(1, 3, 5, 10),
        )
        samples.append(compact_verification_sample(bundle))
    report = build_long_sample_report(samples, min_samples=5)
    assert report["ready"] is True
    assert report["sample_n"] == 5
    assert report["overall_pass_rate"] is not None
    assert "1" in report["by_horizon"]
    assert report["horizon_coverage"]["1"]["samples_with_done"] >= 1

    ledger = tmp_path / "recon.jsonl"
    monkeypatch.setenv("VIBE_THEME_VERIFY_SAMPLES", str(ledger))
    for s in samples:
        append_sample_ledger(s, path=ledger)
    from_ledger = build_report_from_ledger(path=ledger, min_samples=5)
    assert from_ledger["ledger_n"] == 5
    assert from_ledger["ready"] is True
