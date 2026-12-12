"""回放包：固定 bars+fund+context 金样本，CI 锁 rule_version 与冲突/峰迁移结论。"""
from __future__ import annotations

import json
from pathlib import Path

from quant.analysis.main_force_behavior import (
    INTENT_FLAG,
    analyze_main_force_behavior,
    apply_layer_adjustments,
)
from tests.quant.analysis.test_main_force_behavior import (
    _distribution,
    _scramble,
    _trend_up,
)

_FIXTURE_DIR = (
    Path(__file__).resolve().parents[2] / "fixtures" / "main_force_replay"
)
_FIXTURE = _FIXTURE_DIR / "conflict_day_v1.json"
_PEAK_FIXTURE = _FIXTURE_DIR / "peak_migration_day_v1.json"


def _conflict_pack_inputs():
    day = _distribution(28)
    for b in day:
        b.pop("datetime", None)
        b["turnover"] = 4.0
        b["amount"] = 2e9
        b["float_mv"] = 3e10
        b["pct_chg"] = -1.2
    funds = []
    for i in range(8):
        funds.append({
            "trade_date": day[-(8 - i)]["date"],
            "super_inflow": -5e7,
            "big_inflow": -2e7,
            "mid_inflow": 1e6,
            "small_inflow": 3e6,
            "change_pct": -1.5,
            "amount": 2e9,
        })
    ctx = {
        "code": "600519",
        "zt_history": [{"date": "2026-01-01", "lbts": 1}],
        "on_ladder": False,
        "theme_heat": 40,
        "board_rank_pct": 0.15,
        "theme_fund_flow": -0.8,
        "theme_summary": "回放冲突题材",
    }
    bars = {
        "1d": day,
        "60m": _distribution(24),
        "30m": _distribution(28),
        "15m": _scramble(32),
        "5m": _scramble(40),
    }
    return bars, funds, ctx


def test_conflict_day_golden_snapshot_locked():
    fixture = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    exp = fixture["expected"]
    bars, funds, ctx = _conflict_pack_inputs()

    out1 = analyze_main_force_behavior(
        fixture["code"], bars_by_tf=bars, fund_rows=funds, context=ctx,
    )
    out2 = analyze_main_force_behavior(
        fixture["code"], bars_by_tf=bars, fund_rows=funds, context=ctx,
    )

    assert out1["rule_version"] == exp["rule_version"]
    assert out1["version"] == exp["version"]
    assert out1["intent_flag"] == exp["intent_flag"] == INTENT_FLAG
    assert out1["primary_behavior"] == exp["primary_behavior"]
    note = (out1.get("agreement") or {}).get("conflict_note") or ""
    assert exp["conflict_note_contains"] in note
    if exp.get("conflict_class"):
        assert (out1.get("agreement") or {}).get("conflict_class") == exp["conflict_class"]

    tf_beh = {
        k: (out1["timeframes"].get(k) or {}).get("behavior")
        for k in exp["tf_behaviors"]
    }
    assert tf_beh == exp["tf_behaviors"]

    rules = [a.get("rule") for a in (out1.get("adjustments") or [])]
    for need in exp["adjustment_rules_contains"]:
        assert need in rules

    layer_st = {
        k: (v or {}).get("status")
        for k, v in (out1.get("layers") or {}).items()
        if isinstance(v, dict)
    }
    assert layer_st == exp["layer_status"]
    assert (out1["layers"].get("context") or {}).get("board_rank_pct") == exp["board_rank_pct"]
    assert (out1["layers"].get("microstructure") or {}).get("status") == exp["micro_status"]

    # 幂等：同输入两次完全一致的锁字段
    assert out1["primary_behavior"] == out2["primary_behavior"]
    assert out1["confidence"] == out2["confidence"]
    assert out1["rule_version"] == out2["rule_version"]
    assert (out1.get("agreement") or {}).get("conflict_note") == (
        (out2.get("agreement") or {}).get("conflict_note")
    )
    assert [a.get("rule") for a in out1.get("adjustments") or []] == [
        a.get("rule") for a in out2.get("adjustments") or []
    ]
    assert (out1.get("trajectory") or {}).get("path_text") == (
        (out2.get("trajectory") or {}).get("path_text")
    )


def test_sire_adapter_layer_digest_aligns_with_layers(monkeypatch):
    from quant.services.stock_research.adapters.main_force import (
        _layer_digest,
        project_main_force,
    )
    from quant.services.stock_research.enrich_verdict import enrich_final_verdict

    bars, funds, ctx = _conflict_pack_inputs()
    raw = analyze_main_force_behavior(
        "600519", bars_by_tf=bars, fund_rows=funds, context=ctx,
    )

    def fake_analyze(code, **kwargs):
        return raw

    monkeypatch.setattr(
        "quant.analysis.main_force_behavior.analyze_main_force_behavior",
        fake_analyze,
    )
    mf = project_main_force("600519", theme_ctx=ctx)
    assert mf["ok"] is True
    assert mf["primary_behavior"] == "出货"
    assert mf["conflict_note"]
    assert mf["timeframes"]["1d"] == "出货"
    assert mf["timeframes"]["5m"] == "抢筹"
    digest = mf.get("layer_digest") or {}
    assert "capital" in digest
    assert "turnover" in digest
    assert "context" in digest
    # digest 与直接从 layers 提取一致
    assert digest == _layer_digest(raw.get("layers"))

    fv = enrich_final_verdict({"facts": []}, main_force=mf)
    assert fv.get("main_force_conflict")
    assert fv.get("main_force_timeframes", {}).get("1d") == "出货"
    assert fv.get("main_force_layer_digest", {}).get("capital")
    assert fv.get("main_force_layers", {}).get("capital_flow") == "ok"
    texts = [f.get("text") for f in fv["facts"] if isinstance(f, dict)]
    assert any("分周期" in (t or "") for t in texts)
    assert any("资金" in (t or "") for t in texts)


def _peak_migration_pack_inputs():
    bars = _trend_up(40)
    for i, b in enumerate(bars):
        b["turnover"] = 2.0 + i * 0.05
        b["float_mv"] = 2e10
        b["amount"] = b["volume"] * b["close"]
    funds = []
    for i in range(8):
        funds.append({
            "trade_date": bars[-(8 - i)]["date"],
            "super_inflow": 8e7,
            "big_inflow": 3e7,
            "mid_inflow": -2e7,
            "small_inflow": -1e7,
            "change_pct": 1.0,
            "amount": 1e9,
        })
    last = bars[-1]["date"]
    price = bars[-1]["close"]
    m5 = []
    for hh, mm, ret, vol in (
        (9, 35, -0.01, 3000),
        (9, 45, -0.005, 2500),
        (10, 30, 0.002, 1500),
        (14, 0, 0.001, 1600),
        (14, 40, 0.012, 9000),
        (14, 55, 0.008, 11000),
    ):
        o, c = price, price * (1 + ret)
        m5.append({
            "date": last,
            "datetime": f"{last} {hh:02d}:{mm:02d}:00",
            "open": o,
            "high": max(o, c) + 0.02,
            "low": min(o, c) - 0.02,
            "close": c,
            "volume": vol,
            "amount": vol * c,
        })
        price = c
    pack = {
        "1d": bars,
        "60m": _trend_up(24),
        "30m": _trend_up(28),
        "15m": _trend_up(32),
        "5m": m5,
    }
    return pack, funds, {}


def test_peak_migration_day_golden_snapshot_locked():
    fixture = json.loads(_PEAK_FIXTURE.read_text(encoding="utf-8"))
    exp = fixture["expected"]
    bars, funds, ctx = _peak_migration_pack_inputs()
    out1 = analyze_main_force_behavior(
        fixture["code"], bars_by_tf=bars, fund_rows=funds, context=ctx,
    )
    out2 = analyze_main_force_behavior(
        fixture["code"], bars_by_tf=bars, fund_rows=funds, context=ctx,
    )
    assert out1["rule_version"] == exp["rule_version"]
    assert out1["version"] == exp["version"]
    assert out1["intent_flag"] == INTENT_FLAG
    assert out1["primary_behavior"] == exp["primary_behavior"]
    chip = out1["layers"]["chip_model"]
    assert chip.get("status") == exp["chip_model_status"]
    assert chip.get("phase") == exp["chip_phase"]
    assert chip.get("source") == "cyq_v1"
    sess = out1["layers"]["session_flow"]
    assert sess.get("status") == exp["session_flow_status"]
    assert sess.get("tail_thrust_proxy") is exp["tail_thrust_proxy"]
    rules = [a.get("rule") for a in (out1.get("adjustments") or [])]
    for need in exp["adjustment_rules_contains"]:
        assert need in rules
    tf_beh = {
        k: (out1["timeframes"].get(k) or {}).get("behavior")
        for k in exp["tf_behaviors"]
    }
    assert tf_beh == exp["tf_behaviors"]
    layer_st = {
        k: (v or {}).get("status")
        for k, v in (out1.get("layers") or {}).items()
        if isinstance(v, dict)
    }
    assert layer_st == exp["layer_status"]
    assert out1["primary_behavior"] == out2["primary_behavior"]
    assert [a.get("rule") for a in out1.get("adjustments") or []] == [
        a.get("rule") for a in out2.get("adjustments") or []
    ]


def test_chip_distribute_conflicts_with_rally_when_climax():
    """峰/阶段冲突：价量拉升 + CYQ distribute + 天量 → 改出货。"""
    behavior, conf, adj = apply_layer_adjustments(
        "拉升",
        "中",
        capital={"status": "ok", "price_fund_div": "none", "main_pos_streak": 1},
        turnover={
            "status": "ok",
            "climax_turnover": True,
            "close_loc": 0.6,
            "amt_price_div": False,
        },
        context={"status": "ok", "near_limit": False},
        chip_model={
            "status": "ok",
            "phase": "distribute",
            "slope_pct": -0.01,
            "source": "cyq_v1",
        },
    )
    assert behavior == "出货"
    rules = [a.get("rule") for a in adj]
    assert "chip_phase_dist" in rules
    assert conf in ("低", "中", "高")
