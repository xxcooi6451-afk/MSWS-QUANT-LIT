"""SIRE 主力适配器：StockDB 多周期优先，日线降级；冲突/分周期透出。"""
from __future__ import annotations

from quant.services.stock_research.adapters.main_force import project_main_force
from quant.services.stock_research.enrich_verdict import enrich_final_verdict
from quant.services.stock_research.evidence_projection import collect_stock_evidence


def _stockdb_ok_payload():
    return {
        "ok": True,
        "status": "ok",
        "primary_behavior": "加仓",
        "confidence": "中",
        "summary": "日线加仓，分钟共振",
        "intent_flag": "NOT_REAL_INTENT",
        "data_source": "stockdb",
        "rule_version": "u5_trajectory_v1",
        "agreement": {"conflict_note": "日线偏多而微观放量回落：关注短线兑现压力"},
        "timeframes": {
            "1d": {"status": "ok", "behavior": "加仓"},
            "60m": {"status": "ok", "behavior": "洗盘"},
            "5m": {"status": "ok", "behavior": "出货"},
        },
        "layers": {
            "price_volume": {"status": "ok"},
            "capital_flow": {
                "status": "ok",
                "main_pos_streak": 3,
                "mrs_proxy": 2.1,
                "fund_accel": 0.4,
                "jumbo_share": 0.3,
                "price_fund_div": "none",
            },
            "turnover_chip": {
                "status": "ok",
                "turnover": 3.2,
                "float_mv_bucket": "mid",
            },
            "context": {
                "status": "ok",
                "theme_heat": 55,
                "board_rank_pct": 0.4,
                "theme_summary": "白酒",
            },
            "microstructure": {"status": "skipped"},
        },
        "trajectory": {"path_text": "观望→加仓→加仓"},
        "adjustments": [{"rule": "capital_empty", "note": "资金层暂缺"}],
        "coverage": {"1d": 60, "60m": 40, "5m": 48, "note": ""},
        "disclaimer": "价量/资金行为推断≠真实主力意图，≠买卖建议",
    }


def test_project_prefers_stockdb_and_surfaces_conflict(monkeypatch):
    calls: list[dict] = []

    def fake_analyze(code, **kwargs):
        calls.append({"code": code, **kwargs})
        return _stockdb_ok_payload()

    monkeypatch.setattr(
        "quant.analysis.main_force_behavior.analyze_main_force_behavior",
        fake_analyze,
    )
    out = project_main_force(
        "600519",
        bars=[{"date": "2026-12-01", "close": 10.0}],
        theme_ctx={"theme_name": "白酒"},
    )
    assert out["ok"] is True
    assert out["primary_behavior"] == "加仓"
    assert out["conflict_note"]
    assert out["timeframes"]["1d"] == "加仓"
    assert out["timeframes"]["5m"] == "出货"
    assert out["layers_status"]["capital_flow"] == "ok"
    assert out["layer_digest"]["capital"].startswith("连续+3日")
    assert "MRS2.1" in out["layer_digest"]["capital"]
    assert "mid" in out["layer_digest"]["turnover"]
    assert "热度55" in out["layer_digest"]["context"]
    assert out["layer_digest"]["micro"] == "未加载"
    assert out["trajectory_path"] == "观望→加仓→加仓"
    assert calls and calls[0].get("bars_by_tf") is None  # 未用空分钟堵住


def test_project_falls_back_to_research_bars(monkeypatch):
    calls: list[dict] = []

    def fake_analyze(code, **kwargs):
        calls.append(kwargs)
        if kwargs.get("bars_by_tf") is None:
            return {
                "ok": False,
                "status": "empty",
                "error": "stockdb_not_ready",
                "primary_behavior": "观望",
                "confidence": "低",
                "summary": "StockDB 不可用",
                "coverage": {"1d": 0},
                "agreement": {},
                "timeframes": {},
                "layers": {},
                "trajectory": {},
                "adjustments": [],
            }
        return {
            "ok": True,
            "status": "partial",
            "primary_behavior": "观望",
            "confidence": "低",
            "summary": "仅日线可判",
            "intent_flag": "NOT_REAL_INTENT",
            "data_source": "injected",
            "agreement": {},
            "timeframes": {"1d": {"status": "ok", "behavior": "观望"}},
            "layers": {"price_volume": {"status": "ok"}},
            "trajectory": {},
            "adjustments": [],
            "coverage": {"1d": 20, "5m": 0, "note": "无分钟"},
        }

    monkeypatch.setattr(
        "quant.analysis.main_force_behavior.analyze_main_force_behavior",
        fake_analyze,
    )
    bars = [{"date": f"2026-11-{i:02d}", "close": 10 + i * 0.1} for i in range(1, 25)]
    out = project_main_force("600519", bars=bars)
    assert out["ok"] is True
    assert len(calls) == 2
    assert calls[0].get("bars_by_tf") is None
    assert calls[1]["bars_by_tf"]["1d"]
    assert "降级研究日线" in str((out.get("coverage") or {}).get("note") or "")


def test_enrich_and_evidence_carry_main_force_conflict():
    mf = {
        "ok": True,
        "primary_behavior": "出货",
        "confidence": "中",
        "intent_flag": "NOT_REAL_INTENT",
        "conflict_note": "日线偏出货而日内偏抢筹",
        "timeframes": {"1d": "出货", "5m": "抢筹"},
        "layers_status": {"capital_flow": "ok", "turnover_chip": "ok"},
        "layer_digest": {
            "capital": "连续+0日 MRS-1.2",
            "turnover": "4.0/small/天量",
            "context": "热度40 / 板块分位0.15",
            "micro": "未加载",
        },
        "trajectory_path": "加仓→出货",
        "rule_version": "u5_trajectory_v1",
        "data_source": "stockdb",
    }
    bundle = collect_stock_evidence(
        "600519",
        as_of="2026-12-02",
        context={"bars": [], "news": [], "fundamentals": {}, "macro": {}, "data_quality": {}},
        extras={"main_force": mf},
    )
    item = next(i for i in bundle["items"] if i["asset_id"] == "capital.main_force")
    assert item["value"]["conflict_note"]
    assert item["value"]["timeframes"]["1d"] == "出货"
    assert item["value"]["layer_digest"]["capital"]

    fv = enrich_final_verdict({"facts": []}, evidence_bundle=bundle, main_force=mf)
    texts = [f.get("text") for f in fv["facts"] if isinstance(f, dict)]
    assert any("主力行为 出货" in t for t in texts)
    assert any("分周期" in t for t in texts)
    assert any("资金" in t for t in texts)
    assert fv["main_force_conflict"] == "日线偏出货而日内偏抢筹"
    assert fv["main_force_trajectory"] == "加仓→出货"
    assert fv["main_force_timeframes"]["5m"] == "抢筹"
    assert fv["main_force_layer_digest"]["turnover"]
    assert fv["main_force_layers"]["capital_flow"] == "ok"
