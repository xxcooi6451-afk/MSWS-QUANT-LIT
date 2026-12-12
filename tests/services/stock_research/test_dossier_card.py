"""产品终局六段 dossier_card 契约。"""
from __future__ import annotations

from quant.services.stock_research.dossier_card import attach_dossier_card
from quant.services.stock_research.quality import export_research_markdown


def test_attach_dossier_card_six_sections():
    verdict = {
        "headline": "偏多观察",
        "action_zh": "观望不下单",
        "tradeable": False,
        "kill": "收盘跌破MA20=10.2",
        "facts": [
            {"text": "现价 11.00", "evidence_id": "ev_price"},
            {"text": "MA20 10.20", "evidence_id": "ev_bars"},
            {"text": "量比 1.30", "evidence_id": "ev_bars"},
            {"text": "PE 18.5"},
        ],
        "risks": ["宏观偏空"],
        "snapshot": {"current": 11.0, "ma20": 10.2, "vol_ratio": 1.3},
    }
    syn = {
        "bull_case": "price偏多（站上均线）",
        "bear_case": "macro偏空（流动性收紧）",
        "conflicts": [{"a": "price", "b": "macro", "detail": "price=positive vs macro=negative"}],
        "stock_snapshot": verdict["snapshot"],
        "strategy_playbook": {"action": "watch", "tradeable": False},
    }
    intel = {
        "contradictions": [{
            "type": "fact",
            "severity_level": "hard",
            "a": "price",
            "b": "macro",
            "detail": "price=positive vs macro=negative",
        }],
        "stock_hypothesis": {
            "verify_conditions": [
                {
                    "id": "kill_ma20",
                    "kind": "price_below",
                    "ref_field": "ma20",
                    "ref_value": 10.2,
                },
                {"id": "kill_vol", "kind": "vol_spike_with_break", "threshold": 1.5},
                {
                    "id": "metric_next_open",
                    "kind": "metric",
                    "metric": "next_open_premium",
                    "horizon_days": 1,
                },
            ],
            "invalidation": "收盘跌破MA20=10.2",
            "snapshot": verdict["snapshot"],
        },
        "routing": {"questions": ["均线支撑能否守住？"]},
    }
    out = attach_dossier_card(verdict, syn=syn, intelligence=intel)
    d = out["dossier"]
    assert d["schema_version"] == "dossier_card_v1"
    assert "事实冲突" in d["core_conflict"] or "vs" in d["core_conflict"]
    assert len(d["key_facts"]) == 3
    assert all(f.get("evidence_id") for f in d["key_facts"])
    assert len(d["counter_evidence"]) == 2
    assert "MA20" in d["invalidation"]
    assert len(d["watch_vars"]) == 3
    assert "禁止当指令" in d["trade_boundary"]
    assert out["core_conflict"] == d["core_conflict"]
    assert out["trade_boundary"] == d["trade_boundary"]


def test_attach_dossier_card_fallback_without_conflicts():
    out = attach_dossier_card(
        {
            "tradeable": False,
            "facts": [{"text": "现价 10"}],
            "snapshot": {"ma20": 9.5},
        },
        syn={"bull_case": "price偏多", "bear_case": "fundamentals偏空"},
        intelligence={},
    )
    d = out["dossier"]
    assert "多头" in d["core_conflict"] and "空头" in d["core_conflict"]
    assert d["counter_evidence"]
    assert len(d["watch_vars"]) == 3
    assert "观察态" in d["trade_boundary"]


def test_export_markdown_includes_dossier():
    md = export_research_markdown({
        "symbol": "600519",
        "final_verdict": {
            "headline": "偏多观察",
            "action_zh": "观望不下单",
            "tradeable": False,
            "confidence": 0.4,
            "facts": [{"text": "现价 11", "evidence_id": "ev1"}],
            "dossier": {
                "core_conflict": "多头「价」vs 空头「宏」",
                "key_facts": [{"text": "现价 11", "evidence_id": "ev1"}],
                "counter_evidence": ["宏观偏空"],
                "invalidation": "跌破MA20",
                "watch_vars": [{"label": "MA20", "trigger": "close < MA20"}],
                "trade_boundary": "观察态 · 门控未过 · 禁止当指令",
            },
        },
        "research_intelligence": {},
        "sire": {"mode": "quick"},
    })
    assert "产品终局" in md
    assert "核心矛盾" in md
    assert "交易边界" in md
    assert "禁止当指令" in md
