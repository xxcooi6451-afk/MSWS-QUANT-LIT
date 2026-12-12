"""SIRE 浪 1：run_research_once 兼容旧字段 + 透出 evidence_bundle。"""
from __future__ import annotations

from quant.services.multi_role_research import run_research_once


def _bars(_code, _start, _end):
    from datetime import date, timedelta

    start = date(2026, 9, 1)
    out = []
    px = 10.0
    for i in range(40):
        d = start + timedelta(days=i)
        px += 0.05
        out.append({
            "date": d.isoformat(),
            "open": px - 0.1,
            "high": px + 0.2,
            "low": px - 0.2,
            "close": px,
            "volume": 1_000_000 + i * 1000,
        })
    return out


def test_run_research_once_keeps_legacy_keys_and_adds_bundle(monkeypatch):
    monkeypatch.setenv("SIRE_EVIDENCE_PROJECTION", "1")
    monkeypatch.setenv("SIRE_MERGE_MAIN_FORCE", "0")  # 避免依赖 StockDB
    monkeypatch.setenv("SIRE_MERGE_VALUATION", "1")

    from quant.data.research.base import ProviderResult
    from quant.services import research_context as rc

    def _fund(*_a, **_k):
        return ProviderResult(
            status="ok",
            data={"pe": 15.0, "pb": 1.8, "report_date": "2026-06-30"},
            observed_at="2026-06-30",
        )

    def _empty(*_a, **_k):
        return ProviderResult(status="empty", data=None)

    # dataclass 默认已绑定原函数：直接替换 ResearchProviders 字段默认
    monkeypatch.setattr(rc.ResearchProviders, "news", _empty)
    monkeypatch.setattr(rc.ResearchProviders, "fundamentals", _fund)
    monkeypatch.setattr(rc.ResearchProviders, "macro", _empty)
    monkeypatch.setattr(
        rc.ResearchProviders, "factors",
        lambda *_a, **_k: ProviderResult(status="empty", data=None),
    )

    payload = run_research_once(
        "600519",
        bars_fn=_bars,
        theme_ctx={},  # 独立票
    )
    for key in (
        "ok", "status", "symbol", "case", "tracks", "hypothesis",
        "stock_snapshot", "final_verdict", "strategy_playbook", "report",
    ):
        assert key in payload

    fv = payload["final_verdict"]
    assert isinstance(fv, dict)
    assert "facts" in fv
    if fv.get("facts"):
        first = fv["facts"][0]
        assert isinstance(first, (str, dict))
        if isinstance(first, dict):
            assert "text" in first

    assert "evidence_bundle" in payload
    assert payload["sire"]["enriched"] is True
    assert fv.get("theme_skip_reason") == "NOT_APPLICABLE"
    # 浪 2：research_intelligence
    ri = payload.get("research_intelligence") or {}
    assert ri.get("schema_version") == "2.0"
    assert "routing" in ri or "profile" in ri
    assert "stock_hypothesis" in ri
    assert fv.get("hypothesis_status")
    for sk in fv.get("skipped_roles") or []:
        assert sk.get("skip_reason")
    # 浪 3：模式 + 质量
    assert payload.get("research_mode") in ("quick", "standard", "deep")
    rq = payload.get("research_quality") or {}
    assert "metrics" in rq
    # 产品终局六段
    dossier = fv.get("dossier") or {}
    assert dossier.get("schema_version") == "dossier_card_v1"
    assert fv.get("core_conflict")
    assert len(dossier.get("key_facts") or []) <= 3
    assert len(dossier.get("counter_evidence") or []) <= 2
    assert len(dossier.get("watch_vars") or []) == 3
    assert "禁止当指令" in str(fv.get("trade_boundary") or "")


def test_sire_enrich_failure_keeps_baseline(monkeypatch):
    monkeypatch.setenv("SIRE_EVIDENCE_PROJECTION", "1")
    monkeypatch.setenv("SIRE_MERGE_MAIN_FORCE", "0")
    monkeypatch.setenv("SIRE_MERGE_VALUATION", "0")

    def boom(*_a, **_k):
        raise RuntimeError("projection boom")

    monkeypatch.setattr(
        "quant.services.stock_research.evidence_projection.collect_stock_evidence",
        boom,
    )

    payload = run_research_once("600519", bars_fn=_bars, theme_ctx={"theme_name": "白酒"})
    assert "final_verdict" in payload
    assert payload["sire"].get("enriched") is False
    assert payload.get("evidence_bundle") == {}
