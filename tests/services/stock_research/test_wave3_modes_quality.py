"""SIRE 浪 3：模式策略 / 质量指标 / 异步深研任务。"""
from __future__ import annotations

from quant.services.factor_mining import MiningTaskManager
from quant.services.stock_research.deep_run import StockDeepResearchService
from quant.services.stock_research.modes import mode_policy, normalize_mode
from quant.services.stock_research.quality import (
    compute_research_quality,
    export_research_json,
    export_research_markdown,
)
from quant.services.stock_research.schema import validate_role_citations


def test_normalize_mode_and_policy():
    assert normalize_mode("QUICK") == "quick"
    assert normalize_mode(None) == "standard"
    assert mode_policy("quick")["allow_llm"] is False
    assert mode_policy("quick")["persist_hypothesis"] is False
    assert mode_policy("deep")["deep_conflict_pass"] is True
    assert mode_policy("deep")["citation_gate"] is True
    try:
        normalize_mode("turbo")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_citation_gate_partial_without_support():
    card = {
        "role": "market",
        "stance": "positive",
        "supporting_evidence_ids": [],
        "execution_status": "ACTIVATED",
    }
    assert validate_role_citations(card) == "PARTIAL"
    card["supporting_evidence_ids"] = ["ev_1"]
    assert validate_role_citations(card) == "COMPLETED"


def test_quality_metrics_and_markdown():
    payload = {
        "symbol": "600519",
        "research_mode": "standard",
        "final_verdict": {
            "headline": "中性观察",
            "facts": [
                {"text": "现价 11.00", "evidence_id": "ev_snap"},
                {"text": "无溯源字符串"},
            ],
            "data_gaps": ["估值缺失"],
            "skipped_roles": [{"role": "quant_ml", "skip_reason": "NOT_APPLICABLE"}],
        },
        "data_quality": {
            "bars": {"status": "ok"},
            "news": {"status": "stale"},
        },
        "research_intelligence": {
            "routing": {
                "llm_mode": "rule_only",
                "llm_calls_allowed": 0,
                "role_cards": [
                    {
                        "role": "risk",
                        "execution_status": "PARTIAL",
                        "opposing_evidence_ids": [],
                        "data_gaps": ["opposing_evidence_missing"],
                    }
                ],
                "skipped_roles": [],
            },
            "stock_hypothesis": {
                "status": "INVALIDATED",
                "reconcile": {"checks": [{"result": "TRIGGERED"}]},
                "thesis": "站上MA20",
                "invalidation": "跌破MA20",
                "hypothesis_id": "shyp_x",
            },
            "opposing_evidence_note": "反向证据缺失",
        },
        "sire": {"mode": "standard"},
    }
    q = compute_research_quality(payload)
    assert q["metrics"]["facts_total"] == 2
    assert q["metrics"]["facts_traced"] == 1
    assert q["metrics"]["fact_traceability_rate"] == 0.5
    assert q["metrics"]["pit_violation_count"] == 1
    assert q["metrics"]["no_evidence_block_count"] >= 1
    assert q["metrics"]["hypothesis_reconcile_covered"] is True
    assert q["metrics"]["skip_reason_distribution"].get("NOT_APPLICABLE") == 1
    md = export_research_markdown(payload)
    assert "600519" in md
    assert "可核对事实" in md
    assert "研究输出 ≠ 交易指令" in md
    js = export_research_json(payload)
    assert js["schema_version"] == "research_export_v1"
    assert js["symbol"] == "600519"
    assert js["quality"]["metrics"]["facts_total"] == 2
    assert "交易指令" in js["disclaimer"]


def test_deep_async_service_completes(tmp_path, monkeypatch):
    monkeypatch.setenv("SIRE_MERGE_MAIN_FORCE", "0")  # 避免实盘 StockDB
    mgr = MiningTaskManager(storage_path=tmp_path / "tasks.json")

    def sync_worker(cb):
        cb()

    def bars_fn(_code, _start, _end):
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
                "volume": 1_000_000,
            })
        return out

    svc = StockDeepResearchService(task_manager=mgr, worker=sync_worker)
    task_id = svc.submit(
        "600519",
        mode="deep",
        llm_enabled=False,
        bars_fn=bars_fn,
        theme_ctx={},
    )
    task = svc.get(task_id)
    assert task is not None
    assert task["status"] == "completed"
    assert task["input_params"]["engine"] == "research"
    result = task["result"]
    assert result["ok"] is True or "research" in result
    research = result.get("research") or {}
    assert research.get("research_mode") == "deep"
    assert "research_quality" in research or "quality" in result
