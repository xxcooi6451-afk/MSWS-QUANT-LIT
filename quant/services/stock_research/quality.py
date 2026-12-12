"""研究质量指标（先于收益仪表盘）。"""
from __future__ import annotations

from collections import Counter
from typing import Any


def _fact_has_evidence(fact: Any) -> bool:
    if isinstance(fact, dict):
        return bool(fact.get("evidence_id")) and bool(fact.get("text"))
    # 纯字符串事实：浪 0 兼容，不计为可追溯
    return False


def compute_research_quality(payload: dict[str, Any] | None) -> dict[str, Any]:
    """从单次研究 payload 计算质量快照。"""
    data = dict(payload or {})
    fv = dict(data.get("final_verdict") or {})
    facts = list(fv.get("facts") or [])
    traced = sum(1 for f in facts if _fact_has_evidence(f))
    total_facts = len(facts)
    trace_rate = (traced / total_facts) if total_facts else 1.0

    dq = dict(data.get("data_quality") or {})
    pit_violations = sum(
        1
        for meta in dq.values()
        if isinstance(meta, dict) and meta.get("status") == "stale"
    )

    ri = dict(data.get("research_intelligence") or {})
    routing = dict(ri.get("routing") or {})
    role_cards = list(routing.get("role_cards") or [])
    no_evidence_blocks = 0
    for card in role_cards:
        if not isinstance(card, dict):
            continue
        if card.get("execution_status") == "PARTIAL":
            no_evidence_blocks += 1
        if card.get("role") == "risk" and not card.get("opposing_evidence_ids"):
            if "opposing_evidence_missing" in (card.get("data_gaps") or []):
                no_evidence_blocks += 1

    hyp = dict(ri.get("stock_hypothesis") or {})
    hyp_status = str(hyp.get("status") or "")
    hyp_reconciled = bool(hyp.get("reconcile")) and hyp_status not in ("", "PENDING")

    skip_counter: Counter[str] = Counter()
    for sk in list(fv.get("skipped_roles") or []) + list(routing.get("skipped_roles") or []):
        if isinstance(sk, dict):
            skip_counter[str(sk.get("skip_reason") or "UNKNOWN")] += 1

    llm_mode = str(routing.get("llm_mode") or "rule_only")
    llm_allowed = int(routing.get("llm_calls_allowed") or 0)

    return {
        "schema_version": "research_quality_v1",
        "symbol": data.get("symbol"),
        "mode": (data.get("sire") or {}).get("mode") or data.get("research_mode"),
        "metrics": {
            "fact_traceability_rate": round(trace_rate, 4),
            "facts_traced": traced,
            "facts_total": total_facts,
            "pit_violation_count": pit_violations,
            "no_evidence_block_count": no_evidence_blocks,
            "hypothesis_reconcile_covered": hyp_reconciled,
            "hypothesis_status": hyp_status or None,
            "skip_reason_distribution": dict(skip_counter),
            "llm_mode": llm_mode,
            "llm_calls_allowed": llm_allowed,
            "llm_cost_proxy": llm_allowed,  # 浪 3：用预算次数作成本代理
        },
        "gates": {
            "traceability_ok": trace_rate >= 1.0 if total_facts else True,
            "pit_ok": pit_violations == 0,
            "opposing_disclosed": bool(
                ri.get("opposing_evidence_note")
                or any(
                    c.get("role") == "risk" and c.get("opposing_evidence_ids")
                    for c in role_cards
                    if isinstance(c, dict)
                )
                or data.get("conflicts")
            ),
        },
    }


def export_research_markdown(payload: dict[str, Any] | None) -> str:
    """一页 Markdown 研究摘要。"""
    data = dict(payload or {})
    fv = dict(data.get("final_verdict") or {})
    ri = dict(data.get("research_intelligence") or {})
    quality = compute_research_quality(data)
    lines = [
        f"# 个股研究摘要 · {data.get('symbol') or '—'}",
        "",
        f"- 模式：`{quality.get('mode') or 'standard'}`",
        f"- 结论：{fv.get('headline') or data.get('recommendation') or '—'}",
        f"- 动作：{fv.get('action_zh') or data.get('strategy_action') or '—'} "
        f"（tradeable={fv.get('tradeable', data.get('tradeable'))}）",
        f"- 置信：{fv.get('confidence', data.get('confidence'))}",
        "",
        "## 产品终局",
    ]
    dossier = dict(fv.get("dossier") or {})
    if dossier.get("core_conflict") or fv.get("core_conflict"):
        lines.append(f"- 核心矛盾：{dossier.get('core_conflict') or fv.get('core_conflict')}")
    key_facts = list(dossier.get("key_facts") or [])[:3]
    if key_facts:
        lines.append("- 关键事实：")
        for f in key_facts:
            if isinstance(f, dict):
                eid = f.get("evidence_id") or ""
                lines.append(f"  - {f.get('text')}" + (f" `{eid}`" if eid else ""))
            else:
                lines.append(f"  - {f}")
    for ce in list(dossier.get("counter_evidence") or fv.get("counter_evidence") or [])[:2]:
        lines.append(f"- 反向：{ce}")
    inv = dossier.get("invalidation") or fv.get("kill")
    if inv:
        lines.append(f"- 失效：{inv}")
    for wv in list(dossier.get("watch_vars") or fv.get("watch_vars") or [])[:3]:
        if isinstance(wv, dict):
            lines.append(
                f"- 跟踪 {wv.get('label')}: {wv.get('trigger')}"
            )
        else:
            lines.append(f"- 跟踪：{wv}")
    tb = dossier.get("trade_boundary") or fv.get("trade_boundary")
    if tb:
        lines.append(f"- 交易边界：{tb}")
    lines.extend(["", "## 可核对事实"])
    for f in list(fv.get("facts") or [])[:12]:
        if isinstance(f, dict):
            eid = f.get("evidence_id") or ""
            lines.append(f"- {f.get('text')}" + (f" `{eid}`" if eid else ""))
        else:
            lines.append(f"- {f}")
    gaps = list(fv.get("data_gaps") or [])
    if gaps:
        lines.extend(["", "## 数据缺口"])
        for g in gaps:
            lines.append(f"- {g}")
    routing = dict(ri.get("routing") or {})
    if routing:
        lines.extend(["", "## 路由"])
        rt = routing.get("research_type") or {}
        lines.append(f"- 主驱动：{rt.get('primary')} / 角色：{rt.get('secondary')}")
        lines.append(f"- 激活：{', '.join(routing.get('activated_roles') or [])}")
        for sk in routing.get("skipped_roles") or []:
            if isinstance(sk, dict):
                lines.append(f"- 跳过 {sk.get('role')}: {sk.get('skip_reason')}")
    hyp = dict(ri.get("stock_hypothesis") or {})
    if hyp:
        lines.extend([
            "",
            "## 假说",
            f"- 状态：`{hyp.get('status')}`",
            f"- 论题：{hyp.get('thesis')}",
            f"- 失效：{hyp.get('invalidation')}",
        ])
    lines.extend([
        "",
        "## 质量",
        f"- 可追溯率：{quality['metrics']['fact_traceability_rate']}",
        f"- PIT 违规：{quality['metrics']['pit_violation_count']}",
        f"- 无证据拦截：{quality['metrics']['no_evidence_block_count']}",
        "",
        "> 研究输出 ≠ 交易指令。",
    ])
    return "\n".join(lines)


def export_research_json(payload: dict[str, Any] | None) -> dict[str, Any]:
    """一页 JSON 研究摘要（结构化，非全量 dump）。"""
    data = dict(payload or {})
    fv = dict(data.get("final_verdict") or {})
    ri = dict(data.get("research_intelligence") or {})
    quality = compute_research_quality(data)
    dossier = dict(fv.get("dossier") or {})
    return {
        "schema_version": "research_export_v1",
        "symbol": data.get("symbol"),
        "mode": quality.get("mode") or data.get("research_mode"),
        "recommendation": data.get("recommendation"),
        "confidence": data.get("confidence", fv.get("confidence")),
        "final_verdict": {
            "headline": fv.get("headline"),
            "action_zh": fv.get("action_zh"),
            "tradeable": fv.get("tradeable"),
            "facts": list(fv.get("facts") or [])[:14],
            "data_gaps": list(fv.get("data_gaps") or [])[:8],
            "kill": fv.get("kill"),
            "core_conflict": fv.get("core_conflict") or dossier.get("core_conflict"),
            "counter_evidence": list(
                fv.get("counter_evidence") or dossier.get("counter_evidence") or []
            )[:2],
            "watch_vars": list(fv.get("watch_vars") or dossier.get("watch_vars") or [])[:3],
            "trade_boundary": fv.get("trade_boundary") or dossier.get("trade_boundary"),
            "dossier": dossier or None,
            "hypothesis_status": fv.get("hypothesis_status"),
            "theme_skip_reason": fv.get("theme_skip_reason"),
        },
        "research_intelligence": {
            "schema_version": ri.get("schema_version"),
            "routing": {
                "research_type": (ri.get("routing") or {}).get("research_type"),
                "activated_roles": (ri.get("routing") or {}).get("activated_roles"),
                "skipped_roles": (ri.get("routing") or {}).get("skipped_roles"),
                "llm_mode": (ri.get("routing") or {}).get("llm_mode"),
            } if ri.get("routing") else None,
            "contradictions": list(ri.get("contradictions") or [])[:12],
            "stock_hypothesis": ri.get("stock_hypothesis"),
            "opposing_evidence_note": ri.get("opposing_evidence_note"),
        },
        "quality": quality,
        "disclaimer": "研究输出 ≠ 交易指令",
    }


__all__ = [
    "compute_research_quality",
    "export_research_json",
    "export_research_markdown",
]
