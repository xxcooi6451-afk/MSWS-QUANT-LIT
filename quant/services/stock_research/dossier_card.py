"""产品终局六段：核心矛盾 · 事实 · 反向 · 失效 · 跟踪 · 交易边界。

规则装配，不调用 LLM；缺字段时降级披露，不编造数字。
"""
from __future__ import annotations

from typing import Any


def _snip(text: Any, n: int = 48) -> str:
    s = str(text or "").strip()
    if len(s) <= n:
        return s
    return s[: n - 1] + "…"


def _fact_text(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("text") or item.get("label") or "").strip()
    return str(item or "").strip()


def _key_facts(verdict: dict[str, Any], limit: int = 3) -> list[dict[str, Any]]:
    facts = list(verdict.get("facts") or [])
    traced = [
        f for f in facts
        if isinstance(f, dict) and f.get("text") and f.get("evidence_id")
    ]
    plain = [
        f for f in facts
        if isinstance(f, dict) and f.get("text") and not f.get("evidence_id")
    ]
    strings = [{"text": _fact_text(f)} for f in facts if not isinstance(f, dict) and _fact_text(f)]
    ordered = traced + plain + strings
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for f in ordered:
        text = _fact_text(f)
        if not text or text in seen:
            continue
        seen.add(text)
        row: dict[str, Any] = {"text": text}
        if isinstance(f, dict) and f.get("evidence_id"):
            row["evidence_id"] = f["evidence_id"]
        out.append(row)
        if len(out) >= limit:
            break
    return out


def _core_conflict(
    *,
    syn: dict[str, Any],
    contradictions: list[dict[str, Any]],
    questions: list[Any],
) -> str:
    hard = [
        c for c in contradictions
        if isinstance(c, dict) and c.get("severity_level") == "hard"
    ]
    if hard:
        detail = hard[0].get("detail") or f"{hard[0].get('a')} vs {hard[0].get('b')}"
        return f"事实冲突：{_snip(detail, 72)}"
    if questions:
        q0 = questions[0]
        if isinstance(q0, dict):
            return _snip(q0.get("text") or q0.get("question") or q0, 80)
        return _snip(q0, 80)
    bull = _snip(syn.get("bull_case"), 36)
    bear = _snip(syn.get("bear_case"), 36)
    if bull or bear:
        return f"多头「{bull or '—'}」vs 空头「{bear or '—'}」"
    return "证据不足，尚未形成可核对矛盾"


def _counter_evidence(
    *,
    syn: dict[str, Any],
    verdict: dict[str, Any],
    contradictions: list[dict[str, Any]],
    opposing_note: str,
    limit: int = 2,
) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()

    def _add(text: Any) -> None:
        t = str(text or "").strip()
        if not t or t in seen:
            return
        seen.add(t)
        out.append(_snip(t, 80))

    for c in contradictions:
        if not isinstance(c, dict):
            continue
        if c.get("type") in ("fact", "opinion", "data_source", "time"):
            _add(c.get("detail"))
        if len(out) >= limit:
            return out

    bear = str(syn.get("bear_case") or "")
    if bear and bear != "无明显空头轨":
        for part in bear.split("；"):
            _add(part)
            if len(out) >= limit:
                return out

    for r in list(verdict.get("risks") or []):
        _add(r)
        if len(out) >= limit:
            return out

    if opposing_note:
        _add(opposing_note)
    if not out:
        _add("反向证据缺失（已披露）")
    return out[:limit]


def _watch_vars(
    hyp: dict[str, Any] | None,
    snapshot: dict[str, Any] | None,
    limit: int = 3,
) -> list[dict[str, Any]]:
    hyp_d = dict(hyp or {})
    snap = dict(snapshot or hyp_d.get("snapshot") or {})
    out: list[dict[str, Any]] = []
    for cond in list(hyp_d.get("verify_conditions") or []):
        if not isinstance(cond, dict):
            continue
        kind = str(cond.get("kind") or "")
        cid = str(cond.get("id") or kind or "watch")
        if kind == "price_below" or cond.get("ref_field") == "ma20":
            ref = cond.get("ref_value", snap.get("ma20"))
            out.append({
                "id": cid,
                "label": "收盘 vs MA20",
                "trigger": f"close < MA20({ref})",
                "ref_value": ref,
            })
        elif kind == "vol_spike_with_break" or cond.get("field") == "vol_ratio":
            thr = cond.get("threshold", 1.5)
            out.append({
                "id": cid,
                "label": "量比",
                "trigger": f"vol_ratio ≥ {thr} 且跌破均线",
                "ref_value": thr,
            })
        elif kind == "metric":
            metric = cond.get("metric") or "next_open_premium"
            days = cond.get("horizon_days", 1)
            out.append({
                "id": cid,
                "label": str(metric),
                "trigger": f"{metric} @ {days}d 未兑现则降级",
                "ref_value": days,
            })
        else:
            field = cond.get("field") or cid
            op = cond.get("op") or "?"
            ref = cond.get("ref_value", cond.get("threshold"))
            out.append({
                "id": cid,
                "label": str(field),
                "trigger": f"{field} {op} {ref}",
                "ref_value": ref,
            })
        if len(out) >= limit:
            break

    fallbacks = [
        {
            "id": "fallback_ma20",
            "label": "收盘 vs MA20",
            "trigger": (
                f"close < MA20({snap.get('ma20')})"
                if snap.get("ma20") is not None
                else "close < MA20（待绑定）"
            ),
            "ref_value": snap.get("ma20"),
            "_skip_if": lambda: any(v.get("label") == "收盘 vs MA20" for v in out),
        },
        {
            "id": "fallback_vol",
            "label": "量比",
            "trigger": "vol_ratio ≥ 1.5 且跌破均线",
            "ref_value": 1.5,
            "_skip_if": lambda: any(v.get("label") == "量比" for v in out),
        },
        {
            "id": "fallback_horizon",
            "label": "持有窗口",
            "trigger": "超窗口未兑现 → 观望/降级",
            "ref_value": None,
            "_skip_if": lambda: any(v.get("label") == "持有窗口" for v in out),
        },
    ]
    for fb in fallbacks:
        if len(out) >= limit:
            break
        if fb["_skip_if"]():
            continue
        row = {k: v for k, v in fb.items() if k != "_skip_if"}
        out.append(row)
    return out[:limit]


def _trade_boundary(verdict: dict[str, Any], playbook: dict[str, Any] | None) -> str:
    pb = dict(playbook or {})
    tradeable = bool(verdict.get("tradeable", pb.get("tradeable")))
    action = str(verdict.get("action_zh") or pb.get("action") or "观望")
    if not tradeable:
        return "观察态 · 门控未过 · 禁止当指令"
    if str(pb.get("action") or "").lower() in ("watch", "veto") or "观望" in action or "否决" in action:
        return f"{action} · 非交易指令"
    return f"{action}（研究建议）· 须过资格门控 · 禁止当指令"


def attach_dossier_card(
    final_verdict: dict[str, Any] | None,
    *,
    syn: dict[str, Any] | None = None,
    intelligence: dict[str, Any] | None = None,
    playbook: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """在 final_verdict 上挂上产品终局六段（幂等，可重复调用）。"""
    verdict = dict(final_verdict or {})
    syn_d = dict(syn or {})
    intel = dict(intelligence or {})
    contradictions = [
        c for c in list(intel.get("contradictions") or syn_d.get("conflicts") or [])
        if isinstance(c, dict)
    ]
    routing = dict(intel.get("routing") or {})
    questions = list(routing.get("questions") or [])
    hyp = dict(intel.get("stock_hypothesis") or {})
    snap = dict(verdict.get("snapshot") or syn_d.get("stock_snapshot") or {})
    pb = dict(playbook or syn_d.get("strategy_playbook") or {})

    key_facts = _key_facts(verdict, 3)
    counter = _counter_evidence(
        syn=syn_d,
        verdict=verdict,
        contradictions=contradictions,
        opposing_note=str(intel.get("opposing_evidence_note") or ""),
        limit=2,
    )
    invalidation = str(
        verdict.get("kill")
        or hyp.get("invalidation")
        or (syn_d.get("position_envelope") or {}).get("kill_criteria")
        or "关键假设被证伪"
    )
    dossier = {
        "schema_version": "dossier_card_v1",
        "core_conflict": _core_conflict(
            syn=syn_d,
            contradictions=contradictions,
            questions=questions,
        ),
        "key_facts": key_facts,
        "counter_evidence": counter,
        "invalidation": invalidation[:500],
        "watch_vars": _watch_vars(hyp, snap, 3),
        "trade_boundary": _trade_boundary(verdict, pb),
    }
    verdict["dossier"] = dossier
    # 首屏便捷字段（与 dossier 同步，旧前端亦可读）
    verdict["core_conflict"] = dossier["core_conflict"]
    verdict["counter_evidence"] = list(dossier["counter_evidence"])
    verdict["watch_vars"] = list(dossier["watch_vars"])
    verdict["trade_boundary"] = dossier["trade_boundary"]
    if not verdict.get("kill"):
        verdict["kill"] = dossier["invalidation"]
    return verdict


__all__ = ["attach_dossier_card"]
