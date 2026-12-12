"""把主力/估值/证据 id 并入 final_verdict（失败降级，不覆盖成功快照语义）。"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def _fact_text(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("text") or item.get("label") or "")
    return str(item or "")


def _as_fact(text: str, evidence_id: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"text": text}
    if evidence_id:
        out["evidence_id"] = evidence_id
    return out


def _normalize_facts(facts: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in facts or []:
        if isinstance(item, dict) and item.get("text"):
            out.append({
                "text": str(item["text"]),
                **({"evidence_id": item["evidence_id"]} if item.get("evidence_id") else {}),
            })
        else:
            text = _fact_text(item)
            if text:
                out.append({"text": text})
    return out


def _eid_for_asset(bundle: dict[str, Any] | None, asset_id: str) -> str | None:
    if not isinstance(bundle, dict):
        return None
    by = bundle.get("by_asset") or {}
    eid = by.get(asset_id)
    return str(eid) if eid else None


def enrich_final_verdict(
    final_verdict: dict[str, Any] | None,
    *,
    evidence_bundle: dict[str, Any] | None = None,
    main_force: dict[str, Any] | None = None,
    valuation: dict[str, Any] | None = None,
    quant_ml: dict[str, Any] | None = None,
    theme_ctx: dict[str, Any] | None = None,
    snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """加固个股结论卡：结构化 facts + 缺口 + 题材跳过说明。"""
    verdict = dict(final_verdict or {})
    facts = _normalize_facts(list(verdict.get("facts") or []))
    risks = list(verdict.get("risks") or [])
    data_gaps = list(verdict.get("data_gaps") or [])

    # 价格事实挂 evidence_id（尽量匹配既有文案）
    price_eid = _eid_for_asset(evidence_bundle, "snapshot.price") or _eid_for_asset(
        evidence_bundle, "bars.daily"
    )
    if price_eid:
        for f in facts:
            if any(k in f["text"] for k in ("现价", "MA20", "量比", "近5日")):
                f.setdefault("evidence_id", price_eid)

    fund_eid = _eid_for_asset(evidence_bundle, "fundamentals.basic")
    if fund_eid:
        for f in facts:
            if f["text"].startswith("PE ") or f["text"].startswith("PB "):
                f.setdefault("evidence_id", fund_eid)

    mf = dict(main_force or {})
    if mf:
        mf_eid = _eid_for_asset(evidence_bundle, "capital.main_force")
        if mf.get("ok") and mf.get("primary_behavior"):
            text = f"主力行为 {mf['primary_behavior']}"
            if mf.get("confidence"):
                text += f"（置信{mf['confidence']}）"
            text += " · 非真实意图"
            facts.append(_as_fact(text, mf_eid))
            verdict["intent_flag"] = mf.get("intent_flag") or "NOT_REAL_INTENT"
            tfs = mf.get("timeframes") if isinstance(mf.get("timeframes"), dict) else {}
            if tfs:
                bits = [f"{k}:{v}" for k, v in list(tfs.items())[:5]]
                facts.append(_as_fact("分周期 " + " / ".join(bits), mf_eid))
                verdict["main_force_timeframes"] = dict(tfs)
            digest = mf.get("layer_digest") if isinstance(mf.get("layer_digest"), dict) else {}
            if digest:
                d_bits = []
                if digest.get("capital"):
                    d_bits.append("资金 " + str(digest["capital"]))
                if digest.get("turnover"):
                    d_bits.append("换手 " + str(digest["turnover"]))
                if digest.get("context"):
                    d_bits.append(str(digest["context"]))
                if digest.get("micro"):
                    d_bits.append("微观 " + str(digest["micro"]))
                if d_bits:
                    facts.append(_as_fact(" · ".join(d_bits)[:180], mf_eid))
                verdict["main_force_layer_digest"] = {
                    k: str(v)[:80] for k, v in digest.items() if v
                }
            if mf.get("conflict_note"):
                note = str(mf["conflict_note"])
                risks.append(note)
                verdict["main_force_conflict"] = note
            if mf.get("trajectory_path"):
                verdict["main_force_trajectory"] = str(mf["trajectory_path"])[:120]
            layers = mf.get("layers_status") if isinstance(mf.get("layers_status"), dict) else {}
            if layers:
                verdict["main_force_layers"] = layers
        else:
            gap = str(mf.get("gap") or "主力行为数据缺失")
            data_gaps.append(gap)
            risks.append(gap)

    val = dict(valuation or {})
    if val:
        val_eid = _eid_for_asset(evidence_bundle, "valuation.summary")
        if val.get("ok"):
            method = str(val.get("method") or "valuation")
            bits: list[str] = [f"估值[{method}]"]
            if val.get("pe") is not None:
                bits.append(f"PE {val['pe']:.1f}" if isinstance(val["pe"], float) else f"PE {val['pe']}")
            if val.get("pb") is not None:
                bits.append(f"PB {val['pb']:.2f}" if isinstance(val["pb"], float) else f"PB {val['pb']}")
            upside = val.get("upside_vs_close")
            if isinstance(upside, (int, float)):
                bits.append(f"相对中枢 {upside * 100:.1f}%")
            facts.append(_as_fact(" · ".join(bits), val_eid))
        else:
            gap = str(val.get("gap") or "估值缺失")
            if gap not in data_gaps:
                data_gaps.append(gap)

    qml = dict(quant_ml or {})
    if qml:
        qml_eid = _eid_for_asset(evidence_bundle, "factors.snapshot")
        if qml.get("ok") and qml.get("summary"):
            facts.append(_as_fact(str(qml["summary"]) + " · 非指令", qml_eid))
        else:
            gap = str(qml.get("gap") or "量化因子截面缺失")
            if gap not in data_gaps:
                data_gaps.append(gap)

    theme = dict(theme_ctx or {})
    has_theme = bool(
        theme.get("theme_name")
        or theme.get("theme")
        or theme.get("rank") is not None
    )
    if not has_theme:
        verdict["theme_skip_reason"] = "NOT_APPLICABLE"
        # 独立票：确保至少有价格事实提示
        snap = dict(snapshot or verdict.get("snapshot") or {})
        if not any("现价" in _fact_text(f) for f in facts) and snap.get("current") is not None:
            try:
                facts.insert(0, _as_fact(f"现价 {float(snap['current']):.2f}", price_eid))
            except (TypeError, ValueError):
                pass
    else:
        # 浪 2 可选：题材摘要回写结论卡（不伪造生命周期）
        theme_eid = _eid_for_asset(evidence_bundle, "theme.role")
        name = str(theme.get("theme_name") or theme.get("theme") or "")
        role = str(theme.get("structure_role") or theme.get("role_zh") or "")
        bits = [b for b in (name, role) if b]
        if theme.get("rank") is not None:
            bits.append(f"rank={theme.get('rank')}")
        if bits and not any("题材" in _fact_text(f) for f in facts):
            facts.append(_as_fact("题材 " + " · ".join(bits), theme_eid))
        verdict["theme_summary"] = {
            "theme_name": name or None,
            "structure_role": role or None,
            "rank": theme.get("rank"),
            "lifecycle": theme.get("lifecycle"),
        }
        if "theme_skip_reason" in verdict:
            verdict.pop("theme_skip_reason", None)

    # 去重文案
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for f in facts:
        key = f["text"]
        if key in seen:
            continue
        seen.add(key)
        deduped.append(f)

    verdict["facts"] = deduped[:14]
    if data_gaps:
        verdict["data_gaps"] = data_gaps[:8]
    if risks:
        # 保留原 why/kill；risks 为附加列表
        existing = [str(r) for r in risks]
        verdict["risks"] = list(dict.fromkeys(existing))[:8]
    if evidence_bundle and evidence_bundle.get("by_asset"):
        verdict["evidence_ids"] = dict(evidence_bundle.get("by_asset") or {})
    return verdict


__all__ = ["enrich_final_verdict"]
