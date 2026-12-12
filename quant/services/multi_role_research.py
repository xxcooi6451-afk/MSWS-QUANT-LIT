"""单票多角色研究核心：供 HTTP 单票接口与日更批跑共用。"""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from quant.agent.bridge import ResearchToBacktestBridge
from quant.agent.engine import ResearchEngine
from quant.agent.roles import (
    FundamentalsAnalyst,
    MacroAnalyst,
    MarketAnalyst,
    NewsAnalyst,
    RiskAnalyst,
)
from quant.analysis.research_verify import draft_hypothesis_from_report
from quant.services.research_context import (
    ResearchProviders,
    build_research_context,
)


def normalize_theme_ctx(raw: dict[str, Any] | None) -> dict[str, Any]:
    """规范化 theme_ctx 数值 / 布尔字段。"""
    if not raw:
        return {}
    theme_ctx = dict(raw)
    for nk in (
        "fund_pos_streak", "fund_score", "rank", "streak",
        "present_streak", "persist_score", "net_inflow",
    ):
        if theme_ctx.get(nk) in ("", None):
            theme_ctx.pop(nk, None)
            continue
        try:
            if nk in ("fund_pos_streak", "rank", "streak", "present_streak"):
                theme_ctx[nk] = int(theme_ctx[nk])
            else:
                theme_ctx[nk] = float(theme_ctx[nk])
        except (TypeError, ValueError):
            theme_ctx.pop(nk, None)
    for bk in ("one_day_tour", "leader_only"):
        od = theme_ctx.get(bk)
        if od in ("", None):
            theme_ctx.pop(bk, None)
        elif str(od).lower() in ("1", "true", "yes", "y"):
            theme_ctx[bk] = True
        elif str(od).lower() in ("0", "false", "no", "n"):
            theme_ctx[bk] = False
        else:
            theme_ctx.pop(bk, None)
    return {k: v for k, v in theme_ctx.items() if v not in ("", None, [])}


def _backtest_config_payload(
    report: Any,
    config: Any,
    context: Any,
    hypothesis: dict[str, Any],
    playbook: dict[str, Any],
) -> dict[str, Any] | None:
    if report.status != "ready" or not (
        config.strategy_type or config.holding_horizon
    ):
        return None

    from dataclasses import replace

    from quant.agent.backtest_brief import build_backtest_brief

    report_for_audit = replace(
        report,
        hypothesis=hypothesis or dict(report.hypothesis or {}),
        data_quality=dict(
            getattr(report, "data_quality", None) or context.data_quality or {}
        ),
    )
    backtest_config = config.to_api_dict()
    pb_for_audit = dict(playbook)
    pb_for_audit["_bt_meta"] = dict(getattr(config, "meta", None) or {})
    backtest_config["analysis"] = build_backtest_brief(
        config,
        report=report_for_audit,
        playbook=pb_for_audit,
    )
    return backtest_config  # type: ignore[no-any-return]


def _merged_theme_ctx(
    symbol: str, raw: dict[str, Any] | None,
) -> dict[str, Any]:
    ctx = normalize_theme_ctx(raw)
    try:
        from quant.analysis.research_daily import merge_theme_ctx

        return normalize_theme_ctx(merge_theme_ctx(symbol, ctx))
    except Exception:
        logging.getLogger(__name__).exception(
            "merge_theme_ctx failed for %s", symbol,
        )
        return ctx


def _hypothesis_payloads(
    symbol: str, report: Any,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    hyp_draft = draft_hypothesis_from_report(
        symbol=symbol,
        recommendation=report.recommendation,
        confidence=report.confidence,
        case=report.case,
        synthesis=report.synthesis,
    )
    hypothesis = dict(report.hypothesis or {})
    if not hypothesis:
        meta = hyp_draft.get("meta") or {}
        hypothesis = {
            "thesis": hyp_draft.get("hypothesis"),
            "metric": hyp_draft.get("metric"),
            "horizon_days": meta.get("horizon_days"),
            "kill": meta.get("kill"),
            "track": hyp_draft.get("track"),
        }
    playbook = (
        report.strategy_playbook
        or (report.synthesis or {}).get("strategy_playbook")
        or {}
    )
    if playbook.get("universe") and hyp_draft.get("universe"):
        hyp_draft = dict(hyp_draft)
        hyp_draft["universe"] = list(playbook.get("universe") or hyp_draft["universe"])
        meta = dict(hyp_draft.get("meta") or {})
        meta["action"] = playbook.get("action")
        meta["tradeable"] = playbook.get("tradeable")
        meta["gates"] = playbook.get("gates")
        hyp_draft["meta"] = meta
    return hypothesis, hyp_draft, playbook


def _report_payload(report: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    tracks = report.tracks or (report.synthesis or {}).get("tracks") or {}
    if isinstance(tracks, dict):
        tracks_out = {
            k: (v.to_dict() if hasattr(v, "to_dict") else v)
            for k, v in tracks.items()
        }
    else:
        tracks_out = {}

    report_dict = asdict(report)
    report_dict["tracks"] = tracks_out
    if isinstance(report_dict.get("synthesis"), dict):
        syn = dict(report_dict["synthesis"])
        if "tracks" in syn:
            syn["tracks"] = tracks_out
        report_dict["synthesis"] = syn
    return report_dict, tracks_out


def _sire_enrich_payload(
    symbol: str,
    context: Any,
    syn: dict[str, Any],
    theme_ctx: dict[str, Any],
    *,
    case: dict[str, Any] | None = None,
    llm_enabled: bool = False,
    policy: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """浪 1–3：证据投影 + 主力/估值 + 路由/假说/深研；异常回退旧 final_verdict。"""
    from quant.services.stock_research.flags import flag_snapshot, sire_flag
    from quant.services.stock_research.modes import mode_policy

    policy = dict(policy or mode_policy("standard"))
    final_verdict = dict(syn.get("final_verdict") or {})
    snapshot = dict(syn.get("stock_snapshot") or {})
    evidence_bundle: dict[str, Any] = {}
    intelligence: dict[str, Any] = {}
    sire_meta: dict[str, Any] = {
        "flags": flag_snapshot(),
        "enriched": False,
        "mode": policy.get("mode"),
    }

    main_force: dict[str, Any] = {}
    valuation: dict[str, Any] = {}
    quant_ml: dict[str, Any] = {}
    try:
        if sire_flag("SIRE_MERGE_MAIN_FORCE", default=True) and policy.get(
            "merge_main_force", True,
        ):
            from quant.services.stock_research.adapters.main_force import (
                project_main_force,
            )

            main_force = project_main_force(
                symbol,
                bars=list(getattr(context, "bars", None) or []),
                theme_ctx=theme_ctx,
            )
        if sire_flag("SIRE_MERGE_VALUATION", default=True) and policy.get(
            "merge_valuation", True,
        ):
            from quant.services.stock_research.adapters.valuation import (
                project_valuation,
            )

            valuation = project_valuation(
                symbol,
                fundamentals=dict(getattr(context, "fundamentals", None) or {}),
            )
        if sire_flag("SIRE_MERGE_QUANT_ML", default=True) and policy.get(
            "merge_quant_ml", True,
        ):
            from quant.services.stock_research.adapters.quant_ml import (
                project_quant_ml,
            )

            quant_ml = project_quant_ml(
                symbol,
                factor_values=dict(getattr(context, "factor_values", None) or {}),
                data_quality=dict(getattr(context, "data_quality", None) or {}),
            )
        if sire_flag("SIRE_EVIDENCE_PROJECTION", default=True):
            from quant.services.stock_research.evidence_projection import (
                bundle_summary,
                collect_stock_evidence,
            )
            from quant.services.stock_research.enrich_verdict import (
                enrich_final_verdict,
            )

            evidence_bundle = collect_stock_evidence(
                symbol,
                context=context,
                extras={
                    "snapshot": snapshot,
                    "main_force": main_force,
                    "valuation": valuation,
                    "quant_ml": quant_ml,
                },
            )
            final_verdict = enrich_final_verdict(
                final_verdict,
                evidence_bundle=evidence_bundle,
                main_force=main_force,
                valuation=valuation,
                quant_ml=quant_ml,
                theme_ctx=theme_ctx,
                snapshot=snapshot,
            )
            sire_meta["enriched"] = True
            sire_meta["evidence_bundle"] = bundle_summary(evidence_bundle)
        else:
            sire_meta["evidence_bundle"] = {}

        # 浪 2：画像路由 / 冲突分类 / 个股假说
        if sire_flag("SIRE_ROUTING", default=True) or sire_flag(
            "SIRE_STOCK_HYPOTHESIS", default=True,
        ) or sire_flag("SIRE_CONFLICT_CLASSIFIER", default=True):
            intelligence = _build_research_intelligence(
                symbol,
                context=context,
                syn=syn,
                theme_ctx=theme_ctx,
                case=case,
                evidence_bundle=evidence_bundle,
                main_force=main_force,
                valuation=valuation,
                quant_ml=quant_ml,
                snapshot=snapshot,
                llm_enabled=llm_enabled,
                policy=policy,
            )
            # 结论卡挂路由摘要
            if intelligence.get("routing"):
                rt = intelligence["routing"]
                final_verdict = dict(final_verdict)
                final_verdict["research_type"] = rt.get("research_type")
                final_verdict["activated_roles"] = list(rt.get("activated_roles") or [])
                final_verdict["skipped_roles"] = list(rt.get("skipped_roles") or [])
            if intelligence.get("stock_hypothesis"):
                sh = intelligence["stock_hypothesis"]
                final_verdict = dict(final_verdict)
                final_verdict["hypothesis_status"] = sh.get("status")
                final_verdict["hypothesis_id"] = sh.get("hypothesis_id")
            # 反向证据门禁披露
            if intelligence.get("opposing_evidence_note"):
                final_verdict = dict(final_verdict)
                gaps = list(final_verdict.get("data_gaps") or [])
                note = str(intelligence["opposing_evidence_note"])
                if note not in gaps:
                    gaps.append(note)
                final_verdict["data_gaps"] = gaps[:8]

        # 产品终局六段（规则装配；浪 3 首屏）
        from quant.services.stock_research.dossier_card import attach_dossier_card

        final_verdict = attach_dossier_card(
            final_verdict,
            syn=syn,
            intelligence=intelligence,
            playbook=dict(syn.get("strategy_playbook") or {}),
        )
    except Exception:
        logging.getLogger(__name__).exception(
            "SIRE enrich failed for %s; keeping baseline final_verdict", symbol,
        )
        sire_meta["enriched"] = False
        sire_meta["error"] = "enrich_failed"
        final_verdict = dict(syn.get("final_verdict") or {})
        sire_meta["evidence_bundle"] = {}
        intelligence = {}

    return (
        final_verdict,
        sire_meta.get("evidence_bundle") or {},
        sire_meta,
        intelligence,
    )


def _build_research_intelligence(
    symbol: str,
    *,
    context: Any,
    syn: dict[str, Any],
    theme_ctx: dict[str, Any],
    case: dict[str, Any] | None,
    evidence_bundle: dict[str, Any],
    main_force: dict[str, Any],
    valuation: dict[str, Any],
    snapshot: dict[str, Any],
    llm_enabled: bool,
    policy: dict[str, Any] | None = None,
    quant_ml: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from quant.services.stock_research.flags import sire_flag
    from quant.services.stock_research.modes import mode_policy
    from quant.services.stock_research.schema import (
        LLM_BUDGET_STANDARD,
        validate_role_citations,
    )

    policy = dict(policy or mode_policy("standard"))
    case_d = dict(case or getattr(context, "case", None) or {})
    out: dict[str, Any] = {
        "schema_version": "2.0",
        "mode": policy.get("mode"),
    }

    profile: dict[str, Any] = {}
    routing: dict[str, Any] = {}
    if sire_flag("SIRE_ROUTING", default=True):
        from quant.services.stock_research.routing import (
            fill_adapter_role_cards,
            profile_stock,
            route_research,
        )

        profile = profile_stock(
            evidence_bundle,
            theme_ctx,
            case_d,
            main_force=main_force,
            valuation=valuation,
        )
        budget = int(policy.get("llm_budget") or LLM_BUDGET_STANDARD)
        routing = route_research(
            profile,
            bundle=evidence_bundle,
            case=case_d,
            llm_enabled=llm_enabled and bool(policy.get("allow_llm")),
            llm_budget=budget,
        )
        routing = fill_adapter_role_cards(
            routing,
            main_force=main_force,
            valuation=valuation,
            quant_ml=quant_ml,
            snapshot=snapshot,
        )
        # 引用门禁（deep）：无 supporting_evidence → PARTIAL
        if policy.get("citation_gate"):
            cards = []
            for card in list(routing.get("role_cards") or []):
                if not isinstance(card, dict):
                    continue
                c = dict(card)
                if c.get("execution_status") == "ACTIVATED":
                    c["execution_status"] = validate_role_citations(c)
                cards.append(c)
            routing["role_cards"] = cards
        out["profile"] = {
            "summary_labels": profile.get("summary_labels"),
            "as_of": profile.get("as_of"),
            "expires_at": profile.get("expires_at"),
            "schema_version": profile.get("schema_version"),
        }
        out["routing"] = {
            "research_type": routing.get("research_type"),
            "activated_roles": routing.get("activated_roles"),
            "skipped_roles": routing.get("skipped_roles"),
            "questions": routing.get("questions"),
            "llm_mode": routing.get("llm_mode"),
            "llm_calls_allowed": routing.get("llm_calls_allowed"),
            "role_cards": routing.get("role_cards"),
        }

    contradictions: list[dict[str, Any]] = []
    if sire_flag("SIRE_CONFLICT_CLASSIFIER", default=True):
        from quant.services.stock_research.conflicts import classify_conflicts

        contradictions = classify_conflicts(
            list(syn.get("conflicts") or []),
            tracks=syn.get("tracks") if isinstance(syn.get("tracks"), dict) else None,
            data_quality=getattr(context, "data_quality", None),
        )
        out["contradictions"] = contradictions

    # deep：一轮冲突回应（规则摘要，非二次 LLM 重算）
    if policy.get("deep_conflict_pass") and contradictions:
        hard = [c for c in contradictions if c.get("severity_level") == "hard"]
        out["conflict_response"] = {
            "pass": 1,
            "hard_count": len(hard),
            "summary": (
                "存在事实冲突，结论降级为观望/冲突态；禁止用无引用数字强行统一。"
                if hard
                else "仅软冲突/观点并存，允许分轨并列披露。"
            ),
            "actions": [c.get("action") for c in contradictions[:8]],
        }

    # 反向证据：风险卡或显式缺失
    opposing_note = ""
    for card in (routing.get("role_cards") or []):
        if card.get("role") == "risk":
            if card.get("opposing_evidence_ids"):
                opposing_note = ""
            elif "反向证据缺失" in (card.get("uncertainty") or []):
                opposing_note = "反向证据缺失"
            break
    if not opposing_note and not any(
        c.get("type") == "fact" for c in contradictions
    ):
        if syn.get("bear_case"):
            opposing_note = ""
        else:
            opposing_note = "反向证据缺失"
    if opposing_note:
        out["opposing_evidence_note"] = opposing_note

    if sire_flag("SIRE_STOCK_HYPOTHESIS", default=True):
        from quant.services.stock_research.stock_hypothesis import (
            append_hypothesis_version,
            draft_stock_hypothesis,
            reconcile_stock_hypothesis,
        )

        hyp = draft_stock_hypothesis(
            symbol,
            thesis=str(syn.get("base_case") or final_verdict_thesis(syn)),
            invalidation=str(
                (syn.get("position_envelope") or {}).get("kill_criteria")
                or (syn.get("hypothesis") or {}).get("kill")
                or ""
            ),
            snapshot=snapshot,
            case=case_d,
            evidence_ids=list((evidence_bundle or {}).get("by_asset", {}).values()),
            soft_stance=str(syn.get("recommendation") or ""),
        )
        hyp = reconcile_stock_hypothesis(
            hyp,
            bars=list(getattr(context, "bars", None) or []),
        )
        if policy.get("persist_hypothesis", True):
            try:
                hyp = append_hypothesis_version(hyp)
            except Exception:
                logging.getLogger(__name__).debug(
                    "hypothesis append skipped", exc_info=True,
                )
        else:
            hyp["stored"] = False
        out["stock_hypothesis"] = {
            "hypothesis_id": hyp.get("hypothesis_id"),
            "status": hyp.get("status"),
            "thesis": hyp.get("thesis"),
            "invalidation": hyp.get("invalidation"),
            "version": hyp.get("version"),
            "reconcile": hyp.get("reconcile"),
            "stored": hyp.get("stored"),
        }

    return out


def final_verdict_thesis(syn: dict[str, Any]) -> str:
    fv = syn.get("final_verdict") or {}
    return str(fv.get("why") or syn.get("base_case") or syn.get("bull_case") or "")


def run_research_once(
    symbol: str,
    *,
    bars_fn: Callable[..., Any],
    theme_ctx: dict[str, Any] | None = None,
    llm_router: Any | None = None,
    mode: str = "standard",
) -> dict[str, Any]:
    """执行一次多角色研究，返回与 /api/research 同构的 payload。"""
    from quant.services.stock_research.modes import mode_policy, normalize_mode
    from quant.services.stock_research.quality import compute_research_quality

    policy = mode_policy(normalize_mode(mode))
    ctx = _merged_theme_ctx(symbol, theme_ctx)
    context = build_research_context(
        symbol,
        providers=ResearchProviders(bars=bars_fn),
        theme_ctx=ctx or None,
    )
    # quick：强制无 LLM；deep/standard：尊重传入 router
    router = llm_router if (llm_router is not None and policy.get("allow_llm")) else None
    if not policy.get("allow_llm"):
        router = None
    analysts = [
        MarketAnalyst(router),
        FundamentalsAnalyst(router),
        NewsAnalyst(router),
        MacroAnalyst(router),
        RiskAnalyst(router),
    ]
    debate_rounds = int(policy.get("debate_rounds") or 0)
    if router is not None and debate_rounds <= 0 and policy.get("mode") == "standard":
        debate_rounds = 1
    engine = ResearchEngine(
        analysts,
        debate_rounds=debate_rounds if router is not None else int(
            policy.get("debate_rounds") or 0,
        ),
        llm_router=router,
    )
    report = engine.research(context)
    config = ResearchToBacktestBridge().generate_config(report)
    analyst_payload = [asdict(item) for item in report.analyst_reports]
    hypothesis, hyp_draft, playbook = _hypothesis_payloads(symbol, report)
    backtest_config = _backtest_config_payload(
        report, config, context, hypothesis, playbook,
    )
    report_dict, tracks_out = _report_payload(report)

    syn = (report.synthesis or {}) if isinstance(report.synthesis, dict) else {}
    case_out = dict(report.case or context.case or {})
    if syn.get("position_envelope", {}).get("kill_criteria"):
        case_out["kill_criteria"] = syn["position_envelope"]["kill_criteria"]
    elif hypothesis.get("kill"):
        case_out["kill_criteria"] = hypothesis["kill"]

    final_verdict, evidence_bundle, sire_meta, intelligence = _sire_enrich_payload(
        symbol,
        context,
        syn,
        ctx,
        case=case_out,
        llm_enabled=router is not None,
        policy=policy,
    )
    if isinstance(report_dict.get("synthesis"), dict) and final_verdict:
        report_dict["synthesis"] = dict(report_dict["synthesis"])
        report_dict["synthesis"]["final_verdict"] = final_verdict
        if intelligence.get("contradictions"):
            report_dict["synthesis"]["contradictions"] = intelligence["contradictions"]
        if intelligence.get("conflict_response"):
            report_dict["synthesis"]["conflict_response"] = intelligence[
                "conflict_response"
            ]

    payload = {
        "ok": report.status == "ready",
        "status": report.status,
        "reason": "not_ready" if report.status != "ready" else "",
        "symbol": symbol,
        "research_mode": policy.get("mode"),
        "bars": len(context.bars),
        "data_quality": context.data_quality,
        "case": case_out,
        "tracks": tracks_out,
        "conflicts": syn.get("conflicts") or [],
        "hypothesis": hypothesis,
        "hypothesis_draft": hyp_draft,
        "position_envelope": syn.get("position_envelope") or {},
        "strategy_playbook": playbook,
        "stock_snapshot": syn.get("stock_snapshot") or {},
        "final_verdict": final_verdict,
        "evidence_bundle": evidence_bundle,
        "research_intelligence": intelligence,
        "sire": {
            "enriched": bool(sire_meta.get("enriched")),
            "flags": sire_meta.get("flags") or {},
            "error": sire_meta.get("error"),
            "mode": policy.get("mode"),
        },
        "tradeable": bool(playbook.get("tradeable")),
        "strategy_action": playbook.get("action") or "",
        "eligibility": playbook.get("eligibility") or {},
        "execution": playbook.get("execution") or {},
        "research_scale": playbook.get("research_scale") or {},
        "size_mult": playbook.get("size_mult"),
        "one_day_tour": bool(playbook.get("one_day_tour")),
        "report": report_dict,
        "recommendation": report.recommendation,
        "confidence": report.confidence,
        "analysts": analyst_payload,
        "backtest_config": backtest_config,
        "theme_ctx": ctx,
    }
    try:
        payload["research_quality"] = compute_research_quality(payload)
    except Exception:
        logging.getLogger(__name__).debug("quality metrics skipped", exc_info=True)
        payload["research_quality"] = {}
    return payload




__all__ = ["normalize_theme_ctx", "run_research_once"]
