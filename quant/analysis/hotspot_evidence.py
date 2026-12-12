"""全成分热点证据卡，不生成评分、交易信号或可交易性结论。"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from quant.analysis.stockdb_fund_flow import aggregate_tdx_concepts
from quant.analysis.theme_structure import label_lifecycle
from quant.data.tdx_concept_store import TdxConceptStore
from quant.sector.fund_flow import FLOW_CONTRACT_VERSION


def _optional_lbts(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _event_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    main_flow = row.get("main_force_inflow")
    return (
        -int(row["limit_up_count"]),
        -(int(row["max_lbts"]) if row["max_lbts"] is not None else -1),
        main_flow is None,
        -float(main_flow) if main_flow is not None else 0.0,
        row["concept_id"],
    )


def _read_limit_events(
    concept_db: str | Path,
    trade_date: str,
    kind: str,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    events_by_concept: dict[str, list[dict[str, Any]]] = {}
    with TdxConceptStore(concept_db) as store:
        events = [dict(row) for row in store.conn.execute(
            "SELECT date, code, name, lbts, source FROM zt_event "
            "WHERE date=? ORDER BY code",
            (trade_date,),
        )]
        for event in events:
            event["lbts"] = _optional_lbts(event.get("lbts"))
            for concept in store.concepts_of_at(
                event["code"], trade_date, kinds=[kind]
            ):
                events_by_concept.setdefault(
                    concept["concept_id"], []
                ).append(dict(event))
    return events, events_by_concept


def _lifecycle_from_structure(
    structure: dict[str, Any],
    limit_up_count: int,
) -> str:
    required_inputs = (
        "streak", "max_streak", "active", "zt_prev", "break_rate",
        "promote_rate",
    )
    if not structure.get("tag") or any(
        structure.get(key) is None for key in required_inputs
    ):
        return "not_evaluated"
    return label_lifecycle(
        streak=structure["streak"],
        max_streak=structure["max_streak"],
        active=structure["active"],
        tag=structure["tag"],
        zt_count=limit_up_count,
        zt_prev=structure["zt_prev"],
        break_rate=structure["break_rate"],
        promote_rate=structure["promote_rate"],
    )


def _build_evidence_card(
    fund: dict[str, Any],
    members: list[dict[str, Any]],
    structure: dict[str, Any],
    min_coverage: float,
) -> dict[str, Any]:
    known_streaks = [
        event["lbts"] for event in members if event["lbts"] is not None
    ]
    count = len(members)
    member_count = int(fund["member_count"])
    coverage = float(fund["coverage_rate"])
    main_flow = fund["main_force_inflow"]
    retail_flow = fund["retail_inflow"]
    fund_status = (
        "unknown" if int(fund["covered_members"]) == 0
        else "partial" if coverage < min_coverage
        else "ok"
    )
    return {
        "concept_id": fund["concept_id"],
        "name": fund["name"],
        "member_count": member_count,
        "limit_up_count": count,
        "limit_up_ratio": round(count / member_count, 6) if member_count else None,
        "limit_up_members": sorted(members, key=lambda event: event["code"]),
        "max_lbts": max(known_streaks) if known_streaks else None,
        "first_board_count": sum(event["lbts"] == 1 for event in members),
        "high_board_count": sum(
            event["lbts"] is not None and event["lbts"] >= 2
            for event in members
        ),
        "streak_unknown_count": count - len(known_streaks),
        "touched_limit_count": structure.get("touched_limit_count"),
        "opened_limit_count": structure.get("opened_limit_count"),
        "promote_rate": structure.get("promote_rate"),
        "streak": structure.get("streak"),
        "max_streak": structure.get("max_streak"),
        "main_force_inflow": main_flow,
        "retail_inflow": retail_flow,
        "main_retail_diff": (
            main_flow - retail_flow
            if main_flow is not None and retail_flow is not None else None
        ),
        "net_inflow": fund["net_inflow"],
        "covered_members": fund["covered_members"],
        "missing_members": fund["missing_members"],
        "missing_codes": fund["missing_codes"],
        "coverage_rate": coverage,
        "fund_status": fund_status,
        "lifecycle": _lifecycle_from_structure(structure, count),
        "tradeability": "not_evaluated",
    }


def build_hotspot_evidence(
    stock_rows: Iterable[dict[str, Any]],
    concept_db: str | Path,
    trade_date: str,
    *,
    top_n: int = 20,
    kind: str = "GN",
    min_coverage: float = 0.8,
    structure_by_concept: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """生成研究证据；排序仅是证据展示顺序，不是已验证热度分。"""
    aggregated, aggregate_meta = aggregate_tdx_concepts(
        stock_rows, concept_db, trade_date, kind=kind, point_in_time=True
    )
    normalized_date = aggregate_meta["trade_date"]
    snapshot = aggregate_meta["membership_snapshot"]
    events, events_by_concept = _read_limit_events(
        concept_db, normalized_date, kind
    )

    cards: list[dict[str, Any]] = []
    warnings: list[str] = []
    for fund in aggregated:
        members = events_by_concept.get(fund["concept_id"], [])
        coverage = float(fund["coverage_rate"])
        structure = (structure_by_concept or {}).get(fund["concept_id"], {})
        card = _build_evidence_card(fund, members, structure, min_coverage)
        if card["limit_up_count"] and card["fund_status"] != "ok":
            warnings.append(
                f"{fund['name']}: fund coverage {coverage:.1%} "
                f"below {min_coverage:.0%} or unavailable"
            )
        cards.append(card)

    cards.sort(key=_event_sort_key)
    selected = cards[:max(1, int(top_n))]
    for rank, card in enumerate(selected, 1):
        card["rank"] = rank
    if not events:
        warnings.append("no zt_event rows for trade_date")
    return {
        "trade_date": normalized_date,
        "status": "degraded" if warnings else "ok",
        "view": "tdx_full_membership_evidence",
        "concepts": selected,
        "concept_count": len(cards),
        "limit_up_total": len(events),
        "warnings": warnings,
        "warning_count": len(warnings),
        "data_sources": {
            "concept_db": str(concept_db),
            "membership_snapshot_id": snapshot["snapshot_id"],
            "membership_source_snapshot_at": snapshot["source_snapshot_at"],
            "membership_recorded_at": snapshot["recorded_at"],
            "limit_up_source": "tdx_zt_event",
            "fund_source": aggregate_meta["source"],
            "flow_contract_version": FLOW_CONTRACT_VERSION,
            "unit": aggregate_meta["unit"],
        },
        "order": (
            "limit_up_count_desc,max_lbts_desc,main_force_inflow_desc;"
            "display_order_not_a_validated_score"
        ),
        "lifecycle": "not_evaluated",
        "tradeability": "not_evaluated",
        "ranking_integration": "disabled",
        "research_only": True,
    }


__all__ = ["build_hotspot_evidence"]
