"""题材挖掘后：细化三级题材 + 三源重合锁定。

层级（展示细化，不改 AI 叙事原文）：
  L1 赛道 —— TDX 行业 HY / 宽口径
  L2 概念 —— TDX 概念 GN（可交易索引）
  L3 细题材 —— AI 主线/支线交易标签（催化点）

重合锁定（三源交叉）：
  TDX 基座 ∩ AI 提炼 ∩ 市场涨停/事件树
  ≥2 源命中 → 锁定；优先展示含市场涨停源的锁
  锁定题材下挂当日涨停成分，按板高/代码排序
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from quant.analysis.theme_alias import normalize_theme_label
from quant.analysis.theme_event_tree import split_theme_labels


def _norm(name: str) -> str:
    return normalize_theme_label(str(name or "").strip())


def _i(v: Any, default: int = 0) -> int:
    try:
        if v is None or v == "":
            return default
        return int(v)
    except (TypeError, ValueError):
        return default


def _f(v: Any, default: float = 0.0) -> float:
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _code6(raw: Any) -> str:
    digits = "".join(ch for ch in str(raw or "") if ch.isdigit())
    return digits[-6:] if len(digits) >= 6 else ""


def _labels_of(*raws: Any) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in raws:
        for lab in split_theme_labels(str(raw or "")):
            key = _norm(lab).lower()
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(_norm(lab) or lab)
    return out


def _name_hit(a: str, b: str) -> bool:
    """双向包含或归一相等 → 题材名命中。"""
    x, y = _norm(a), _norm(b)
    return bool(
        x
        and y
        and (
            x == y
            or x.lower() == y.lower()
            or (len(x) >= 2 and len(y) >= 2 and (x in y or y in x))
        )
    )


def _theme_in_set(name: str, pool: Sequence[str]) -> bool:
    return any(_name_hit(name, p) for p in pool)


def _build_ai_tiers(
    ai: Mapping[str, Any],
    l1: list[dict[str, Any]],
    l2: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    l3: list[dict[str, Any]] = []
    seen: set[str] = set()
    for role, items in (
        ("primary", ai.get("primary_themes") or []),
        ("secondary", ai.get("secondary_themes") or []),
    ):
        for item in items or []:
            if not isinstance(item, Mapping):
                continue
            name = _norm(str(item.get("name") or ""))
            if not name or name.lower() in seen:
                continue
            seen.add(name.lower())
            l3.append(
                {
                    "name": name,
                    "role": role,
                    "confidence": _f(item.get("confidence")),
                    "catalyst": str(item.get("catalyst") or ""),
                    "why": str(item.get("why") or ""),
                    "verify_tier": str(item.get("verify_tier") or ""),
                    "evidence_ids": list(
                        item.get("valid_ids") or item.get("evidence_ids") or []
                    ),
                    "parent_l2": next(
                        (x["name"] for x in l2 if _name_hit(name, x["name"])), ""
                    ),
                    "parent_l1": next(
                        (x["name"] for x in l1 if _name_hit(name, x["name"])), ""
                    ),
                    "source": "ai",
                }
            )
    return l3


def build_theme_tiers(
    *,
    tdx_concepts: Sequence[Mapping[str, Any]] | None = None,
    ai: Mapping[str, Any] | None = None,
    on_ladder: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """从 TDX + AI 挖题材结果细化 L1/L2/L3（程序组装，不改 AI 原文）。"""
    concepts = list(tdx_concepts or [])
    ai = ai or {}
    ladder = on_ladder or {}

    l1: list[dict[str, Any]] = []
    l2: list[dict[str, Any]] = []
    for c in concepts:
        name = _norm(str(c.get("name") or ""))
        if not name:
            continue
        kind = str(c.get("kind") or "").upper()
        row = {
            "name": name,
            "kind": kind,
            "member_count": _i(c.get("member_count")),
            "concept_id": str(c.get("concept_id") or ""),
            "source": "tdx",
        }
        if kind == "HY":
            l1.append(row)
        elif kind in ("GN", "FG"):
            l2.append(row)

    # 天梯自带 theme 升为 L2 候选（若尚未有）
    for lab in _labels_of(ladder.get("theme"), ladder.get("reason")):
        if not _theme_in_set(lab, [x["name"] for x in l2]):
            l2.append(
                {
                    "name": lab,
                    "kind": "LADDER",
                    "member_count": 0,
                    "concept_id": "",
                    "source": "ladder",
                }
            )

    l1.sort(key=lambda r: (r.get("member_count") or 9999, r["name"]))
    l2.sort(key=lambda r: (r.get("member_count") or 9999, r["name"]))

    l3 = _build_ai_tiers(ai, l1, l2)

    return {
        "l1": l1[:8],
        "l2": l2[:12],
        "l3": l3[:8],
        "counts": {"l1": len(l1), "l2": len(l2), "l3": len(l3)},
    }


def _market_index(
    tree_nodes: Sequence[Mapping[str, Any]] | None,
    ladder_rows: Sequence[Mapping[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """归一题材名 → {label, stocks[], max_lbts, count, sources}。"""
    idx: dict[str, dict[str, Any]] = {}

    def _ensure(lab: str) -> dict[str, Any]:
        key = _norm(lab).lower()
        if key not in idx:
            idx[key] = {
                "label": _norm(lab) or lab,
                "stocks": [],
                "_codes": set(),
                "max_lbts": 0,
                "count": 0,
                "sources": set(),
            }
        return idx[key]

    def _add_stock(bucket: dict[str, Any], stock: Mapping[str, Any], src: str) -> None:
        code = _code6(stock.get("code"))
        if not code or code in bucket["_codes"]:
            return
        bucket["_codes"].add(code)
        lbts = _i(stock.get("lbts"))
        bucket["stocks"].append(
            {
                "code": code,
                "name": str(stock.get("name") or ""),
                "lbts": lbts,
                "board_type": str(stock.get("board_type") or ""),
                "theme": str(stock.get("theme") or bucket["label"]),
                "primary": bool(stock.get("primary", True)),
            }
        )
        bucket["max_lbts"] = max(bucket["max_lbts"], lbts)
        bucket["count"] = len(bucket["stocks"])
        bucket["sources"].add(src)

    for n in tree_nodes or []:
        lab = str(n.get("label") or n.get("name") or "")
        if not lab:
            continue
        bucket = _ensure(lab)
        bucket["sources"].add("event_tree")
        for s in n.get("stocks") or []:
            _add_stock(bucket, s, "event_tree")

    for s in ladder_rows or []:
        for lab in _labels_of(s.get("theme"), s.get("reason"), s.get("best_concept")):
            bucket = _ensure(lab)
            bucket["sources"].add("ladder")
            _add_stock(bucket, s, "ladder")

    # 冻结
    for bucket in idx.values():
        bucket["sources"] = sorted(bucket["sources"])
        bucket.pop("_codes", None)
        bucket["stocks"] = sorted(
            bucket["stocks"],
            key=lambda r: (-_i(r.get("lbts")), str(r.get("code") or "")),
        )
    return idx


def _match_market(
    name: str,
    market_idx: Mapping[str, dict[str, Any]],
) -> dict[str, Any] | None:
    direct = market_idx.get(_norm(name).lower())
    if direct:
        return direct
    for bucket in market_idx.values():
        if _name_hit(name, str(bucket.get("label") or "")):
            return bucket
    return None


def _lock_kind(sources: list[str], locked: bool, soft: bool) -> str:
    if len(sources) >= 3:
        return "三源锁"
    if locked and len(sources) >= 2:
        return "双源锁"
    if soft:
        return "市场弱锁"
    return "未锁"


def _candidate_evidence(
    label: str,
    tdx_names: list[str],
    ai_names: list[str],
    market_idx: Mapping[str, dict[str, Any]],
) -> tuple[list[str], dict[str, Any] | None, bool]:
    sources = []
    if _theme_in_set(label, tdx_names):
        sources.append("tdx")
    if _theme_in_set(label, ai_names):
        sources.append("ai")
    market = _match_market(label, market_idx)
    hit_market = market is not None and int(market.get("count") or 0) > 0
    if hit_market:
        sources.append("market")
    return sources, market, hit_market


def _candidate_meta(meta: Mapping[str, Any] | None) -> dict[str, Any]:
    return {
        "parent_l1": (meta or {}).get("parent_l1") or "",
        "parent_l2": (meta or {}).get("parent_l2") or "",
        "role": (meta or {}).get("role") or "",
        "confidence": _f((meta or {}).get("confidence")),
        "catalyst": str((meta or {}).get("catalyst") or ""),
    }


def _soft_lock(
    sources: list[str],
    locked: bool,
    market: dict[str, Any] | None,
    hit_market: bool,
) -> bool:
    return (
        not locked
        and hit_market
        and int(market.get("count") or 0) >= 3
        and "ai" in sources
    )


def _lock_candidate(
    name: str,
    level: str,
    meta: Mapping[str, Any] | None,
    seen: set[str],
    tdx_names: list[str],
    ai_names: list[str],
    market_idx: Mapping[str, dict[str, Any]],
    min_sources: int,
) -> dict[str, Any] | None:
    label = _norm(name)
    if not label or label.lower() in seen:
        return None
    seen.add(label.lower())

    sources, market, hit_market = _candidate_evidence(
        label, tdx_names, ai_names, market_idx
    )
    locked = len(sources) >= int(min_sources)
    soft = _soft_lock(sources, locked, market, hit_market)
    if soft:
        locked = True
    stocks = list((market or {}).get("stocks") or []) if hit_market or soft else []
    return {
        "theme": label,
        "level": level,
        **_candidate_meta(meta),
        "sources": sources,
        "source_n": len(sources),
        "locked": locked,
        "lock_kind": _lock_kind(sources, locked, soft),
        "stock_n": len(stocks),
        "max_lbts": _i((market or {}).get("max_lbts"))
        if market
        else max((_i(stock.get("lbts")) for stock in stocks), default=0),
        "stocks": stocks,
    }


def _collect_lock_candidates(
    tiers: Mapping[str, Any],
    tdx_names: list[str],
    ai_names: list[str],
    market_idx: Mapping[str, dict[str, Any]],
    min_sources: int,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for level in ("l3", "l2", "l1"):
        for row in tiers.get(level) or []:
            candidate = _lock_candidate(
                str(row.get("name") or ""),
                level.upper(),
                row,
                seen,
                tdx_names,
                ai_names,
                market_idx,
                min_sources,
            )
            if candidate is not None:
                candidates.append(candidate)
    return candidates


def _lock_sort_key(row: Mapping[str, Any]) -> tuple:
    return (
        -int(row.get("source_n") or 0),
        -int(row.get("stock_n") or 0),
        -int(row.get("max_lbts") or 0),
        0 if row.get("level") == "L3" else (1 if row.get("level") == "L2" else 2),
        -_f(row.get("confidence")),
        str(row.get("theme") or ""),
    )


def _market_sort_key(row: Mapping[str, Any]) -> tuple[int, int]:
    return -int(row.get("stock_n") or 0), -int(row.get("max_lbts") or 0)


def _source_names(
    tdx_concepts: Sequence[Mapping[str, Any]] | None,
    ai: Mapping[str, Any],
) -> tuple[list[str], list[str]]:
    tdx_names = [
        _norm(str(concept.get("name") or ""))
        for concept in (tdx_concepts or [])
        if _norm(str(concept.get("name") or ""))
    ]
    ai_names: list[str] = []
    items = list(ai.get("primary_themes") or []) + list(
        ai.get("secondary_themes") or []
    )
    for item in items:
        if isinstance(item, Mapping):
            name = _norm(str(item.get("name") or ""))
            if name:
                ai_names.append(name)
    return tdx_names, ai_names


def lock_theme_overlap(
    tiers: Mapping[str, Any],
    *,
    tdx_concepts: Sequence[Mapping[str, Any]] | None = None,
    ai: Mapping[str, Any] | None = None,
    tree_nodes: Sequence[Mapping[str, Any]] | None = None,
    ladder_rows: Sequence[Mapping[str, Any]] | None = None,
    min_sources: int = 2,
    tag_top_n: int = 10,
) -> dict[str, Any]:
    """三级题材 × 三源重合锁定，输出标签 + 涨停个股表。"""
    ai = ai or {}
    tdx_names, ai_names = _source_names(tdx_concepts, ai)

    market_idx = _market_index(tree_nodes, ladder_rows)

    candidates = _collect_lock_candidates(
        tiers, tdx_names, ai_names, market_idx, min_sources
    )

    locked_rows = [c for c in candidates if c.get("locked")]
    locked_rows.sort(key=_lock_sort_key)
    # 未锁但有市场重合的也进全表（靠后）
    unlocked_mkt = [
        c for c in candidates if not c.get("locked") and int(c.get("stock_n") or 0) > 0
    ]
    unlocked_mkt.sort(key=_market_sort_key)
    themes_out = locked_rows + unlocked_mkt
    tags = [
        {
            "theme": t["theme"],
            "level": t["level"],
            "lock_kind": t["lock_kind"],
            "source_n": t["source_n"],
            "stock_n": t["stock_n"],
            "max_lbts": t["max_lbts"],
            "sources": t["sources"],
        }
        for t in locked_rows[: max(1, int(tag_top_n))]
    ]
    return {
        "tags": tags,
        "themes": themes_out,
        "locked_n": len(locked_rows),
        "theme_n": len(themes_out),
        "min_sources": int(min_sources),
        "market_theme_n": len(market_idx),
        "note": "TDX×AI×市场涨停 三级细化重合锁定（程序锁，非改 AI 叙事）",
    }


def attach_tiers_and_lock(
    mine: Mapping[str, Any],
    *,
    tree_nodes: Sequence[Mapping[str, Any]] | None = None,
    ladder_rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """挂到 dig 结果：theme_tiers + theme_lock。"""
    out = dict(mine or {})
    tdx = list(out.get("tdx_base") or [])
    ai = out.get("ai") or {}
    tiers = build_theme_tiers(
        tdx_concepts=tdx,
        ai=ai if isinstance(ai, Mapping) else {},
        on_ladder=out.get("on_ladder")
        if isinstance(out.get("on_ladder"), Mapping)
        else {},
    )
    lock = lock_theme_overlap(
        tiers,
        tdx_concepts=tdx,
        ai=ai if isinstance(ai, Mapping) else {},
        tree_nodes=tree_nodes,
        ladder_rows=ladder_rows,
    )
    out["theme_tiers"] = tiers
    out["theme_lock"] = lock
    return out
