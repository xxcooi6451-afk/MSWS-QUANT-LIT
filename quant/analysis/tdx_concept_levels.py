"""通达信所属概念 → 三级细化口径（细/中/宽 + 行业）。

实盘对照：个股资料里的概念列表（如华东数控：工业母机/高铁/…/芯片 + HY:T070401）。
层级按成分宽度切分，便于「细概念重合」确认主题，而不是宽标签虚火。
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

# 细概念：成分少、辨识度高；宽概念：成分多、易噪
_NARROW_MAX = 200
_MID_MAX = 450


def _i(v: Any, default: int = 0) -> int:
    try:
        if v is None or v == "":
            return default
        return int(v)
    except (TypeError, ValueError):
        return default


def _code6(raw: Any) -> str:
    digits = "".join(ch for ch in str(raw or "") if ch.isdigit())
    return digits[-6:] if len(digits) >= 6 else ""


def concept_level(kind: str, member_count: int) -> str:
    """HY→行业；GN 按成员数 → 细/中/宽概念。"""
    k = str(kind or "").upper()
    if k == "HY":
        return "行业"
    mc = _i(member_count)
    if mc <= 0:
        return "中概念"
    if mc <= _NARROW_MAX:
        return "细概念"
    if mc <= _MID_MAX:
        return "中概念"
    return "宽概念"


def normalize_concept_row(row: Mapping[str, Any]) -> dict[str, Any] | None:
    name = str(row.get("name") or "").strip()
    if not name:
        return None
    kind = str(row.get("kind") or "").upper()
    mc = _i(row.get("member_count"))
    level = concept_level(kind, mc)
    return {
        "name": name,
        "kind": kind,
        "concept_id": str(row.get("concept_id") or f"{kind}:{name}"),
        "member_count": mc,
        "level": level,
        "source": str(row.get("source") or ""),
    }


def _concept_rows(conn, norm_codes, kind_list):
    code_placeholders = ",".join("?" for _ in norm_codes)
    kind_placeholders = ",".join("?" for _ in kind_list)
    return conn.execute(
        f"""
        SELECT sc.code, c.concept_id, c.name, c.kind, c.member_count, c.source
        FROM stock_concept sc
        JOIN concept c ON c.concept_id = sc.concept_id
        WHERE sc.code IN ({code_placeholders})
          AND c.kind IN ({kind_placeholders})
        """,
        [*norm_codes, *kind_list],
    ).fetchall()


def _concept_from_row(row):
    if hasattr(row, "keys"):
        return _code6(row["code"]), normalize_concept_row(
            {
                "concept_id": row["concept_id"],
                "name": row["name"],
                "kind": row["kind"],
                "member_count": row["member_count"],
                "source": row["source"],
            }
        )
    return _code6(row[0]), normalize_concept_row(
        {
            "concept_id": row[1],
            "name": row[2],
            "kind": row[3],
            "member_count": row[4],
            "source": row[5],
        }
    )


def batch_concepts_for_codes(
    store: Any,
    codes: Sequence[str],
    *,
    kinds: Sequence[str] = ("GN", "HY"),
) -> dict[str, list[dict[str, Any]]]:
    """一次 SQL：code → 所属概念列表（细→宽排序）。"""
    out: dict[str, list[dict[str, Any]]] = {}
    norm_codes = [_code6(c) for c in codes]
    norm_codes = [c for c in norm_codes if len(c) == 6]
    if not norm_codes or store is None:
        return out
    conn = getattr(store, "conn", None)
    if conn is None:
        return out
    kind_list = [str(k).upper() for k in (kinds or ("GN", "HY"))]
    try:
        rows = _concept_rows(conn, norm_codes, kind_list)
    except Exception:
        return out

    tmp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        code, item = _concept_from_row(r)
        if not item or not code:
            continue
        key = item["name"].lower()
        if key in seen[code]:
            continue
        seen[code].add(key)
        tmp[code].append(item)

    level_rank = {"细概念": 0, "中概念": 1, "宽概念": 2, "行业": 3}
    for code, items in tmp.items():
        items.sort(
            key=lambda x: (
                level_rank.get(str(x.get("level")), 9),
                _i(x.get("member_count"), 9999),
                str(x.get("name") or ""),
            )
        )
        out[code] = items
    return out


def attach_tdx_concepts_to_stocks(
    stocks: Sequence[Mapping[str, Any]],
    concepts_by_code: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    """给流水线个股挂 tdx_concepts / 分级标签，供重合统计使用。"""
    out: list[dict[str, Any]] = []
    for raw in stocks or []:
        row = dict(raw)
        code = _code6(row.get("code"))
        concepts = [
            normalize_concept_row(c)
            for c in (concepts_by_code.get(code) or [])
        ]
        concepts = [c for c in concepts if c]
        row["tdx_concepts"] = concepts
        row["tdx_concept_names"] = [c["name"] for c in concepts]
        # 细→中优先作交易确认标签；行业/宽概念仍保留在全量列表
        row["tdx_fine_names"] = [
            c["name"] for c in concepts if c.get("level") in ("细概念", "中概念")
        ]
        row["tdx_hy_names"] = [
            c["name"] for c in concepts if c.get("level") == "行业"
        ]
        out.append(row)
    return out
