"""个股题材自动挖掘：TDX 概念基座 + 外部 LLM 专业研判。

G7：零网络符号，LLM 出口经 quant.services.llm_client。
P3：主线题材强制 evidence_ids；服务端核对 verified/partial/unverified。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

from quant.services.llm_client import chat_completion

SYSTEM_PROMPT = """你是一名A股短线题材研究员，擅长从通达信概念标签中提炼「交易级题材」。
要求：
1. 以给定的 TDX 概念/涨停/事件树为证据基座，不得虚构公司未覆盖的硬概念；
可在此基础上做外部研判（主线/支线、催化、辨识度、拥挤度）。
2. 过滤宽泛噪声标签（如纯指数、含B股、昨日涨停等），优先具体可交易题材。
3. 每个 primary_themes 必须附带 evidence_ids
（从用户消息「可用证据 ID」中挑选，禁止编造 ID）。
4. 输出必须是严格 JSON（不要 Markdown 围栏），结构如下：
{
  "primary_themes": [
    {"name":"...", "confidence":0.0, "why":"...", "catalyst":"...",
     "evidence_ids":["gn:...","zt:..."]}
  ],
  "secondary_themes": [
    {"name":"...", "confidence":0.0, "why":"...", "evidence_ids":["..."]}
  ],
  "discarded_tdx_tags": ["..."],
  "narrative": "一句话主线叙事",
  "crowd_risk": "低|中|高",
  "actionable_notes": ["..."],
  "vs_tdx": "与TDX标签相比，你新增/强调了什么"
}
confidence 为 0~1。primary_themes 1~3 个，secondary_themes 0~4 个。
evidence_ids 格式仅限：zt:YYYY-MM-DD:代码、gn:概念名、hy:行业名、tree:节点名。
"""

_NOISE_HINTS = (
    "含B股",
    "含H股",
    "昨日",
    "今日",
    "涨停",
    "跌停",
    "融资融券",
    "沪股通",
    "深股通",
    "标普道琼斯",
    "富时罗素",
    "MSCI",
    "微盘股",
    "破净",
    "低市净",
    "高股息",
)

_TIER_VERIFIED = "verified"
_TIER_PARTIAL = "partial"
_TIER_UNVERIFIED = "unverified"
_TIER_SKIPPED = "skipped"


def evidence_mode_on() -> bool:
    flag = (os.environ.get("VIBE_THEME_MINE_EVIDENCE") or "1").strip().lower()
    return flag not in ("0", "off", "false", "no")


def _filter_tdx_concepts(concepts: list[dict], *, limit: int = 24) -> list[dict]:
    """保留较具体的 GN/HY，去掉明显噪声。"""
    kept = []
    for c in concepts:
        name = str(c.get("name") or "")
        kind = str(c.get("kind") or "")
        if kind not in ("GN", "HY", "FG"):
            continue
        if any(h in name for h in _NOISE_HINTS):
            continue
        mc = int(c.get("member_count") or 0)
        if kind == "GN" and mc > 1200:
            continue
        kept.append(
            {
                "name": name,
                "kind": kind,
                "member_count": mc,
                "concept_id": c.get("concept_id") or "",
            }
        )
    kept.sort(
        key=lambda x: (
            0 if x["kind"] == "GN" else 1,
            x["member_count"] or 9999,
            x["name"],
        )
    )
    return kept[:limit]


def _extract_json(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    if not text:
        raise ValueError("empty LLM response")
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        obj = json.loads(m.group(1).strip())
        if isinstance(obj, dict):
            return obj
    i, j = text.find("{"), text.rfind("}")
    if i >= 0 and j > i:
        obj = json.loads(text[i : j + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("LLM response is not JSON object")


def build_evidence_catalog(
    stock: dict[str, Any],
    *,
    tree_nodes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """从 TDX 基座/涨停/事件树生成可用证据 ID 目录。"""
    code = "".join(ch for ch in str(stock.get("code") or "") if ch.isdigit())[-6:]
    concepts = _filter_tdx_concepts(stock.get("tdx_concepts") or [], limit=40)
    zt = stock.get("zt_history") or []
    ladder = stock.get("on_ladder")

    ids: list[str] = []
    by_id: dict[str, dict[str, Any]] = {}

    def _add(eid: str, meta: dict[str, Any]) -> None:
        if not eid or eid in by_id:
            return
        by_id[eid] = meta
        ids.append(eid)

    for c in concepts:
        name = str(c.get("name") or "").strip()
        kind = str(c.get("kind") or "GN").upper()
        prefix = "hy" if kind == "HY" else "gn"
        if name:
            _add(f"{prefix}:{name}", {"type": prefix, "name": name, "raw": c})
        cid = str(c.get("concept_id") or "").strip()
        if cid and ":" in cid:
            k, _, rest = cid.partition(":")
            pref = "hy" if k.upper() == "HY" else "gn"
            if rest.strip():
                _add(
                    f"{pref}:{rest.strip()}",
                    {
                        "type": pref,
                        "name": rest.strip(),
                        "raw": c,
                    },
                )

    for z in zt:
        d = str(z.get("date") or "")[:10]
        if d and code:
            _add(f"zt:{d}:{code}", {"type": "zt", "date": d, "code": code, "raw": z})

    if ladder and code:
        d = str(ladder.get("date") or "").strip()[:10]
        if d:
            _add(
                f"zt:{d}:{code}",
                {
                    "type": "zt",
                    "date": d,
                    "code": code,
                    "raw": ladder,
                },
            )

    for n in tree_nodes or stock.get("event_tree_nodes") or []:
        label = str(n.get("label") or n.get("id") or "").strip()
        if not label:
            continue
        if label.startswith("tree:"):
            _add(label, {"type": "tree", "label": label[5:], "raw": n})
        else:
            _add(f"tree:{label}", {"type": "tree", "label": label, "raw": n})
        nid = str(n.get("id") or "").strip()
        if nid:
            _add(
                nid if nid.startswith("tree:") else f"tree:{nid}",
                {
                    "type": "tree",
                    "label": label,
                    "raw": n,
                },
            )

    blob = json.dumps({"code": code, "ids": ids}, ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
    return {
        "code": code,
        "ids": ids,
        "by_id": by_id,
        "snapshot_hash": digest,
        "counts": {
            "gn": sum(1 for i in ids if i.startswith(("gn:", "hy:"))),
            "zt": sum(1 for i in ids if i.startswith("zt:")),
            "tree": sum(1 for i in ids if i.startswith("tree:")),
        },
    }


def _normalize_evidence_id(eid: str) -> str:
    s = str(eid or "").strip()
    if not s:
        return ""
    # GN:xxx / HY:xxx → gn:/hy:
    if s.upper().startswith("GN:"):
        return "gn:" + s.split(":", 1)[1].strip()
    if s.upper().startswith("HY:"):
        return "hy:" + s.split(":", 1)[1].strip()
    return s


def verify_evidence_ids(
    evidence_ids: list[Any],
    catalog: dict[str, Any],
) -> dict[str, Any]:
    """核对单条题材的 evidence_ids。"""
    by_id = catalog.get("by_id") or {}
    raw_ids = [str(x).strip() for x in (evidence_ids or []) if str(x).strip()]
    valid: list[str] = []
    invalid: list[str] = []
    for eid in raw_ids:
        norm = _normalize_evidence_id(eid)
        if norm in by_id or eid in by_id:
            valid.append(norm if norm in by_id else eid)
        else:
            invalid.append(eid)
    if not raw_ids:
        tier = _TIER_UNVERIFIED
    elif invalid and valid:
        tier = _TIER_PARTIAL
    elif invalid and not valid:
        tier = _TIER_UNVERIFIED
    else:
        tier = _TIER_VERIFIED
    return {
        "evidence_ids": raw_ids,
        "valid_ids": valid,
        "invalid_ids": invalid,
        "verify_tier": tier,
    }


def verify_ai_payload(
    parsed: dict[str, Any],
    catalog: dict[str, Any],
) -> dict[str, Any]:
    """核对 AI JSON：主线必须有可验证证据；返回分档与标注后的 themes。"""
    prim = list(parsed.get("primary_themes") or [])
    sec = list(parsed.get("secondary_themes") or [])

    def _annotate(items: list[Any]) -> list[dict[str, Any]]:
        out = []
        for it in items:
            if not isinstance(it, dict):
                continue
            row = dict(it)
            ev = verify_evidence_ids(row.get("evidence_ids") or [], catalog)
            row["evidence_ids"] = ev["evidence_ids"]
            row["valid_ids"] = ev["valid_ids"]
            row["invalid_ids"] = ev["invalid_ids"]
            row["verify_tier"] = ev["verify_tier"]
            out.append(row)
        return out

    prim_a = _annotate(prim)
    sec_a = _annotate(sec)
    parsed = dict(parsed)
    parsed["primary_themes"] = prim_a
    parsed["secondary_themes"] = sec_a

    if parsed.get("parse_error") or not prim_a:
        tier = _TIER_UNVERIFIED
    else:
        tiers = [t.get("verify_tier") for t in prim_a]
        if all(t == _TIER_VERIFIED for t in tiers):
            tier = _TIER_VERIFIED
        elif all(t == _TIER_UNVERIFIED for t in tiers):
            tier = _TIER_UNVERIFIED
        else:
            tier = _TIER_PARTIAL

    return {
        "ai": parsed,
        "verify_tier": tier,
        "evidence_snapshot_hash": catalog.get("snapshot_hash") or "",
        "evidence_catalog_counts": catalog.get("counts") or {},
        "available_evidence_ids": list(catalog.get("ids") or [])[:80],
    }


def build_user_prompt(
    stock: dict[str, Any],
    *,
    catalog: dict[str, Any] | None = None,
) -> str:
    code = stock.get("code") or ""
    name = stock.get("name") or ""
    concepts = _filter_tdx_concepts(stock.get("tdx_concepts") or [])
    zt = stock.get("zt_history") or []
    ladder = stock.get("on_ladder")
    catalog = catalog or build_evidence_catalog(stock)
    lines = [
        f"股票：{name}（{code}）",
        f"TDX 题材基座（已初筛，共 {len(concepts)} 条）：",
        json.dumps(concepts, ensure_ascii=False),
        f"近端涨停记录：{json.dumps(zt[:10], ensure_ascii=False)}",
    ]
    if ladder:
        lines.append(
            "今日连板天梯："
            + json.dumps(
                {
                    "lbts": ladder.get("lbts"),
                    "theme": ladder.get("theme"),
                    "board_type": ladder.get("board_type"),
                    "date": ladder.get("date"),
                },
                ensure_ascii=False,
            )
        )
    lines.append(
        "可用证据 ID（primary_themes.evidence_ids 必须从此列表选取）："
        + json.dumps(catalog.get("ids") or [], ensure_ascii=False)
    )
    lines.append(
        "请基于以上 TDX 证据做外部专业题材研判，输出交易可用的主线/支线题材 JSON；"
        "每个主线题材至少 1 个 evidence_ids。"
    )
    return "\n".join(lines)


def _verify_theme_payload(parsed, catalog):
    if evidence_mode_on():
        checked = verify_ai_payload(parsed, catalog)
        return checked["ai"], checked["verify_tier"], {
            "snapshot_hash": checked["evidence_snapshot_hash"],
            "catalog_counts": checked["evidence_catalog_counts"],
            "available_ids_sample": checked["available_evidence_ids"][:40],
        }
    return parsed, _TIER_SKIPPED, {
        "snapshot_hash": catalog.get("snapshot_hash"),
        "disabled": True,
    }


def _attach_theme_lock(result, tree_nodes, ladder_rows):
    try:
        from quant.analysis.theme_mine_lock import attach_tiers_and_lock

        return attach_tiers_and_lock(
            result,
            tree_nodes=tree_nodes,
            ladder_rows=ladder_rows,
        )
    except Exception:
        result.setdefault(
            "theme_tiers",
            {"l1": [], "l2": [], "l3": [], "counts": {"l1": 0, "l2": 0, "l3": 0}},
        )
        result.setdefault(
            "theme_lock",
            {
                "tags": [],
                "themes": [],
                "locked_n": 0,
                "theme_n": 0,
                "note": "三级锁定组装失败",
            },
        )
        return result


def _persist_theme_result(result, runs_dir):
    if not runs_dir:
        return result
    output_dir = Path(runs_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fp = output_dir / f"theme_mine_{result['id']}.json"
    with fp.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    result["path"] = str(fp)
    return result


def mine_themes(
    stock: dict[str, Any],
    *,
    model: str,
    base_url: str,
    api_key: str,
    runs_dir: str | None = None,
    temperature: float = 0.25,
    tree_nodes: list[dict[str, Any]] | None = None,
    ladder_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """对单股执行 TDX+AI 题材挖掘，并做证据核对 + 三级重合锁定。"""
    code = stock.get("code") or ""
    catalog = build_evidence_catalog(stock, tree_nodes=tree_nodes)
    user_prompt = build_user_prompt(stock, catalog=catalog)
    tdx_used = _filter_tdx_concepts(stock.get("tdx_concepts") or [])
    content = chat_completion(
        base_url,
        api_key,
        model,
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        timeout=100,
    )
    try:
        parsed = _extract_json(content)
    except Exception as exc:
        parsed = {
            "primary_themes": [],
            "secondary_themes": [],
            "discarded_tdx_tags": [],
            "narrative": "",
            "crowd_risk": "中",
            "actionable_notes": [],
            "vs_tdx": "",
            "parse_error": str(exc),
            "raw": content[:2000],
        }

    ai, verify_tier, evidence_meta = _verify_theme_payload(parsed, catalog)

    result = {
        "id": uuid.uuid4().hex[:10],
        "code": code,
        "name": stock.get("name") or "",
        "model": model,
        "created": int(time.time()),
        "tdx_base": tdx_used,
        "on_ladder": stock.get("on_ladder"),
        "zt_history": (stock.get("zt_history") or [])[:10],
        "ai": ai,
        "verify_tier": verify_tier,
        "evidence": evidence_meta,
        "prompt": {"system": SYSTEM_PROMPT, "user": user_prompt},
    }
    result = _attach_theme_lock(result, tree_nodes, ladder_rows)
    return _persist_theme_result(result, runs_dir)
