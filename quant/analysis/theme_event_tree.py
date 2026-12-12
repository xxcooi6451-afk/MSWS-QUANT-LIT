"""题材事件树：涨停原因/题材标签聚类 → 节点挂成分与板位。

纯本地、零网络。输入为天梯行 + 可选 zt_reason；输出可核对的树结构。
"""
from __future__ import annotations

import re
from typing import Any

_SPLIT_RE = re.compile(r"[+/｜|、，,;；\s]+")
_NOISE = frozenset({
    "", "-", "—", "无", "其他", "其它", "未知", "nan", "none", "null",
})


def normalize_theme_label(raw: str) -> str:
    """归一题材标签：去空白、去常见噪声后缀。"""
    s = str(raw or "").strip()
    if not s:
        return ""
    for suf in ("概念", "板块", "题材"):
        if len(s) > 2 and s.endswith(suf):
            s = s[: -len(suf)].strip()
    return s


def split_theme_labels(raw: str) -> list[str]:
    """把「机器人+人形机器人」拆成多标签，保序去重。"""
    text = str(raw or "").strip()
    if not text:
        return []
    parts = _SPLIT_RE.split(text)
    out: list[str] = []
    seen: set[str] = set()
    for p in parts:
        lab = normalize_theme_label(p)
        key = lab.lower()
        if not lab or key in _NOISE or key in seen:
            continue
        seen.add(key)
        out.append(lab)
    if not out:
        lab = normalize_theme_label(text)
        if lab and lab.lower() not in _NOISE:
            out.append(lab)
    return out


def _stock_row(
    *,
    code: str,
    name: str,
    lbts: int,
    reason: str,
    theme: str,
    board_type: str = "",
    source: str = "",
) -> dict[str, Any]:
    return {
        "code": code,
        "name": name or "",
        "lbts": int(lbts or 0),
        "reason": reason or "",
        "theme": theme or reason or "",
        "board_type": board_type or "",
        "source": source or "",
    }


def build_event_tree(
    stocks: list[dict[str, Any]],
    *,
    reasons_by_code: dict[str, dict[str, Any]] | None = None,
    min_node_size: int = 1,
) -> dict[str, Any]:
    """由涨停列表构建题材事件树。

    Parameters
    ----------
    stocks:
        天梯行，至少含 code；推荐 lbts/name/theme/board_type。
    reasons_by_code:
        code → {reason, theme, source}；覆盖或补齐 stocks 的 theme。
    """
    reasons_by_code = reasons_by_code or {}
    nodes: dict[str, dict[str, Any]] = {}
    untagged: list[dict[str, Any]] = []
    tagged_codes: set[str] = set()

    for s in stocks:
        code = "".join(ch for ch in str(s.get("code") or "") if ch.isdigit())[-6:]
        if len(code) != 6:
            continue
        extra = reasons_by_code.get(code) or {}
        reason = str(
            extra.get("reason")
            or s.get("reason")
            or extra.get("theme")
            or s.get("theme")
            or ""
        ).strip()
        theme_raw = str(extra.get("theme") or s.get("theme") or reason).strip()
        labels = split_theme_labels(theme_raw) or split_theme_labels(reason)
        row = _stock_row(
            code=code,
            name=str(s.get("name") or ""),
            lbts=int(s.get("lbts") or 0),
            reason=reason or theme_raw,
            theme=theme_raw or reason,
            board_type=str(s.get("board_type") or ""),
            source=str(extra.get("source") or s.get("source") or ""),
        )
        if not labels:
            untagged.append(row)
            continue
        tagged_codes.add(code)
        # 主标签 = 第一个；其余挂为 secondary 关联（仍进各自节点）
        for i, lab in enumerate(labels):
            node = nodes.setdefault(
                lab,
                {
                    "id": f"tree:{lab}",
                    "label": lab,
                    "count": 0,
                    "max_lbts": 0,
                    "stocks": [],
                    "_codes": set(),
                },
            )
            if code in node["_codes"]:
                continue
            node["_codes"].add(code)
            stock_entry = dict(row)
            stock_entry["primary"] = i == 0
            node["stocks"].append(stock_entry)
            node["count"] = len(node["stocks"])
            node["max_lbts"] = max(node["max_lbts"], stock_entry["lbts"])

    node_list: list[dict[str, Any]] = []
    for lab, node in nodes.items():
        if node["count"] < min_node_size:
            continue
        stocks_sorted = sorted(
            node["stocks"],
            key=lambda x: (-x["lbts"], x["code"]),
        )
        node_list.append({
            "id": node["id"],
            "label": lab,
            "count": node["count"],
            "max_lbts": node["max_lbts"],
            "stocks": stocks_sorted,
        })

    node_list.sort(key=lambda n: (-n["count"], -n["max_lbts"], n["label"]))

    zt_total = len({
        "".join(ch for ch in str(s.get("code") or "") if ch.isdigit())[-6:]
        for s in stocks
        if len("".join(ch for ch in str(s.get("code") or "") if ch.isdigit())[-6:]) == 6
    })
    reason_hit = len(tagged_codes)
    degraded = reason_hit == 0 and zt_total > 0

    return {
        "ok": True,
        "degraded": degraded,
        "degraded_reason": "原因未入库" if degraded else "",
        "zt_total": zt_total,
        "reason_hit": reason_hit,
        "reason_coverage": round(reason_hit / zt_total, 4) if zt_total else 0.0,
        "node_count": len(node_list),
        "nodes": node_list,
        "untagged": untagged,
    }


def reasons_index(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """list[{code,reason,theme,source}] → by code。"""
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        code = "".join(ch for ch in str(r.get("code") or "") if ch.isdigit())[-6:]
        if len(code) != 6:
            continue
        out[code] = {
            "reason": str(r.get("reason") or "").strip(),
            "theme": str(r.get("theme") or r.get("reason") or "").strip(),
            "source": str(r.get("source") or "").strip(),
        }
    return out
