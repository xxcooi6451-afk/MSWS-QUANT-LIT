"""题材名称归一：别名 → 规范 ThemeNode 名。"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[2]
_DEFAULT_PATH = _REPO / "deploy" / "data" / "theme_alias.json"


@lru_cache(maxsize=4)
def load_alias_map(path: str | None = None) -> dict[str, str]:
    p = Path(path) if path is not None else _DEFAULT_PATH
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    aliases = raw.get("aliases") if isinstance(raw, dict) else {}
    out: dict[str, str] = {}
    for k, v in (aliases or {}).items():
        kk = str(k).strip()
        vv = str(v).strip()
        if kk and vv and not kk.startswith("_"):
            out[kk] = vv
            out[kk.replace("概念", "")] = vv
    return out


def clear_alias_map_cache() -> None:
    """别名 JSON 落盘后清缓存。"""
    load_alias_map.cache_clear()


def normalize_theme_label(name: str, *, alias_map: dict[str, str] | None = None) -> str:
    """规范化题材名：去空白/概念后缀 → 别名表 → 原名。"""
    lab = str(name or "").strip().lstrip("*")
    if not lab:
        return ""
    amap = alias_map if alias_map is not None else load_alias_map()
    if lab in amap:
        return amap[lab]
    bare = lab.removesuffix("概念")
    if bare in amap:
        return amap[bare]
    if lab.endswith("概念"):
        return bare
    return lab


def normalize_daily_items(
    items: list[dict[str, Any]],
    *,
    alias_map: dict[str, str] | None = None,
    attach_theme_id: bool = False,
    theme_store: Any | None = None,
) -> list[dict[str, Any]]:
    """合并同别名日榜项（zt_count/max_lbts/换手聚合）。

    attach_theme_id=True 时挂稳定 theme_id（读 ThemeMasterStore，缺主数据不强制写入）。
    """
    amap = alias_map if alias_map is not None else load_alias_map()
    buckets: dict[str, dict[str, Any]] = {}
    for it in items or []:
        raw = str(it.get("label") or it.get("name") or "").strip()
        lab = normalize_theme_label(raw, alias_map=amap)
        if not lab:
            continue
        hit = buckets.get(lab)
        if not hit:
            row = dict(it)
            row["label"] = lab
            row["raw_labels"] = [raw] if raw != lab else []
            buckets[lab] = row
            continue
        hit["zt_count"] = int(hit.get("zt_count") or 0) + int(it.get("zt_count") or 0)
        hit["max_lbts"] = max(
            int(hit.get("max_lbts") or 0), int(it.get("max_lbts") or 0)
        )
        # 换手：简单重均（按 zt_count 权重近似）
        a_n = int(hit.get("zt_count") or 1)
        b_n = int(it.get("zt_count") or 1)
        a_t = float(hit.get("avg_turnover") or 0)
        b_t = float(it.get("avg_turnover") or 0)
        if a_n + b_n > 0 and (a_t or b_t):
            hit["avg_turnover"] = round(
                (a_t * max(a_n - b_n, 1) + b_t * b_n) / max(a_n, 1), 4
            )
        hit["sum_amount_wan"] = float(hit.get("sum_amount_wan") or 0) + float(
            it.get("sum_amount_wan") or 0
        )
        hit["hsl_board_n"] = int(hit.get("hsl_board_n") or 0) + int(
            it.get("hsl_board_n") or 0
        )
        if raw and raw != lab:
            hit.setdefault("raw_labels", []).append(raw)
        # 合并 stocks
        sa = list(hit.get("stocks") or [])
        sb = list(it.get("stocks") or [])
        if sa or sb:
            seen = {str(s.get("code")) for s in sa if isinstance(s, dict)}
            for s in sb:
                if not isinstance(s, dict):
                    continue
                c = str(s.get("code") or "")
                if c and c not in seen:
                    sa.append(s)
                    seen.add(c)
            hit["stocks"] = sa
    out = list(buckets.values())
    out.sort(
        key=lambda x: (
            -int(x.get("zt_count") or 0),
            -float(x.get("avg_turnover") or 0),
            -int(x.get("max_lbts") or 0),
            str(x.get("label") or ""),
        )
    )
    if attach_theme_id:
        out = attach_theme_ids(out, store=theme_store, create_missing=False)
    return out


def attach_theme_ids(
    items: list[dict[str, Any]],
    *,
    store: Any | None = None,
    create_missing: bool = False,
) -> list[dict[str, Any]]:
    """为已归一 label 的条目挂 theme_id（可复用 Legacy→V2 适配逻辑）。"""
    try:
        from quant.theme.adapters.legacy_adapter import ensure_theme_ids
        from quant.theme.master.theme_master import ThemeMasterStore
    except Exception:
        return list(items or [])
    st = store if store is not None else ThemeMasterStore()
    return ensure_theme_ids(
        list(items or []), st, create_missing=bool(create_missing)
    )
