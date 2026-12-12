"""A 股个股「转换策略池」。

仅服务 A 股个股（00/30/60/68）：轮动、主线交接、仓位转换等候选策略。
落盘：``deploy/data/strategies/conversion_pool.json``
NOT_REAL_INTENT。
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

INTENT_FLAG = "NOT_REAL_INTENT"
VERSION = 1
MARKET = "A_SHARE"  # 固定：仅 A 股个股
ALLOWED_STATUS = frozenset({"draft", "active", "paused", "archived"})
ALLOWED_STYLES = frozenset(
    {
        "trend",
        "mean_reversion",
        "event",
        "rotation",
        "handoff",
        "custom",
    }
)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PATH = ROOT / "deploy" / "data" / "strategies" / "conversion_pool.json"


def default_path() -> Path:
    return DEFAULT_PATH


def _empty() -> dict[str, Any]:
    return {
        "version": VERSION,
        "market": MARKET,
        "intent_flag": INTENT_FLAG,
        "note": "A股个股转换策略池（00/30/60/68）",
        "updated_at": None,
        "items": [],
    }


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return _empty()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return _empty()
    if not isinstance(raw, dict):
        return _empty()
    items = raw.get("items")
    if not isinstance(items, list):
        items = []
    out = _empty()
    out["items"] = [x for x in items if isinstance(x, dict)]
    out["updated_at"] = raw.get("updated_at")
    return out


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = dict(payload)
    body["version"] = VERSION
    body["market"] = MARKET
    body["intent_flag"] = INTENT_FLAG
    body["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _is_ashare_equity(code: str) -> bool:
    """粗判 A 股个股：保留 00/30/60/68；排除 15/16/18/5 等常见 ETF 前缀。"""
    c = str(code or "")
    if len(c) != 6 or not c.isdigit():
        return False
    if c.startswith(("15", "16", "18", "5")):
        return False
    return c.startswith(("00", "30", "60", "68"))


def _norm_symbols(raw: Any) -> list[str]:
    if not raw:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for x in raw if isinstance(raw, (list, tuple)) else [raw]:
        code = str(x or "").strip().upper()
        for prefix in ("SH", "SZ", "XSHG", "XSHE"):
            if code.startswith(prefix):
                code = code[len(prefix) :]
        code = "".join(ch for ch in code if ch.isdigit())[-6:]
        if len(code) != 6 or code in seen:
            continue
        if not _is_ashare_equity(code):
            continue
        seen.add(code)
        out.append(code)
    return out


def _normalize_item(raw: dict[str, Any], *, require_id: bool = False) -> dict[str, Any]:
    name = str(raw.get("name") or "").strip() or "未命名转换策略"
    style = str(raw.get("style") or "custom").strip().lower()
    if style not in ALLOWED_STYLES:
        style = "custom"
    status = str(raw.get("status") or "draft").strip().lower()
    if status not in ALLOWED_STATUS:
        status = "draft"
    market = str(raw.get("market") or MARKET).strip().upper()
    if market not in ("A_SHARE", "ASHARE", "A股"):
        raise ValueError("转换策略池仅接受 A 股个股（market=A_SHARE）")
    sid = str(raw.get("id") or "").strip()
    if require_id and not sid:
        raise ValueError("缺少策略 id")
    if not sid:
        sid = uuid.uuid4().hex[:10]
    now = int(time.time())
    return {
        "id": sid,
        "name": name,
        "market": MARKET,
        "universe": "ashare",
        "style": style,
        "status": status,
        "linked_strategy_id": str(raw.get("linked_strategy_id") or "").strip() or None,
        "linked_assembled": str(raw.get("linked_assembled") or "").strip() or None,
        "symbols": _norm_symbols(raw.get("symbols")),
        "params": dict(raw.get("params") or {}) if isinstance(raw.get("params"), dict) else {},
        "tags": [
            str(t).strip()
            for t in (raw.get("tags") or ["conversion"])
            if str(t).strip()
        ]
        or ["conversion"],
        "desc": str(raw.get("desc") or "").strip(),
        "created": int(raw.get("created") or now),
        "updated": now,
    }


def load_pool(path: str | Path | None = None) -> dict[str, Any]:
    return _read(Path(path) if path else default_path())


def list_items(
    path: str | Path | None = None,
    *,
    status: str | None = None,
) -> list[dict[str, Any]]:
    items = list(load_pool(path).get("items") or [])
    if status:
        st = str(status).strip().lower()
        items = [x for x in items if str(x.get("status") or "") == st]
    return items


def get_item(item_id: str, path: str | Path | None = None) -> dict[str, Any] | None:
    sid = str(item_id or "").strip()
    for row in list_items(path):
        if str(row.get("id")) == sid:
            return dict(row)
    return None


def upsert_item(
    raw: dict[str, Any],
    *,
    path: str | Path | None = None,
) -> dict[str, Any]:
    target = Path(path) if path else default_path()
    pool = _read(target)
    item = _normalize_item(raw)
    items = list(pool.get("items") or [])
    found = False
    for i, old in enumerate(items):
        if str(old.get("id")) == item["id"]:
            item["created"] = int(old.get("created") or item["created"])
            items[i] = item
            found = True
            break
    if not found:
        items.append(item)
    pool["items"] = items
    _write(target, pool)
    return item


def delete_item(item_id: str, *, path: str | Path | None = None) -> bool:
    target = Path(path) if path else default_path()
    pool = _read(target)
    sid = str(item_id or "").strip()
    before = len(pool.get("items") or [])
    pool["items"] = [x for x in (pool.get("items") or []) if str(x.get("id")) != sid]
    if len(pool["items"]) == before:
        return False
    _write(target, pool)
    return True


def set_status(
    item_id: str,
    status: str,
    *,
    path: str | Path | None = None,
) -> dict[str, Any] | None:
    row = get_item(item_id, path)
    if row is None:
        return None
    st = str(status or "").strip().lower()
    if st not in ALLOWED_STATUS:
        raise ValueError(f"非法 status: {status}")
    row["status"] = st
    return upsert_item(row, path=path)


def summarize(path: str | Path | None = None) -> dict[str, Any]:
    items = list_items(path)
    by_status: dict[str, int] = {}
    for row in items:
        st = str(row.get("status") or "draft")
        by_status[st] = by_status.get(st, 0) + 1
    return {
        "ok": True,
        "market": MARKET,
        "n": len(items),
        "by_status": by_status,
        "intent_flag": INTENT_FLAG,
        "note": "A股个股转换策略池",
    }
