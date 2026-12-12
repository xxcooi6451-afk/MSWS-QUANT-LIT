"""利润调整台账：仅 CONFIRMED 项计入 P3，草稿不自动生效。"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[2]
_LEDGER_DIR = Path(
    os.environ.get("VIBE_VALUATION_LEDGER_DIR")
    or (_ROOT / "home" / "data" / "valuation" / "adjustments")
)


def _code6(symbol: str) -> str:
    digits = "".join(ch for ch in str(symbol or "") if ch.isdigit())[-6:]
    return digits if len(digits) == 6 else ""


def ledger_path(symbol: str) -> Path:
    _LEDGER_DIR.mkdir(parents=True, exist_ok=True)
    return _LEDGER_DIR / f"{_code6(symbol)}.json"


def load_adjustment_ledger(symbol: str) -> dict[str, Any]:
    code = _code6(symbol)
    if not code:
        return {"code": "", "items": [], "status": "empty"}
    path = ledger_path(code)
    if not path.is_file():
        return {
            "code": code,
            "items": [],
            "status": "empty",
            "path": str(path),
            "note": "无调整台账文件；P3=P2",
        }
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.exception("read adjustment ledger failed: %s", path)
        return {
            "code": code,
            "items": [],
            "status": "error",
            "path": str(path),
            "note": "台账读取失败；P3=P2",
        }
    items = list(data.get("items") or []) if isinstance(data, dict) else []
    return {
        "code": code,
        "items": items,
        "status": "ok",
        "path": str(path),
        "note": data.get("note") if isinstance(data, dict) else "",
    }


def apply_confirmed_adjustments(
    p2: float | None,
    ledger: dict[str, Any] | None,
    *,
    report_date: str | None = None,
) -> tuple[float | None, list[dict[str, Any]], str]:
    """P3 = P2 + Σ(经审核税后调整)。返回 (P3, 已应用项, note)。"""
    if p2 is None:
        return None, [], "P2 缺失，无法计算 P3"
    items = list((ledger or {}).get("items") or [])
    applied: list[dict[str, Any]] = []
    total = 0.0
    rd = str(report_date or "")[:10]
    for raw in items:
        if not isinstance(raw, dict):
            continue
        if str(raw.get("review_status") or "").upper() != "CONFIRMED":
            continue
        item_rd = str(raw.get("report_date") or "")[:10]
        if rd and item_rd and item_rd != rd:
            continue
        amt_raw = raw.get("amount_after_tax")
        try:
            amt = float(amt_raw) if amt_raw is not None else 0.0
        except (TypeError, ValueError):
            continue
        if amt != amt:
            continue
        direction = str(raw.get("direction") or "add").lower()
        delta = amt if direction != "subtract" else -amt
        total += delta
        applied.append({
            "id": raw.get("id"),
            "amount_after_tax": amt,
            "direction": direction,
            "evidence": raw.get("evidence"),
            "source": raw.get("source"),
            "report_date": item_rd,
        })
    p3 = float(p2) + total
    if not applied:
        return p3, [], "无 CONFIRMED 调整项；P3=P2"
    return p3, applied, f"已应用 {len(applied)} 项审核调整，合计 {total:+.2f}"


def ensure_ledger_stub(symbol: str) -> Path:
    """若不存在则写入空台账模板，便于人工补证据。"""
    code = _code6(symbol)
    path = ledger_path(code)
    if path.is_file():
        return path
    stub = {
        "code": code,
        "note": "仅 review_status=CONFIRMED 的项进入 P3；DRAFT 不自动生效",
        "items": [
            {
                "id": "adj_example",
                "report_date": "",
                "amount_after_tax": 0.0,
                "direction": "add",
                "source": "附注/公告",
                "evidence": "",
                "recurring": False,
                "review_status": "DRAFT",
            }
        ],
    }
    path.write_text(
        json.dumps(stub, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path
