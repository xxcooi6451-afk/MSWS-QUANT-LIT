"""个股假说薄层：与因子 HypothesisSpec 共享证伪哲学，不共享校验字段。"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from quant.services.stock_research.schema import HYPOTHESIS_STATUSES

logger = logging.getLogger(__name__)

HYP_VERSION = "stock_hypothesis_v1"


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _code6(symbol: str) -> str:
    digits = "".join(ch for ch in str(symbol or "") if ch.isdigit())
    return digits[-6:] if len(digits) >= 6 else digits


def _store_dir() -> Path:
    root = Path(__file__).resolve().parents[3] / "outputs" / "stock_hypotheses"
    root.mkdir(parents=True, exist_ok=True)
    return root


def draft_stock_hypothesis(
    symbol: str,
    *,
    thesis: str,
    invalidation: str,
    snapshot: dict[str, Any] | None = None,
    verify_conditions: list[dict[str, Any]] | None = None,
    case: dict[str, Any] | None = None,
    evidence_ids: list[str] | None = None,
    soft_stance: str = "",
) -> dict[str, Any]:
    """生成一条可对账的个股假说（PENDING）。"""
    snap = dict(snapshot or {})
    case_d = dict(case or {})
    conditions = list(verify_conditions or [])
    if not conditions:
        # 默认：绑定 MA20 / 量比（与 bind_kill 同口径）
        if snap.get("ma20") is not None:
            conditions.append({
                "id": "kill_ma20",
                "kind": "price_below",
                "field": "close",
                "ref_field": "ma20",
                "ref_value": snap.get("ma20"),
                "op": "<",
            })
        if snap.get("vol_ratio") is not None:
            conditions.append({
                "id": "kill_vol",
                "kind": "vol_spike_with_break",
                "field": "vol_ratio",
                "threshold": 1.5,
                "ref_value": snap.get("vol_ratio"),
            })
        conditions.append({
            "id": "metric_next_open",
            "kind": "metric",
            "metric": "next_open_premium",
            "horizon_days": int(case_d.get("holding_horizon_days") or 1),
        })

    hid = f"shyp_{_code6(symbol)}_{uuid4().hex[:10]}"
    return {
        "hypothesis_id": hid,
        "schema_version": HYP_VERSION,
        "symbol": _code6(symbol),
        "thesis": str(thesis or "")[:500],
        "causal_nodes": [],
        "verify_conditions": conditions,
        "invalidation": str(invalidation or "")[:500],
        "status": "PENDING",
        "snapshot_id": f"snap_{uuid4().hex[:8]}",
        "snapshot": {
            "current": snap.get("current"),
            "ma20": snap.get("ma20"),
            "vol_ratio": snap.get("vol_ratio"),
            "dist_ma20": snap.get("dist_ma20"),
        },
        "evidence_ids": list(evidence_ids or [])[:20],
        "case_type": case_d.get("case_type"),
        "structure_role": case_d.get("structure_role"),
        "soft_stance": soft_stance,
        "version": 1,
        "created_at": _now_iso(),
        "reconcile": None,
    }


def reconcile_stock_hypothesis(
    hyp: dict[str, Any],
    *,
    bars: list[dict[str, Any]] | None = None,
    as_of: str | None = None,
) -> dict[str, Any]:
    """用最新 bars 对账至少一种失效条件（MA20 跌破）。

    状态机：PENDING → PARTIALLY_SUPPORTED / SUPPORTED / INVALIDATED / INCONCLUSIVE
    """
    out = dict(hyp or {})
    status = str(out.get("status") or "PENDING")
    if status not in HYPOTHESIS_STATUSES:
        status = "PENDING"

    bars_l = [b for b in (bars or []) if isinstance(b, dict)]
    checks: list[dict[str, Any]] = []
    invalidated = False
    supported_bits = 0
    total_bits = 0

    last = bars_l[-1] if bars_l else {}
    close = last.get("close")
    try:
        close_f = float(close) if close is not None else None
    except (TypeError, ValueError):
        close_f = None

    for cond in list(out.get("verify_conditions") or []):
        if not isinstance(cond, dict):
            continue
        kind = str(cond.get("kind") or "")
        total_bits += 1
        row: dict[str, Any] = {
            "id": cond.get("id"),
            "kind": kind,
            "result": "INCONCLUSIVE",
        }
        if kind == "price_below" and close_f is not None:
            ref = cond.get("ref_value")
            try:
                ref_f = float(ref)
            except (TypeError, ValueError):
                ref_f = None
            if ref_f is not None:
                broken = close_f < ref_f
                row["observed"] = close_f
                row["ref_value"] = ref_f
                row["result"] = "TRIGGERED" if broken else "HOLDING"
                if broken:
                    invalidated = True
                else:
                    supported_bits += 1
        elif kind == "vol_spike_with_break":
            # 单独量比不证伪；仅记录
            row["result"] = "OBSERVED"
            row["ref_value"] = cond.get("ref_value")
            supported_bits += 0
        elif kind == "metric":
            row["result"] = "PENDING_METRIC"
            row["metric"] = cond.get("metric")
        else:
            row["result"] = "INCONCLUSIVE"
        checks.append(row)

    if not bars_l:
        new_status = "INCONCLUSIVE"
    elif invalidated:
        new_status = "INVALIDATED"
    elif supported_bits > 0 and supported_bits >= max(1, total_bits - 1):
        new_status = "SUPPORTED"
    elif supported_bits > 0:
        new_status = "PARTIALLY_SUPPORTED"
    else:
        new_status = "PENDING"

    out["status"] = new_status
    out["reconcile"] = {
        "as_of": str(as_of or (last.get("date") or ""))[:10],
        "checked_at": _now_iso(),
        "checks": checks,
        "bars_used": len(bars_l),
        "last_close": close_f,
    }
    return out


def append_hypothesis_version(hyp: dict[str, Any]) -> dict[str, Any]:
    """追加写入，禁止覆盖既有文件内容（新 version 新文件）。"""
    code = _code6(str(hyp.get("symbol") or ""))
    if len(code) != 6:
        return {**hyp, "stored": False, "error": "invalid_symbol"}
    payload = dict(hyp)
    version = int(payload.get("version") or 1)
    hid = str(payload.get("hypothesis_id") or f"shyp_{code}_{uuid4().hex[:8]}")
    payload["hypothesis_id"] = hid
    payload["version"] = version
    path = _store_dir() / f"{code}_{hid}_v{version}.json"
    # 若同 version 已存在 → 升 version，永不覆盖
    while path.is_file():
        version += 1
        payload["version"] = version
        path = _store_dir() / f"{code}_{hid}_v{version}.json"
    try:
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        payload["stored"] = True
        payload["path"] = str(path)
    except Exception as exc:
        logger.exception("append hypothesis failed symbol=%s", code)
        payload["stored"] = False
        payload["error"] = str(exc)
    return payload


def list_hypotheses(symbol: str, *, limit: int = 20) -> list[dict[str, Any]]:
    code = _code6(symbol)
    root = _store_dir()
    files = sorted(root.glob(f"{code}_shyp_*.json"), reverse=True)
    out: list[dict[str, Any]] = []
    for fp in files[: max(1, int(limit))]:
        try:
            out.append(json.loads(fp.read_text(encoding="utf-8")))
        except Exception:
            continue
    return out


__all__ = [
    "HYP_VERSION",
    "append_hypothesis_version",
    "draft_stock_hypothesis",
    "list_hypotheses",
    "reconcile_stock_hypothesis",
]
