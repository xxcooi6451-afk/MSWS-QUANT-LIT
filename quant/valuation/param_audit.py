"""参数变更审计（C19-1）。

规则：生产参数变更须有版本、审批人、生效日；未审批不可 promote。
前后估值 diff 由调用方传入 run 摘要后落盘。
"""
from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_DIR = _ROOT / "home" / "outputs" / "valuation_param_changes"


def changes_dir() -> Path:
    raw = os.environ.get("VIBE_VALUATION_PARAM_CHANGES_DIR", "").strip()
    d = Path(raw) if raw else _DEFAULT_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.update(_flatten(v, key))
    else:
        out[prefix or "$"] = obj
    return out


def diff_parameters(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """扁平键级前后 diff。"""
    a = _flatten(before or {})
    b = _flatten(after or {})
    keys = sorted(set(a) | set(b))
    changes: list[dict[str, Any]] = []
    for k in keys:
        if a.get(k) != b.get(k):
            changes.append({"path": k, "before": a.get(k), "after": b.get(k)})
    return changes


def propose_parameter_change(
    *,
    parameter_version: str,
    before: dict[str, Any] | None,
    after: dict[str, Any],
    author: str,
    effective_date: str | None = None,
    note: str = "",
    content_hash_before: str = "",
    content_hash_after: str = "",
) -> dict[str, Any]:
    """创建待审批变更单（status=PENDING）。"""
    rid = f"pch_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    eff = (effective_date or date.today().isoformat())[:10]
    record = {
        "change_id": rid,
        "parameter_version": parameter_version,
        "status": "PENDING",  # PENDING | APPROVED | REJECTED | PROMOTED
        "author": author,
        "approver": None,
        "approved_at": None,
        "effective_date": eff,
        "created_at": _now(),
        "note": note,
        "content_hash_before": content_hash_before,
        "content_hash_after": content_hash_after,
        "diff": diff_parameters(before, after),
        "valuation_diff": None,  # 可选：前后 run 摘要
        "promoted": False,
    }
    path = changes_dir() / f"{rid}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    record["path"] = str(path)
    return record


def attach_valuation_diff(
    change_id: str,
    *,
    before_run: dict[str, Any] | None,
    after_run: dict[str, Any] | None,
) -> dict[str, Any]:
    """写入前后估值摘要（股权价值/主模型），不改业务参数。"""
    rec = load_change(change_id)
    if not rec:
        raise FileNotFoundError(change_id)

    def _brief(run: dict[str, Any] | None) -> dict[str, Any] | None:
        if not run:
            return None
        cv = (run.get("cross_validation") or {}).get("primary") or {}
        return {
            "run_id": run.get("run_id"),
            "symbol": run.get("symbol"),
            "compute_status": run.get("compute_status") or run.get("status"),
            "primary_model": cv.get("model_code"),
            "primary_equity": cv.get("equity_value"),
            "review_status": run.get("review_status"),
        }

    b = _brief(before_run)
    a = _brief(after_run)
    delta = None
    if b and a and b.get("primary_equity") is not None and a.get("primary_equity") is not None:
        try:
            delta = float(a["primary_equity"]) - float(b["primary_equity"])
        except (TypeError, ValueError):
            delta = None
    rec["valuation_diff"] = {"before": b, "after": a, "equity_delta": delta}
    _save(rec)
    return rec


def approve_parameter_change(
    change_id: str,
    *,
    approver: str,
    role: str = "reviewer",
) -> dict[str, Any]:
    """审批通过；仅 reviewer/admin。"""
    if role not in ("reviewer", "admin"):
        raise PermissionError("仅审核员/管理员可审批参数变更")
    rec = load_change(change_id)
    if not rec:
        raise FileNotFoundError(change_id)
    if rec.get("status") not in ("PENDING", "REJECTED"):
        raise ValueError(f"不可审批状态: {rec.get('status')}")
    rec["status"] = "APPROVED"
    rec["approver"] = approver
    rec["approved_at"] = _now()
    _save(rec)
    return rec


def reject_parameter_change(
    change_id: str,
    *,
    approver: str,
    role: str = "reviewer",
    reason: str = "",
) -> dict[str, Any]:
    if role not in ("reviewer", "admin"):
        raise PermissionError("仅审核员/管理员可驳回参数变更")
    rec = load_change(change_id)
    if not rec:
        raise FileNotFoundError(change_id)
    rec["status"] = "REJECTED"
    rec["approver"] = approver
    rec["approved_at"] = _now()
    rec["reject_reason"] = reason
    _save(rec)
    return rec


def can_promote_to_production(change_id: str) -> tuple[bool, str]:
    """无审批不可改生产参数（C19-1 验收）。"""
    rec = load_change(change_id)
    if not rec:
        return False, "变更单不存在"
    if rec.get("status") != "APPROVED":
        return False, f"未审批（status={rec.get('status')}）"
    if not rec.get("approver"):
        return False, "缺审批人"
    eff = str(rec.get("effective_date") or "")
    if eff and eff > date.today().isoformat():
        return False, f"未到生效日 {eff}"
    return True, "OK"


def mark_promoted(change_id: str) -> dict[str, Any]:
    ok, reason = can_promote_to_production(change_id)
    if not ok:
        raise PermissionError(reason)
    rec = load_change(change_id)
    assert rec is not None
    rec["status"] = "PROMOTED"
    rec["promoted"] = True
    rec["promoted_at"] = _now()
    _save(rec)
    return rec


def load_change(change_id: str) -> dict[str, Any] | None:
    path = changes_dir() / f"{change_id}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _save(rec: dict[str, Any]) -> None:
    rid = rec["change_id"]
    path = changes_dir() / f"{rid}.json"
    payload = {k: v for k, v in rec.items() if k != "path"}
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    rec["path"] = str(path)


def list_changes(limit: int = 30) -> list[dict[str, Any]]:
    files = sorted(changes_dir().glob("pch_*.json"), reverse=True)
    out: list[dict[str, Any]] = []
    for fp in files[: max(1, min(200, limit))]:
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        out.append(
            {
                "change_id": data.get("change_id") or fp.stem,
                "parameter_version": data.get("parameter_version"),
                "status": data.get("status"),
                "author": data.get("author"),
                "approver": data.get("approver"),
                "effective_date": data.get("effective_date"),
                "diff_n": len(data.get("diff") or []),
            }
        )
    return out
