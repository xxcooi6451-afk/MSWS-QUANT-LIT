"""估值运行快照落盘（C19-2：只追加、不可覆盖）。"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_DIR = _ROOT / "home" / "outputs" / "valuation_runs"
_RUN_ID_RE = re.compile(r"^val_[A-Za-z0-9_]+$")


def runs_dir() -> Path:
    raw = os.environ.get("VIBE_VALUATION_RUNS_DIR", "").strip()
    d = Path(raw) if raw else _DEFAULT_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def new_run_id() -> str:
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"val_{ts}_{uuid.uuid4().hex[:8]}"


def stable_hash(obj: Any) -> str:
    """对输入快照做规范 JSON 哈希。"""
    blob = json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def git_commit_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(_ROOT),
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
        return out.decode("utf-8", "ignore").strip()[:40]
    except Exception:
        return ""


def build_lineage_ref(payload: dict[str, Any]) -> dict[str, Any]:
    """C1-2：结论 → 输入/参数哈希可反查（字段级指针，非完整血缘图）。"""
    versions = payload.get("versions") or {}
    profit = payload.get("profit") or {}
    cv = (payload.get("cross_validation") or {}).get("primary") or {}
    inputs = payload.get("inputs") or {}
    ih = versions.get("input_hash") or ""
    ph = versions.get("parameter_hash") or ""
    base = {
        "input_hash": ih,
        "parameter_hash": ph,
        "parameter_version": versions.get("parameter_version"),
        "git_commit": versions.get("git_commit") or "",
        "run_id": payload.get("run_id"),
        "symbol": payload.get("symbol"),
        "valuation_date": payload.get("valuation_date"),
        "data_cutoff_date": payload.get("data_cutoff_date"),
        "pit_status": inputs.get("pit_status"),
    }

    def _ptr(path: str, value: Any = None) -> dict[str, Any]:
        return {
            "path": path,
            "value": value,
            "input_hash": ih,
            "parameter_hash": ph,
        }

    fields = {
        "P1_reported": _ptr("profit.P1_reported", profit.get("P1_reported")),
        "P2_deducted": _ptr("profit.P2_deducted", profit.get("P2_deducted")),
        "P4_normalized": _ptr("profit.P4_normalized", profit.get("P4_normalized")),
        "primary_model": _ptr(
            "cross_validation.primary.model_code", cv.get("model_code")
        ),
        "primary_equity": _ptr(
            "cross_validation.primary.equity_value", cv.get("equity_value")
        ),
        "close": _ptr("inputs.close", inputs.get("close")),
        "total_shares": _ptr(
            "inputs.total_shares|shares",
            inputs.get("total_shares") or inputs.get("shares"),
        ),
        "publish_date": _ptr("inputs.publish_date", inputs.get("publish_date")),
    }
    return {**base, "schema": "lineage_ref_v1", "fields": fields}


def attach_audit_hashes(payload: dict[str, Any]) -> dict[str, Any]:
    """写入 input_hash / parameter_hash / git_commit / lineage_ref；不改业务口径。"""
    data = dict(payload)
    versions = dict(data.get("versions") or {})
    inputs = data.get("inputs") or {}
    versions["input_hash"] = stable_hash(
        {
            "symbol": data.get("symbol"),
            "valuation_date": data.get("valuation_date"),
            "data_cutoff_date": data.get("data_cutoff_date"),
            "inputs": inputs,
            "profit": {
                k: (data.get("profit") or {}).get(k)
                for k in (
                    "P1_reported",
                    "P2_deducted",
                    "P3_adjusted",
                    "P4_normalized",
                    "P5_cycle_mid",
                )
            },
        }
    )
    if not versions.get("parameter_hash"):
        versions["parameter_hash"] = stable_hash(versions.get("parameter_version") or "")
    versions["git_commit"] = versions.get("git_commit") or git_commit_hash()
    versions["snapshot_readonly"] = True
    data["versions"] = versions
    data["lineage_ref"] = build_lineage_ref(data)
    data["immutable"] = True
    return data


class RunExistsError(FileExistsError):
    """历史 run 不可覆盖。"""


def save_run(payload: dict[str, Any], *, overwrite: bool = False) -> dict[str, Any]:
    rid = str(payload.get("run_id") or new_run_id())
    if not _RUN_ID_RE.fullmatch(rid):
        raise ValueError(f"illegal run_id: {rid}")
    payload = attach_audit_hashes(dict(payload))
    payload["run_id"] = rid
    path = runs_dir() / f"{rid}.json"
    if path.is_file() and not overwrite:
        raise RunExistsError(f"run already exists (readonly): {rid}")
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    md = payload.get("report_markdown") or ""
    if md:
        # 新 run 的配套 md 随 json 一并落盘；覆盖策略与 json 一致
        (runs_dir() / f"{rid}.md").write_text(str(md), encoding="utf-8")
    payload["output_path"] = str(path)
    return payload


def list_runs(limit: int = 30) -> list[dict[str, Any]]:
    limit = max(1, min(200, int(limit or 30)))
    files = sorted(runs_dir().glob("val_*.json"), reverse=True)
    out: list[dict[str, Any]] = []
    for fp in files[:limit]:
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        versions = data.get("versions") or {}
        profit = data.get("profit") or {}
        cv = data.get("cross_validation") or {}
        primary = cv.get("primary") or {}
        pe = ((data.get("valuations") or {}).get("PE") or {})
        pe_base = ((pe.get("scenarios") or {}).get("base") or {})
        primary_eq = primary.get("equity_value")
        if primary_eq is None:
            primary_eq = pe_base.get("equity_value")
        out.append({
            "run_id": data.get("run_id") or fp.stem,
            "symbol": data.get("symbol"),
            "company_name": (data.get("company") or {}).get("name"),
            "valuation_date": data.get("valuation_date"),
            "data_cutoff_date": data.get("data_cutoff_date"),
            "status": data.get("status"),
            "compute_status": data.get("compute_status") or data.get("status"),
            "review_status": data.get("review_status") or "DRAFT",
            "created_at": data.get("created_at"),
            "company_type": ((data.get("company_type") or {}).get("primary")),
            "P4_normalized": profit.get("P4_normalized"),
            "primary_equity": primary_eq,
            "expectation_gap": ((data.get("reverse") or {}).get("expectation_gap")),
            "data_quality_status": ((data.get("data_quality") or {}).get("status")),
            "model_version": versions.get("model_version"),
            "parameter_version": versions.get("parameter_version"),
            "input_hash": (versions.get("input_hash") or "")[:12],
            "parameter_hash": (versions.get("parameter_hash") or "")[:12],
            "git_commit": (versions.get("git_commit") or "")[:8],
            "path": str(fp),
        })
    return out


def load_run(run_id: str) -> dict[str, Any] | None:
    rid = str(run_id or "").strip()
    if not rid or not _RUN_ID_RE.fullmatch(rid):
        return None
    path = runs_dir() / f"{rid}.json"
    # 防路径穿越：解析后必须仍在 runs_dir 内
    try:
        resolved = path.resolve()
        if runs_dir().resolve() not in resolved.parents and resolved.parent != runs_dir().resolve():
            return None
    except OSError:
        return None
    if not path.is_file():
        return None
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        return result if isinstance(result, dict) else None
    except Exception:
        return None
