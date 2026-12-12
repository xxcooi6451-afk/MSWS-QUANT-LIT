"""已审批参数对照 diff 落盘生产 YAML（阶段 E）。

安全规则：
- 仅 APPROVED 且到生效日可落盘
- 默认 dry_run；写入须 confirm_token == f\"APPLY:{change_id}\"
- 落盘前备份现文件；写后 clear_params_cache + mark_promoted
- 不在 approve/promote 时自动写 YAML
"""
from __future__ import annotations

import copy
import hashlib
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import param_audit as pa
from .params import _DEFAULT, clear_params_cache, load_parameters_result


def _now_stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def _params_path(path: str | None = None) -> Path:
    raw = (path or os.environ.get("VIBE_VALUATION_PARAMS") or "").strip()
    return Path(raw) if raw else Path(_DEFAULT)


def _backup_dir() -> Path:
    raw = os.environ.get("VIBE_VALUATION_PARAMS_BACKUP_DIR", "").strip()
    if raw:
        d = Path(raw)
    else:
        d = Path(__file__).resolve().parents[2] / "home" / "data" / "valuation" / "params_backups"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _set_by_path(obj: dict[str, Any], path: str, value: Any) -> None:
    if not path or path == "$":
        return
    parts = [p for p in str(path).split(".") if p]
    cur: Any = obj
    for i, part in enumerate(parts[:-1]):
        nxt = parts[i + 1] if i + 1 < len(parts) else None
        if part not in cur or not isinstance(cur[part], dict):
            # 下一节若像 list 索引则仍建 dict（本参数树无 list 路径）
            cur[part] = {}
        cur = cur[part]
        if not isinstance(cur, dict):
            raise TypeError(f"path blocked at {'.'.join(parts[: i + 1])}")
    cur[parts[-1]] = value


def apply_flat_diff(
    base: dict[str, Any], diff: list[dict[str, Any]] | None
) -> dict[str, Any]:
    """按扁平 path diff 的 after 写入深拷贝。"""
    out = copy.deepcopy(base or {})
    for item in diff or []:
        if not isinstance(item, dict):
            continue
        path = str(item.get("path") or "")
        if not path or path == "$":
            continue
        if "after" not in item:
            continue
        _set_by_path(out, path, item.get("after"))
    return out


def preview_apply_change(
    change_id: str,
    *,
    params_path: str | None = None,
) -> dict[str, Any]:
    """预览：当前 YAML + diff → 拟写入参数（不落盘）。"""
    rec = pa.load_change(change_id)
    if not rec:
        raise FileNotFoundError(change_id)
    ok, reason = pa.can_promote_to_production(change_id)
    res = load_parameters_result(params_path)
    if not res.get("ok"):
        raise RuntimeError(res.get("error") or "参数文件不可用")
    base = dict(res.get("params") or {})
    proposed = apply_flat_diff(base, rec.get("diff") or [])
    # 变更单版本写入 system
    ver = rec.get("parameter_version")
    if ver:
        sys = dict(proposed.get("system") or {})
        sys["parameter_version"] = ver
        proposed["system"] = sys

    before_hash = res.get("content_hash") or ""
    after_blob = _dump_yaml(proposed)
    after_hash = hashlib.sha256(after_blob.encode("utf-8")).hexdigest()
    return {
        "ok": True,
        "change_id": change_id,
        "status": rec.get("status"),
        "can_apply": ok,
        "block_reason": None if ok else reason,
        "diff_n": len(rec.get("diff") or []),
        "diff": rec.get("diff") or [],
        "params_path": str(_params_path(params_path)),
        "content_hash_before": before_hash,
        "content_hash_after": after_hash,
        "proposed_params": proposed,
        "proposed_yaml": after_blob,
        "confirm_token": f"APPLY:{change_id}",
        "note": "须显式 confirm_token 才写入；approve/promote 不会自动改 YAML",
    }


def apply_change_to_yaml(
    change_id: str,
    *,
    confirm_token: str,
    actor: str = "admin",
    role: str = "admin",
    params_path: str | None = None,
    mark_promoted: bool = True,
) -> dict[str, Any]:
    """对照 diff 写入生产 YAML；须 confirm_token=APPLY:{change_id}。"""
    if role not in ("admin", "reviewer"):
        raise PermissionError("仅审核员/管理员可落盘生产参数")
    expected = f"APPLY:{change_id}"
    if (confirm_token or "").strip() != expected:
        raise PermissionError(
            f"confirm_token 须为 {expected}（防止误触自动写参）"
        )
    ok, reason = pa.can_promote_to_production(change_id)
    if not ok:
        raise PermissionError(reason)

    preview = preview_apply_change(change_id, params_path=params_path)
    target = _params_path(params_path)
    if not target.is_file():
        raise FileNotFoundError(f"生产参数文件不存在: {target}")

    backup = _backup_dir() / f"{target.name}.bak_{_now_stamp()}"
    shutil.copy2(target, backup)

    yaml_text = preview["proposed_yaml"]
    target.write_text(yaml_text, encoding="utf-8")
    clear_params_cache()

    promoted = None
    if mark_promoted:
        promoted = pa.mark_promoted(change_id)
        # 附加落盘审计
        promoted["yaml_applied"] = True
        promoted["yaml_applied_at"] = pa._now()
        promoted["yaml_applied_by"] = actor
        promoted["yaml_backup"] = str(backup)
        promoted["yaml_content_hash"] = preview["content_hash_after"]
        pa._save(promoted)

    return {
        "ok": True,
        "change_id": change_id,
        "params_path": str(target),
        "backup_path": str(backup),
        "content_hash_before": preview["content_hash_before"],
        "content_hash_after": preview["content_hash_after"],
        "change": promoted or pa.load_change(change_id),
        "note": "已对照 diff 写入生产 YAML；参数缓存已清空",
    }


def _dump_yaml(data: dict[str, Any]) -> str:
    try:
        import yaml
    except ImportError as e:
        raise RuntimeError("PyYAML 不可用") from e
    header = (
        "# 企业估值参数库（由 param_apply 对照已审批 diff 落盘）\n"
        f"# applied_at: {_now_stamp()}\n"
    )
    body = yaml.safe_dump(
        data,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
    )
    return header + body
