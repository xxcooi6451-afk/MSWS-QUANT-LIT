"""首期操作 SOP 与审核清单（方案第二十章 C20-1 / C20-2）。

规则：
- PIT 不完整 → 不得出正式结论 / 不得 APPROVED
- PROXY 模型仅交叉参考，不算正式估值结论
- 审核清单覆盖：P1/P2、股本口径、主模型适用性
"""
from __future__ import annotations

from typing import Any

SOP_RULES: tuple[str, ...] = (
    "PIT 不完整（非 PIT_OK）不得出正式结论，review 不可 APPROVED",
    "PROXY / PROFIT_CAP_PROXY 仅交叉参考，不算正式模型结论",
    "自动运行 review_status 恒为 DRAFT；APPROVED 仅人工且须清单全 PASS",
    "流动性分层不影响 P4 / 基本面价值",
)


def _item(
    item_id: str,
    title: str,
    *,
    status: str,
    detail: str,
    blocking: bool = False,
) -> dict[str, Any]:
    return {
        "id": item_id,
        "title": title,
        "status": status,  # PASS | FAIL | WARN | SKIP
        "detail": detail,
        "blocking": blocking,
    }


def build_review_checklist(result: dict[str, Any]) -> dict[str, Any]:
    """C20-2：审核清单（写入 run JSON + 报告）。"""
    inputs = result.get("inputs") or {}
    profit = result.get("profit") or {}
    vals = result.get("valuations") or {}
    ctype = result.get("company_type") or {}
    compute = result.get("compute_status") or result.get("status") or ""
    pit = str(inputs.get("pit_status") or "PIT_INCOMPLETE")

    items: list[dict[str, Any]] = []

    # PIT
    if pit == "PIT_OK":
        items.append(_item("PIT", "PIT 完整性", status="PASS", detail="publish_date 可用"))
    else:
        items.append(
            _item(
                "PIT",
                "PIT 完整性",
                status="FAIL",
                detail=f"{pit}：非正式结论",
                blocking=True,
            )
        )

    # P1
    p1 = profit.get("P1_reported")
    if p1 is None:
        items.append(
            _item("P1", "报告归母利润 P1", status="FAIL", detail="缺失", blocking=True)
        )
    else:
        items.append(_item("P1", "报告归母利润 P1", status="PASS", detail=str(p1)))

    # P2（允许缺失但必须显式标出，不得伪装）
    p2 = profit.get("P2_deducted")
    if p2 is None:
        proxy = profit.get("p2_proxy")
        items.append(
            _item(
                "P2",
                "扣非归母利润 P2",
                status="WARN",
                detail=(
                    "P2 缺失"
                    + (f"；p2_proxy={proxy}（非扣非，不得冒充 P2）" if proxy is not None else "")
                ),
                blocking=False,
            )
        )
    else:
        items.append(_item("P2", "扣非归母利润 P2", status="PASS", detail=str(p2)))

    # 股本口径
    shares = inputs.get("shares")
    shares_basis = inputs.get("shares_basis") or "total"
    float_shares = inputs.get("float_shares")
    if shares is None:
        items.append(
            _item(
                "SHARES",
                "股本口径",
                status="FAIL",
                detail="总股本缺失",
                blocking=True,
            )
        )
    else:
        detail = f"basis={shares_basis}；total={shares}"
        if float_shares is not None:
            detail += f"；float={float_shares}"
            if float_shares != shares:
                detail += "（流通≠总股本）"
        items.append(_item("SHARES", "股本口径", status="PASS", detail=detail))

    # 主模型适用
    applicable = list(ctype.get("applicable_models") or [])
    primary = str(ctype.get("primary") or "")
    formal = [
        (k, m)
        for k, m in vals.items()
        if (m or {}).get("status") == "PASS"
        and str((m or {}).get("model_code") or k) != "PROFIT_CAP_PROXY"
        and str((m or {}).get("applicability") or "").upper() != "C"
        # C9-2 / C15-1：未校准 PE 不算正式主模型
        and not (m or {}).get("review_required")
        and (m or {}).get("review_flag") != "REVIEW_REQUIRED"
        and str((m or {}).get("calibration_status") or "") != "uncalibrated"
    ]
    proxy_only = [
        k
        for k, m in vals.items()
        if (m or {}).get("status") == "PROXY"
        or str((m or {}).get("model_code") or "") == "PROFIT_CAP_PROXY"
    ]
    if formal:
        codes = ", ".join(
            str((m or {}).get("model_code") or k) for k, m in formal
        )
        items.append(
            _item(
                "PRIMARY_MODEL",
                "主模型适用性",
                status="PASS",
                detail=f"正式 PASS：{codes}；画像={primary or '—'}",
            )
        )
    elif proxy_only:
        items.append(
            _item(
                "PRIMARY_MODEL",
                "主模型适用性",
                status="WARN",
                detail=f"仅 PROXY：{', '.join(proxy_only)}；适用列表={applicable or '—'}",
                blocking=False,
            )
        )
    else:
        items.append(
            _item(
                "PRIMARY_MODEL",
                "主模型适用性",
                status="FAIL",
                detail=f"无正式模型 PASS；适用={applicable or '—'}；画像={primary or '—'}",
                blocking=True,
            )
        )

    # 计算态
    if compute == "BLOCKED":
        items.append(
            _item(
                "COMPUTE",
                "计算状态",
                status="FAIL",
                detail="BLOCKED",
                blocking=True,
            )
        )
    else:
        items.append(
            _item("COMPUTE", "计算状态", status="PASS", detail=str(compute or "—"))
        )

    # Schema（C3-3）
    schema = (result.get("data_quality") or {}).get("schema") or {}
    schema_st = schema.get("status") or (result.get("inputs") or {}).get("schema_status")
    if schema_st == "FAIL":
        items.append(
            _item(
                "SCHEMA",
                "指标字典 Schema",
                status="FAIL",
                detail=f"R0缺失={schema.get('missing_r0') or []}",
                blocking=True,
            )
        )
    elif schema_st == "WARN":
        items.append(
            _item(
                "SCHEMA",
                "指标字典 Schema",
                status="WARN",
                detail=f"R1缺失={schema.get('missing_r1') or []}",
            )
        )
    elif schema_st == "PASS":
        items.append(
            _item("SCHEMA", "指标字典 Schema", status="PASS", detail="R0/R1 齐备")
        )

    # 硬停止
    stops = result.get("hard_stops") or []
    if stops:
        items.append(
            _item(
                "HARD_STOPS",
                "硬停止",
                status="FAIL",
                detail=", ".join(stops),
                blocking=True,
            )
        )
    else:
        items.append(_item("HARD_STOPS", "硬停止", status="PASS", detail="无"))

    blocking_fail = [i for i in items if i["blocking"] and i["status"] == "FAIL"]
    warn_n = sum(1 for i in items if i["status"] == "WARN")
    all_pass = not blocking_fail and all(i["status"] in ("PASS", "WARN") for i in items)

    formal_ok = (
        pit == "PIT_OK"
        and not blocking_fail
        and bool(formal)
        and compute != "BLOCKED"
        and not stops
    )

    return {
        "sop_version": "C20-1/C20-2",
        "rules": list(SOP_RULES),
        "items": items,
        "blocking_failures": [i["id"] for i in blocking_fail],
        "warn_count": warn_n,
        "checklist_pass": all_pass and not blocking_fail,
        "formal_conclusion_allowed": formal_ok,
        "approve_allowed": False,  # 自动路径永不允许；见 can_set_approved
        "note": "自动运行恒 DRAFT；仅人工且 formal_conclusion_allowed 才可 APPROVED",
    }


def can_set_approved(
    result: dict[str, Any],
    *,
    actor_role: str = "researcher",
) -> tuple[bool, str]:
    """C20-1 / C19-3 雏形：谁可把 review 置为 APPROVED。"""
    checklist = result.get("review_checklist") or build_review_checklist(result)
    if actor_role not in ("reviewer", "admin"):
        return False, "仅审核员/管理员可 APPROVED"
    if not checklist.get("formal_conclusion_allowed"):
        reasons = checklist.get("blocking_failures") or []
        pit = (result.get("inputs") or {}).get("pit_status")
        if pit and pit != "PIT_OK":
            return False, f"PIT 不完整（{pit}）不得正式结论"
        return False, f"审核清单未通过：{', '.join(reasons) or '条件不足'}"
    return True, "OK"


def set_review_approved(
    result: dict[str, Any],
    *,
    actor: str,
    actor_role: str = "researcher",
) -> dict[str, Any]:
    """C19-3：人工将 review_status 置为 APPROVED（状态机强制）。

    不经 attach_sop（其会强制 DRAFT）；仅刷新清单后双闸：角色 + formal_ok。
    """
    from datetime import UTC, datetime

    data = dict(result)
    data["review_checklist"] = build_review_checklist(data)
    ok, reason = can_set_approved(data, actor_role=actor_role)
    if not ok:
        raise PermissionError(reason)
    data["review_status"] = "APPROVED"
    data["approved_by"] = actor
    data["approved_at"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    data["approval"] = {
        "actor": actor,
        "role": actor_role,
        "status": "APPROVED",
        "at": data["approved_at"],
        "checklist_pass": True,
    }
    return data


def attach_sop(result: dict[str, Any]) -> dict[str, Any]:
    """写入 review_checklist；强制自动路径 DRAFT；标注回测资格（C16-3）。"""
    data = dict(result)
    checklist = build_review_checklist(data)
    data["review_checklist"] = checklist
    data["review_status"] = "DRAFT"
    data["sop"] = {
        "version": checklist["sop_version"],
        "formal_conclusion_allowed": checklist["formal_conclusion_allowed"],
        "rules": checklist["rules"],
    }
    # C16-3：PIT 不完整不得进入严格回测集
    pit = str((data.get("inputs") or {}).get("pit_status") or "PIT_INCOMPLETE")
    if pit == "PIT_OK" and checklist.get("formal_conclusion_allowed"):
        data["backtest_eligibility"] = "STRICT"
    elif pit == "PIT_OK":
        data["backtest_eligibility"] = "LOOSE"
    else:
        data["backtest_eligibility"] = "EXCLUDED_PIT_INCOMPLETE"
    return data
