"""第十三章流程 Step 清单（C13-3）：写入 run JSON，标明通过/跳过原因。"""
from __future__ import annotations

from typing import Any


def _step(
    n: int,
    title: str,
    *,
    status: str,
    reason: str,
) -> dict[str, Any]:
    return {
        "step": n,
        "title": title,
        "status": status,  # PASS | SKIP | FAIL | WARN
        "reason": reason,
    }


def build_process_checklist(
    result: dict[str, Any],
    *,
    saved: bool = False,
) -> dict[str, Any]:
    """根据结果回填 Step1–17 执行态（不重跑业务）。"""
    inputs = result.get("inputs") or {}
    dq = result.get("data_quality") or {}
    profit = result.get("profit") or {}
    quality = result.get("financial_quality") or {}
    ctype = result.get("company_type") or {}
    forecast = result.get("forecast") or {}
    vals = result.get("valuations") or {}
    cv = result.get("cross_validation") or {}
    reverse = result.get("reverse") or {}
    mkt = result.get("market_state") or {}
    risks = result.get("risks") or []
    checks = result.get("consistency_checks") or dq.get("consistency_checks") or {}
    stops = result.get("hard_stops") or []

    steps: list[dict[str, Any]] = []

    # 1
    if result.get("symbol") and result.get("valuation_date"):
        steps.append(
            _step(
                1,
                "输入证券代码与估值日期",
                status="PASS",
                reason=(
                    f"symbol={result.get('symbol')}；"
                    f"valuation_date={result.get('valuation_date')}；"
                    f"data_cutoff_date={result.get('data_cutoff_date')}"
                ),
            )
        )
    else:
        steps.append(
            _step(1, "输入证券代码与估值日期", status="FAIL", reason="缺 symbol 或 valuation_date")
        )

    # 2
    pit = inputs.get("pit_status") or "PIT_INCOMPLETE"
    if dq.get("status") == "REJECT" or result.get("compute_status") == "BLOCKED" and not inputs:
        steps.append(
            _step(2, "获取截至数据截止日的可用数据", status="FAIL", reason="数据未加载")
        )
    else:
        st = "WARN" if pit != "PIT_OK" else "PASS"
        steps.append(
            _step(
                2,
                "获取截至数据截止日的可用数据",
                status=st,
                reason=f"PIT={pit}；source={inputs.get('source') or result.get('source') or '—'}",
            )
        )

    # 3
    warns = dq.get("warnings") or []
    unit_ok = not any("单位" in str(w) or "币种" in str(w) for w in warns)
    steps.append(
        _step(
            3,
            "数据单位、币种、披露时间校验",
            status="PASS" if unit_ok else "WARN",
            reason=f"warnings={len(warns)}；PIT={pit}",
        )
    )

    # 4
    cstat = checks.get("status") or "—"
    if cstat == "HOLD":
        steps.append(
            _step(4, "财务勾稽与异常检查", status="WARN", reason=f"勾稽={cstat}")
        )
    else:
        steps.append(
            _step(
                4,
                "财务勾稽与异常检查",
                status="PASS" if checks else "SKIP",
                reason=f"勾稽={cstat}" if checks else "未运行勾稽",
            )
        )

    # 5
    if profit.get("P4_normalized") is not None or profit.get("status") == "PASS":
        steps.append(
            _step(
                5,
                "利润P1-P4标准化",
                status="PASS",
                reason=f"status={profit.get('status')}；P2={'有' if profit.get('P2_deducted') is not None else '缺'}",
            )
        )
    elif profit:
        steps.append(
            _step(
                5,
                "利润P1-P4标准化",
                status="WARN",
                reason=f"status={profit.get('status') or '—'}",
            )
        )
    else:
        steps.append(_step(5, "利润P1-P4标准化", status="FAIL", reason="无利润结果"))

    # 6
    if quality:
        steps.append(
            _step(
                6,
                "财务质量检查",
                status="PASS",
                reason=f"signals={len(quality.get('signals') or [])}",
            )
        )
    else:
        steps.append(_step(6, "财务质量检查", status="SKIP", reason="未产出 quality"))

    # 7
    if ctype.get("primary") or ctype.get("dimensions"):
        steps.append(
            _step(
                7,
                "企业类型和行业模板识别",
                status="PASS",
                reason=f"primary={ctype.get('primary')}；置信={ctype.get('confidence')}",
            )
        )
    else:
        steps.append(_step(7, "企业类型和行业模板识别", status="SKIP", reason="画像为空"))

    # 8
    dims = ctype.get("dimensions") or {}
    if dims.get("industry_attr") or dims.get("operating_stage"):
        steps.append(
            _step(
                8,
                "行业周期与经营驱动分析",
                status="PASS",
                reason=(
                    f"行业={dims.get('industry_attr')}；"
                    f"阶段={dims.get('operating_stage')}"
                ),
            )
        )
    else:
        steps.append(
            _step(8, "行业周期与经营驱动分析", status="SKIP", reason="三维画像未就绪")
        )

    # 9
    sc = (forecast.get("scenarios") or {}) if forecast else {}
    if sc.get("base"):
        steps.append(
            _step(
                9,
                "悲观/中性/乐观利润预测",
                status="PASS",
                reason=f"scenarios={list(sc.keys())}",
            )
        )
    else:
        steps.append(
            _step(
                9,
                "悲观/中性/乐观利润预测",
                status="SKIP",
                reason=forecast.get("reason") or "无情景",
            )
        )

    # 10
    applicable = ctype.get("applicable_models") or []
    inapp = ctype.get("inapplicable_models") or []
    if applicable or inapp:
        steps.append(
            _step(
                10,
                "估值模型适用性判断",
                status="PASS",
                reason=f"适用={applicable}；不适用={inapp}",
            )
        )
    else:
        steps.append(
            _step(10, "估值模型适用性判断", status="SKIP", reason="无适用性列表")
        )

    # 11
    primary = (cv.get("primary") or {})
    if primary.get("status") == "PASS":
        steps.append(
            _step(
                11,
                "运行主估值模型和交叉验证模型",
                status="PASS",
                reason=(
                    f"主模型={primary.get('model_code')}；"
                    f"交叉={len(cv.get('cross_checks') or [])}；"
                    f"policy={cv.get('policy') or '—'}"
                ),
            )
        )
    elif vals:
        formal = sum(1 for m in vals.values() if (m or {}).get("status") == "PASS")
        steps.append(
            _step(
                11,
                "运行主估值模型和交叉验证模型",
                status="WARN" if formal == 0 else "PASS",
                reason=f"formal_pass={formal}；keys={list(vals.keys())}",
            )
        )
    else:
        steps.append(
            _step(11, "运行主估值模型和交叉验证模型", status="FAIL", reason="无 valuations")
        )

    # 12
    if reverse:
        steps.append(
            _step(
                12,
                "反向估值和隐含增长计算",
                status="PASS",
                reason=f"keys={list(reverse.keys())[:6]}",
            )
        )
    else:
        steps.append(
            _step(12, "反向估值和隐含增长计算", status="SKIP", reason="无 reverse")
        )

    # 13
    liq = mkt.get("liquidity") or {}
    if liq:
        steps.append(
            _step(
                13,
                "市场流动性状态计算",
                status="PASS",
                reason=f"band={liq.get('liquidity_band')}；affects_fundamental={liq.get('affects_fundamental_value')}",
            )
        )
    else:
        steps.append(
            _step(13, "市场流动性状态计算", status="SKIP", reason="无流动性层")
        )

    # 14
    if stops:
        steps.append(
            _step(
                14,
                "风险触发器检查",
                status="WARN",
                reason=f"hard_stops={stops}；risks={len(risks)}",
            )
        )
    else:
        steps.append(
            _step(
                14,
                "风险触发器检查",
                status="PASS",
                reason=f"risks={len(risks)}；hard_stops=无",
            )
        )

    # 15
    if result.get("review_checklist"):
        cl = result["review_checklist"]
        steps.append(
            _step(
                15,
                "结果一致性和异常检查",
                status="PASS" if cl.get("checklist_pass") else "WARN",
                reason=(
                    f"formal_ok={cl.get('formal_conclusion_allowed')}；"
                    f"blocking={cl.get('blocking_failures')}"
                ),
            )
        )
    else:
        steps.append(
            _step(15, "结果一致性和异常检查", status="SKIP", reason="无审核清单")
        )

    # 16
    versions = result.get("versions") or {}
    if saved or result.get("output_path") or versions.get("snapshot_readonly"):
        steps.append(
            _step(
                16,
                "保存运行快照与参数版本",
                status="PASS" if saved or result.get("output_path") else "PASS",
                reason=(
                    f"run_id={result.get('run_id')}；"
                    f"param_hash={(versions.get('parameter_hash') or '')[:12] or '—'}；"
                    f"immutable={result.get('immutable') or versions.get('snapshot_readonly')}"
                ),
            )
        )
    else:
        steps.append(
            _step(
                16,
                "保存运行快照与参数版本",
                status="SKIP",
                reason="save=false 或尚未落盘",
            )
        )

    # 17
    if result.get("report_markdown"):
        steps.append(
            _step(17, "生成Markdown估值报告", status="PASS", reason="report_markdown 已生成")
        )
    else:
        steps.append(
            _step(17, "生成Markdown估值报告", status="SKIP", reason="报告尚未生成")
        )

    fail_n = sum(1 for s in steps if s["status"] == "FAIL")
    warn_n = sum(1 for s in steps if s["status"] == "WARN")
    skip_n = sum(1 for s in steps if s["status"] == "SKIP")
    pass_n = sum(1 for s in steps if s["status"] == "PASS")

    return {
        "schema": "C13-3",
        "steps": steps,
        "summary": {
            "pass": pass_n,
            "warn": warn_n,
            "skip": skip_n,
            "fail": fail_n,
            "total": len(steps),
        },
    }
