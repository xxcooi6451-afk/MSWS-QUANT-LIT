"""估值流水线：输入代码 → 校验 → 利润标准化 → 情景 → 多模型 → 报告。"""
from __future__ import annotations

import logging
from datetime import UTC, date, datetime
from typing import Any

from . import models, report, store
from .checks import apply_checks_to_data_quality, run_consistency_checks
from .cross_validate import build_cross_validation
from .data_loader import load_valuation_inputs
from .dcf_formal import run_dcf_formal
from .implied import enrich_reverse_with_implied, run_implied_operating_requirements
from .ledger import ensure_ledger_stub, load_adjustment_ledger
from .liquidity import assert_liquidity_does_not_touch_profit, build_market_liquidity
from .params import load_parameters_result
from .pe_channel import apply_channel_to_pe_model, build_pe_channel
from .process import build_process_checklist
from .profile import gate_valuations
from .quality import apply_quality_to_pe, evaluate_financial_quality
from .risks import collect_hard_stops, finalize_risks, hard_stops_block_compute
from .schema import apply_schema_to_data_quality, validate_inputs_against_dictionary
from .sensitivity import build_pe_sensitivity
from .sop import attach_sop
from .store import git_commit_hash

logger = logging.getLogger(__name__)


def _norm_code6(symbol: str) -> str:
    digits = "".join(ch for ch in str(symbol or "") if ch.isdigit())[-6:]
    return digits if len(digits) == 6 else ""


def _today() -> str:
    return date.today().isoformat()


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _collect_risks(
    data_quality: dict[str, Any],
    profit: dict[str, Any],
    valuations: dict[str, Any],
) -> list[dict[str, Any]]:
    risks: list[dict[str, Any]] = []
    if data_quality.get("status") in ("HOLD", "REJECT"):
        risks.append({
            "risk_id": "R_DATA",
            "risk_type": "数据风险",
            "severity": "HIGH",
            "evidence": "；".join(data_quality.get("warnings") or []) or "关键数据不足",
        })
    risks.extend(
        {
            "risk_id": "R_PROFIT",
            "risk_type": "利润口径",
            "severity": "HIGH",
            "evidence": warning,
        }
        for warning in profit.get("warnings") or []
    )
    pe = valuations.get("PE") or {}
    if pe.get("status") == "N/A":
        risks.append({
            "risk_id": "R_PE_NA",
            "risk_type": "模型适用性",
            "severity": "INFO",
            "evidence": pe.get("reason") or "PE 不适用",
        })
    dcf = valuations.get("DCF") or {}
    if dcf.get("status") == "N/A" and "E008" in str(dcf.get("reason") or ""):
        risks.append({
            "risk_id": "R_DCF",
            "risk_type": "参数约束",
            "severity": "HIGH",
            "evidence": dcf.get("reason"),
        })
    return risks


def _input_fields(
    loaded: dict[str, Any], ledger: dict[str, Any], market_cap: float | None
) -> dict[str, Any]:
    close = loaded.get("close")
    pe = loaded.get("pe_ratio")
    pb = loaded.get("pb_ratio")
    shares = loaded.get("shares")
    return {
        "report_date": loaded.get("report_date"),
        "eps": loaded.get("eps"),
        "bps": loaded.get("bps"),
        "np_parent": loaded.get("np_parent"),
        "np_adj": loaded.get("np_adj"),
        "pe_ratio": pe,
        "pb_ratio": pb,
        "roe": loaded.get("roe"),
        "revenue_growth": loaded.get("revenue_growth"),
        "debt_to_asset": loaded.get("debt_to_asset"),
        "equity_ratio": loaded.get("equity_ratio"),
        "equity_to_asset_pct": loaded.get("equity_to_asset_pct"),
        "debt_to_equity": loaded.get("debt_to_equity"),
        "gross_margin_pct": loaded.get("gross_margin_pct"),
        "net_margin_pct": loaded.get("net_margin_pct"),
        "cfo_to_np_pct": loaded.get("cfo_to_np_pct"),
        "cfo_to_sales_pct": loaded.get("cfo_to_sales_pct"),
        "ar_days": loaded.get("ar_days"),
        "inventory_days": loaded.get("inventory_days"),
        "interest_cover": loaded.get("interest_cover"),
        "current_ratio": loaded.get("current_ratio"),
        "expense_ratio_pct": loaded.get("expense_ratio_pct"),
        "fixed_asset_pct": loaded.get("fixed_asset_pct"),
        "ops_cf_ps": loaded.get("ops_cf_ps"),
        "close": close,
        "shares": shares,
        "shares_wan": loaded.get("shares_wan"),
        "total_shares": loaded.get("total_shares"),
        "total_shares_wan": loaded.get("total_shares_wan"),
        "float_shares": loaded.get("float_shares"),
        "float_shares_wan": loaded.get("float_shares_wan"),
        "market_cap_total": loaded.get("market_cap_total") or market_cap,
        "market_cap_float": loaded.get("market_cap_float"),
        "shares_basis": loaded.get("shares_basis") or "total",
        "trade_date": loaded.get("trade_date"),
        "fund_source": loaded.get("source"),
        "cache_path": loaded.get("cache_path"),
        "history_n": loaded.get("history_n"),
        "history_total_n": loaded.get("history_total_n"),
        "annual_history": loaded.get("annual_history") or [],
        "cycle_mid_profit": loaded.get("cycle_mid_profit"),
        "ledger_path": ledger.get("path"),
        "pit_proxy": "publish_date|report_date",
        "pit_status": loaded.get("pit_status") or "PIT_INCOMPLETE",
        "publish_date": loaded.get("publish_date") or "",
        "hard_stops": list(loaded.get("hard_stops") or []),
        # 正式 DCF 组件（可能来自 CORE / 人工台账；缺则 N/A）
        "capex": loaded.get("capex"),
        "delta_nwc": loaded.get("delta_nwc"),
        "da": loaded.get("da"),
        "cfo": loaded.get("cfo"),
        "cash": loaded.get("cash"),
        "total_debt": loaded.get("total_debt"),
        "net_debt": loaded.get("net_debt"),
        "balance_latest": loaded.get("balance_latest"),
        "balance_prior": loaded.get("balance_prior"),
        "core_db_snapshot": loaded.get("core_db_snapshot"),
        "core_db": loaded.get("core_db"),
    }


def _data_quality(
    loaded: dict[str, Any], profit_cfg: dict[str, Any]
) -> dict[str, Any]:
    from .data_quality import append_warnings, ensure_data_quality

    dq = ensure_data_quality(
        {"status": loaded.get("status") or "HOLD", "warnings": list(loaded.get("warnings") or [])}
    )
    extras: list[str] = []
    if loaded.get("close") is None:
        extras.append("缺本地行情收盘价（通达信）")
    if loaded.get("shares") is None and loaded.get("total_shares") is None:
        extras.append("缺总股本（通达信 base.dbf ZGB）")
    if profit_cfg.get("adjustment_requires_evidence"):
        extras.append("利润调整须证据+CONFIRMED；草稿台账不计入 P3")
    dq = append_warnings(dq, *extras)

    dq_status = str(dq.get("status") or "HOLD")
    if dq_status == "PASS" and dq.get("warnings"):
        dq_status = "WARN"
    dq["status"] = dq_status
    # C3-3：指标字典 Schema（R0 缺失 → HOLD，阻断正式）
    schema = validate_inputs_against_dictionary(loaded)
    return apply_schema_to_data_quality(dq, schema)


def _input_payload(
    code6: str,
    cutoff: str,
    vdate: str,
    cycle_years: int,
    profit_cfg: dict,
    *,
    force_refresh: bool = False,
) -> dict[str, Any]:
    run_id = store.new_run_id()
    loaded = load_valuation_inputs(
        code6,
        force_refresh=force_refresh,
        data_cutoff_date=cutoff,
        valuation_date=vdate,
        cycle_years=cycle_years,
    )
    ensure_ledger_stub(code6)
    ledger = load_adjustment_ledger(code6)

    close = loaded.get("close")
    shares = loaded.get("shares")
    market_cap = loaded.get("market_cap")
    if market_cap is None and close and shares:
        market_cap = float(close) * float(shares)

    data_quality = _data_quality(loaded, profit_cfg)
    inputs = _input_fields(loaded, ledger, market_cap)
    schema = (data_quality.get("schema") or {})
    inputs["schema_status"] = schema.get("status")
    inputs["currency"] = schema.get("currency") or inputs.get("currency") or "CNY"
    inputs["consolidation"] = schema.get("consolidation") or "consolidated"
    inputs["period_type"] = schema.get("period_type") or "unknown"
    inputs["dictionary_version"] = schema.get("dictionary_version")
    return {
        "run_id": run_id,
        "loaded": loaded,
        "inputs": inputs,
        "warnings": data_quality["warnings"],
        "data_quality": data_quality,
        "market_cap": market_cap,
        "ledger": ledger,
    }


def _company_context(loaded, rules, company_type_override, inputs, close, pb, ledger):
    fund_in = dict(inputs)
    fund_in["adjustment_ledger"] = ledger
    # 画像需毛利/存货等字段：优先 loaded
    merged = {**loaded, **fund_in}
    ctype = models.classify_company(merged, rules)
    if company_type_override:
        from .profile import _model_applicability

        dims = ctype.get("dimensions") or {}
        app, inapp = _model_applicability(
            company_type_override,
            str(dims.get("industry_attr") or ""),
            str(dims.get("operating_stage") or ""),
        )
        ctype = {
            **ctype,
            "primary": company_type_override,
            "applicable_models": app,
            "inapplicable_models": inapp,
            "source": "manual_override",
            "review_status": "CONFIRMED",
        }
    fund_in["company_type"] = ctype.get("primary")

    if fund_in.get("bps") is None and pb and float(pb) > 0 and close:
        fund_in["bps"] = float(close) / float(pb)
    return fund_in, ctype


def _valuation_context(
    code6: str,
    valuation_date: str | None,
    data_cutoff_date: str | None,
    company_type_override: str | None,
    *,
    force_refresh: bool = False,
) -> dict[str, Any]:
    vdate = (valuation_date or _today())[:10]
    # valuation_date → 行情时点；data_cutoff_date → 基本面 PIT；禁止互替
    cutoff = (data_cutoff_date or vdate)[:10]
    params_res = load_parameters_result()
    if not params_res.get("ok"):
        return {
            "params_blocked": True,
            "params_error": params_res.get("error") or "参数加载失败",
            "params_path": params_res.get("path"),
            "params_hash": params_res.get("content_hash") or "",
            "vdate": vdate,
            "cutoff": cutoff,
        }
    params = params_res.get("params") or {}
    payload = _input_payload(
        code6,
        cutoff,
        vdate,
        int((params.get("valuation") or {}).get("pe", {}).get("cycle_years", 5) or 5),
        params.get("profit") or {},
        force_refresh=force_refresh,
    )
    loaded = payload["loaded"]
    inputs = payload["inputs"]
    fund_in, ctype = _company_context(
        loaded,
        params.get("company_type_rules") or {},
        company_type_override,
        inputs,
        inputs.get("close"),
        inputs.get("pb_ratio"),
        payload["ledger"],
    )
    sys_cfg = dict(params.get("system") or {})
    sys_cfg["parameter_hash"] = params_res.get("content_hash") or ""
    sys_cfg["parameter_path"] = params_res.get("path") or ""
    return {
        **payload,
        "vdate": vdate,
        "cutoff": cutoff,
        "sys_cfg": sys_cfg,
        "val_cfg": params.get("valuation") or {},
        "fund_in": fund_in,
        "ctype": ctype,
        "params_hash": params_res.get("content_hash") or "",
    }


def _formal_valuation_models(
    fund_in, profit_for_fwd, forecast, dcf_cfg, val_cfg, code6
):
    from .dcf_inputs import resolve_dcf_formal_inputs

    fund_for_dcf = resolve_dcf_formal_inputs(
        fund_in,
        symbol=code6,
        core_snapshot=fund_in.get("core_db_snapshot"),
        latest_balance=fund_in.get("balance_latest"),
        prior_balance=fund_in.get("balance_prior"),
    )
    fund_in.update(
        {
            k: fund_for_dcf[k]
            for k in (
                "capex",
                "delta_nwc",
                "da",
                "cfo",
                "cash",
                "total_debt",
                "net_debt",
                "dcf_input_trace",
            )
            if k in fund_for_dcf
        }
    )
    dcf_formal = run_dcf_formal(
        fund_for_dcf, profit_for_fwd, dcf_cfg, forecast=forecast
    )
    ev_ebitda = models.run_ev_ebitda(
        fund_in, profit_for_fwd, val_cfg.get("ev_ebitda") or {}
    )
    sotp = models.run_sotp(fund_in, val_cfg.get("sotp") or {})
    return dcf_formal, ev_ebitda, sotp


def _model_bundle(fund_in, ctype, val_cfg, quality=None, *, code6):
    profit = models.normalize_profit(fund_in)
    forecast = models.build_scenarios(profit, fund_in, ctype)

    pe_cfg = val_cfg.get("pe") or {}
    primary = ctype.get("primary") or ""
    pe_model = models.run_pe_scenarios(profit, primary, pe_cfg, forecast=forecast)
    pe_model = apply_quality_to_pe(pe_model, quality)
    # Stage C：历史/可比 PE 通道（默认不改倍数，仅挂通道 + REVIEW）
    type_base = models.pe_base_for_type(primary, pe_cfg)
    pe_channel = build_pe_channel(fund_in, pe_cfg, type_base_pe=type_base)
    use_ch = bool(pe_cfg.get("apply_channel_to_base"))
    pe_model = apply_channel_to_pe_model(
        pe_model, pe_channel, use_suggested=use_ch
    )
    cycle_pe = models.run_cycle_pe(profit, primary, pe_cfg)
    pb_model = models.run_pb(fund_in, primary, val_cfg.get("pb") or {})
    # C8-3：PE/PROXY 利润基础优先预测 base
    from .forecast import forecast_base_profit

    fb = forecast_base_profit(forecast)
    profit_for_fwd = (
        {**profit, "P4_normalized": fb} if fb is not None else profit
    )
    div_models = models.run_dividend_models(
        fund_in, profit_for_fwd, val_cfg.get("dividend") or {}
    )
    dcf_cfg = val_cfg.get("dcf") or {}
    dcf_model = models.run_dcf_simple(profit_for_fwd, dcf_cfg)
    # 阶段 E：正式 DCF 输入链路（CAPEX/ΔNWC）；缺则仍由 dcf_formal → N/A
    dcf_formal, ev_ebitda, sotp = _formal_valuation_models(
        fund_in, profit_for_fwd, forecast, dcf_cfg, val_cfg, code6
    )

    assumed_pe = models.pe_base_for_type(primary, pe_cfg)
    if pe_model.get("status") == "PASS":
        assumed_pe = float(
            (pe_model.get("scenarios") or {}).get("base", {}).get("pe") or assumed_pe
        )
    elif cycle_pe.get("status") == "PASS":
        assumed_pe = float(
            (cycle_pe.get("scenarios") or {}).get("base", {}).get("pe") or assumed_pe
        )

    valuations = {
        "PE": pe_model,
        "CYCLE_PE": cycle_pe,
        "PB": pb_model,
        "DIVIDEND_A": div_models["DIVIDEND_A"],
        "DIVIDEND_B": div_models["DIVIDEND_B"],
        "DIVIDEND_YIELD": div_models["DIVIDEND_YIELD"],
        "DCF": dcf_model,
        "DCF_FORMAL": dcf_formal,
        "EV_EBITDA": ev_ebitda,
        "SOTP": sotp,
    }
    valuations = gate_valuations(valuations, ctype)
    return profit, forecast, valuations, assumed_pe


def _reverse_context(close, pe, profit, market_cap, assumed_pe, warnings):
    mcap_for_reverse = market_cap
    if (
        mcap_for_reverse is None
        and close
        and pe
        and float(pe) > 0
        and profit.get("P4_normalized")
    ):
        mcap_for_reverse = float(pe) * float(profit["P4_normalized"])
        warnings.append("市值由 当前PE×P4 近似（缺股本）")
    reverse = models.run_reverse(mcap_for_reverse, float(assumed_pe), profit)
    return reverse, mcap_for_reverse, warnings


def _hard_stops(
    data_quality: dict[str, Any],
    profit: dict[str, Any],
    valuations: dict[str, Any],
    inputs: dict[str, Any],
) -> list[str]:
    return collect_hard_stops(data_quality, profit, valuations, inputs)


def _compute_status(
    data_quality,
    profit,
    pe_model,
    cycle_pe,
    pb_model,
    *,
    hard_stops: list[str] | None = None,
) -> str:
    """计算态：SUCCESS/PARTIAL/FAILED/BLOCKED；不代表人工审批。"""
    if data_quality["status"] == "REJECT":
        return "BLOCKED"
    # 关键数据缺失 / 过期缓存 → 硬停止 BLOCKED（不可 APPROVED）
    if data_quality["status"] == "HOLD" or profit.get("status") == "HOLD":
        return "BLOCKED"
    if hard_stops and hard_stops_block_compute(hard_stops):
        return "BLOCKED"
    passed = any(
        m.get("status") == "PASS" for m in (pe_model, cycle_pe, pb_model)
    )
    proxy_ok = (pe_model.get("status") in ("PASS", "PROXY")
                or cycle_pe.get("status") in ("PASS", "PROXY")
                or pb_model.get("status") == "PASS")
    if passed:
        return "SUCCESS"
    if proxy_ok:
        return "PARTIAL"
    return "PARTIAL"


def _result_payload(
    code6: str,
    ctx: dict[str, Any],
    compute_status: str,
    profit: dict[str, Any],
    forecast: dict[str, Any],
    valuations: dict[str, Any],
    reverse: dict[str, Any],
    mcap_for_reverse: float | None,
    risks: list[dict[str, Any]],
) -> dict[str, Any]:
    loaded = ctx["loaded"]
    close = loaded.get("close")
    data_quality = ctx["data_quality"]
    sys_cfg = ctx["sys_cfg"]
    return {
        "ok": compute_status != "BLOCKED",
        "run_id": ctx["run_id"],
        "status": compute_status,
        "compute_status": compute_status,
        "review_status": "DRAFT",
        "symbol": code6,
        "valuation_date": ctx["vdate"],
        "data_cutoff_date": ctx["cutoff"],
        "created_at": _now_iso(),
        "created_by": "system",
        "company": {
            "symbol": code6,
            "name": loaded.get("name") or "",
            "exchange": "SH" if code6.startswith(("5", "6", "9")) else "SZ",
        },
        "company_type": ctx["ctype"],
        "data_quality": data_quality,
        "inputs": ctx["inputs"],
        "profit": profit,
        "forecast": forecast,
        "valuations": valuations,
        "reverse": reverse,
        "market_state": {
            "note": (
                "总市值=收盘×总股本；流通市值单独字段；"
                "流动性独立，不改 P4（C11-2）"
            ),
            "close": close,
            "market_cap": mcap_for_reverse,
            "market_cap_total": ctx["inputs"].get("market_cap_total") or mcap_for_reverse,
            "market_cap_float": ctx["inputs"].get("market_cap_float"),
            "shares_basis": ctx["inputs"].get("shares_basis") or "total",
            "amount": loaded.get("amount"),
            "volume": loaded.get("volume"),
            "amount_avg_20": loaded.get("amount_avg_20"),
            "volume_avg_20": loaded.get("volume_avg_20"),
        },
        "risks": risks,
        "versions": {
            "model_version": sys_cfg.get("model_version", "1.0.0"),
            "parameter_version": sys_cfg.get("parameter_version", "default"),
            "parameter_hash": sys_cfg.get("parameter_hash") or "",
            "parameter_path": sys_cfg.get("parameter_path") or "",
            "git_commit": git_commit_hash(),
        },
        "intent_flag": "NOT_INVESTMENT_ADVICE",
        "disclaimer": "研究工作流输出；不构成买卖建议",
    }


def run_valuation(
    symbol: str,
    *,
    valuation_date: str | None = None,
    data_cutoff_date: str | None = None,
    company_type_override: str | None = None,
    force_refresh: bool = False,
    save: bool = True,
    compare_run_id: str | None = None,
) -> dict[str, Any]:
    """单票估值运行（方案第十三章流程缩略首期实现）。

    compare_run_id：可选，挂 C12-3 重跑失效监控（对比历史 run）。
    """
    code6 = _norm_code6(symbol)
    if not code6:
        return _error_response("E001", "证券代码必须为 6 位数字")

    ctx = _build_valuation_context(
        code6, valuation_date, data_cutoff_date, company_type_override, force_refresh
    )
    if ctx.get("params_blocked"):
        return _params_blocked_response(ctx)

    # 执行核心估值流程
    result = _execute_valuation_pipeline(code6, ctx, save)
    if compare_run_id and result.get("ok") is not False:
        try:
            from quant.valuation.drift import attach_invalidation_monitor
            from quant.valuation.store import load_run

            prev = load_run(str(compare_run_id).strip())
            attach_invalidation_monitor(result, prev)
            # 监控字段变更后刷新报告（若已生成）
            if result.get("report_markdown") is not None:
                from quant.valuation.report import render_markdown

                result["report_markdown"] = render_markdown(result)
            if save and result.get("run_id"):
                from quant.valuation.store import save_run

                save_run(result, overwrite=True)
        except Exception:
            result.setdefault("warnings", [])
            if isinstance(result.get("warnings"), list):
                result["warnings"].append("invalidation_monitor_attach_failed")
    return result


def _error_response(error: str, message: str) -> dict[str, Any]:
    return {
        "ok": False,
        "status": "BLOCKED",
        "compute_status": "BLOCKED",
        "review_status": "REJECTED",
        "error": error,
        "message": message,
    }


def _params_blocked_response(ctx: dict[str, Any]) -> dict[str, Any]:
    return {
        "ok": False,
        "status": "BLOCKED",
        "compute_status": "BLOCKED",
        "review_status": "REJECTED",
        "error": "E_PARAMS",
        "message": ctx.get("params_error") or "参数加载失败",
        "versions": {
            "parameter_hash": ctx.get("params_hash") or "",
            "parameter_path": ctx.get("params_path") or "",
        },
        "valuation_date": ctx.get("vdate"),
        "data_cutoff_date": ctx.get("cutoff"),
    }


def _build_valuation_context(
    code6: str,
    valuation_date: str | None,
    data_cutoff_date: str | None,
    company_type_override: str | None,
    force_refresh: bool,
) -> dict[str, Any]:
    """构建估值上下文，包含参数、输入数据、公司画像等。"""
    return _valuation_context(
        code6, valuation_date, data_cutoff_date, company_type_override, force_refresh=force_refresh
    )


def _finalize_valuation_result(
    result: dict[str, Any],
    loaded: dict[str, Any],
    close: float | None,
    profit: dict[str, Any],
    save: bool,
) -> dict[str, Any]:
    """补充分析、审计与报告，并按需保存运行结果。"""
    # 流动性分析
    _add_liquidity_analysis(result, loaded, close, profit)

    # C9-5：主模型 + 交叉验证（禁简单平均）
    result["cross_validation"] = build_cross_validation(
        result.get("valuations") or {},
        result.get("company_type") or {},
    )

    # Stage C：PE×利润敏感性（不与其他模型平均）
    result["sensitivity"] = build_pe_sensitivity(
        result.get("valuations") or {},
        result.get("profit") or {},
        result.get("forecast") or {},
    )

    # C20 SOP / 审核清单 + C16-3 回测资格标签
    result = attach_sop(result)

    # C19-2：报告渲染前写入哈希，使 MD 审计章可见 input_hash / git
    result = store.attach_audit_hashes(result)

    # 生成报告（C13-3 流程清单先占位供报告引用，落盘后再按 saved 回填）
    result["executive_answers"] = report.build_executive_answers(result)
    result["process_checklist"] = build_process_checklist(result, saved=False)
    result["report_markdown"] = report.render_markdown(result)
    result["process_checklist"] = build_process_checklist(result, saved=False)

    if save:
        result = store.save_run(result)
        result["process_checklist"] = build_process_checklist(result, saved=True)
    return result


def _execute_valuation_pipeline(
    code6: str, ctx: dict[str, Any], save: bool
) -> dict[str, Any]:
    """执行完整的估值流水线。"""
    loaded = ctx["loaded"]
    close = loaded.get("close")
    pe = loaded.get("pe_ratio")
    warnings = ctx["warnings"]
    data_quality = ctx["data_quality"]

    # C4-2 勾稽检查
    data_quality = _apply_consistency_checks(data_quality, loaded, ctx)
    ctx["data_quality"] = data_quality

    # 质量评估
    quality = evaluate_financial_quality({**loaded, **ctx["fund_in"]})

    # 模型组合
    profit, forecast, valuations, assumed_pe = _model_bundle(
        ctx["fund_in"], ctx["ctype"], ctx["val_cfg"], quality, code6=code6
    )

    # 反向估值
    reverse, mcap_for_reverse, warnings = _reverse_context(
        close, pe, profit, ctx["market_cap"], assumed_pe, warnings
    )

    # 隐含经营要求
    implied = _run_implied_analysis(
        mcap_for_reverse, assumed_pe, profit, loaded, ctx["fund_in"], forecast
    )
    reverse = enrich_reverse_with_implied(reverse, implied)

    # 合并警告
    _merge_warnings(data_quality, warnings, implied)

    # 计算状态和风险（先 hard_stops，再决定 BLOCKED）
    pe_model = valuations["PE"]
    cycle_pe = valuations["CYCLE_PE"]
    pb_model = valuations["PB"]
    hard_stops = _hard_stops(data_quality, profit, valuations, ctx["inputs"])
    compute_status = _compute_status(
        data_quality, profit, pe_model, cycle_pe, pb_model,
        hard_stops=hard_stops,
    )

    risks, risk_policy = _build_risks(
        data_quality,
        profit,
        valuations,
        ctx["inputs"],
        quality,
        implied,
        consistency=None,  # consistency 已在 data_quality 中
        hard_stops=hard_stops,
    )

    # PE 参数校准检查
    _check_pe_calibration(ctx["val_cfg"], data_quality)

    # 构建结果
    result = _build_result(
        code6,
        ctx,
        compute_status,
        profit,
        forecast,
        valuations,
        reverse,
        mcap_for_reverse,
        risks,
        quality,
        data_quality,
        implied,
        hard_stops=hard_stops,
        risk_policy=risk_policy,
    )
    return _finalize_valuation_result(result, loaded, close, profit, save)


def _apply_consistency_checks(
    data_quality: dict[str, Any], loaded: dict[str, Any], ctx: dict[str, Any]
) -> dict[str, Any]:
    """应用一致性检查。"""
    check_metrics = {
        **loaded,
        **ctx["fund_in"],
        "market_cap": ctx.get("market_cap"),
        "market_cap_total": (ctx.get("inputs") or {}).get("market_cap_total"),
    }
    consistency = run_consistency_checks(check_metrics)
    return apply_checks_to_data_quality(data_quality, consistency)


def _run_implied_analysis(
    mcap_for_reverse: float | None,
    assumed_pe: float,
    profit: dict[str, Any],
    loaded: dict[str, Any],
    fund_in: dict[str, Any],
    forecast: dict[str, Any],
) -> dict[str, Any]:
    """运行隐含经营要求分析。"""
    return run_implied_operating_requirements(
        market_cap=mcap_for_reverse,
        assumed_pe=float(assumed_pe),
        profit=profit,
        metrics={**loaded, **fund_in},
        forecast=forecast,
    )


def _merge_warnings(
    data_quality: dict[str, Any],
    warnings: list[str],
    implied: dict[str, Any],
) -> None:
    """合并警告信息（C4-1：只追加）。"""
    from .data_quality import append_warnings

    updated = append_warnings(data_quality, *warnings, *(implied.get("warnings") or []))
    data_quality["warnings"] = updated["warnings"]


def _build_risks(
    data_quality: dict[str, Any],
    profit: dict[str, Any],
    valuations: dict[str, Any],
    inputs: dict[str, Any],
    quality: dict[str, Any],
    implied: dict[str, Any],
    consistency: dict[str, Any] | None,
    *,
    hard_stops: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """构建风险列表并分层（C12-2：VETO/HIGH_REVIEW 不可抵消）。"""
    risks = _collect_risks(data_quality, profit, valuations)
    stops = list(hard_stops) if hard_stops is not None else _hard_stops(
        data_quality, profit, valuations, inputs
    )
    for stop in stops:
        risks.append({
            "risk_id": f"R_STOP_{stop}",
            "risk_type": "硬停止",
            "severity": "HIGH",
            "evidence": stop,
        })

    for sig in quality.get("signals") or []:
        risks.append({
            "risk_id": sig.get("signal_id") or "R_QUALITY",
            "risk_type": f"财务质量·{sig.get('title') or ''}",
            "severity": sig.get("severity") or "INFO",
            "evidence": sig.get("evidence") or "",
        })

    checks = consistency or data_quality.get("consistency_checks") or {}
    for finding in checks.get("findings") or []:
        if finding.get("severity") in ("WARN", "HOLD"):
            risks.append({
                "risk_id": f"R_CHECK_{finding.get('check_id')}",
                "risk_type": f"勾稽·{finding.get('title') or ''}",
                "severity": "HIGH" if finding.get("severity") == "HOLD" else "MEDIUM",
                "evidence": finding.get("evidence") or "",
            })

    if implied.get("realizability") == "UNREALIZABLE":
        risks.append({
            "risk_id": "R_IMPLIED_UNREALIZABLE",
            "risk_type": "市场隐含·产能不可实现",
            "severity": "HIGH",
            "evidence": implied.get("feasibility_label") or "不可实现",
        })

    return finalize_risks(risks, stops)


def _check_pe_calibration(val_cfg: dict[str, Any], data_quality: dict[str, Any]) -> None:
    """检查 PE 参数校准状态。"""
    pe_calib = str((val_cfg.get("pe") or {}).get("calibration_status") or "uncalibrated")
    if pe_calib == "uncalibrated" and "PE参数未校准" not in data_quality["warnings"]:
        data_quality["warnings"].append("PE参数未校准（uncalibrated）")


def _build_result(
    code6: str,
    ctx: dict[str, Any],
    compute_status: str,
    profit: dict[str, Any],
    forecast: dict[str, Any],
    valuations: dict[str, Any],
    reverse: dict[str, Any],
    mcap_for_reverse: float | None,
    risks: list[dict[str, Any]],
    quality: dict[str, Any],
    data_quality: dict[str, Any],
    implied: dict[str, Any],
    *,
    hard_stops: list[str] | None = None,
    risk_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """构建最终结果字典。"""
    result = _result_payload(
        code6, ctx, compute_status, profit, forecast, valuations,
        reverse, mcap_for_reverse, risks
    )
    stops = (
        list(hard_stops)
        if hard_stops is not None
        else _hard_stops(data_quality, profit, valuations, ctx["inputs"])
    )
    result["hard_stops"] = stops
    if risk_policy is None:
        _, risk_policy = finalize_risks(risks, stops)
    result["risk_policy"] = risk_policy
    result["financial_quality"] = quality
    result["consistency_checks"] = data_quality.get("consistency_checks", {})
    result["implied_ops"] = implied
    return result


def _add_liquidity_analysis(
    result: dict[str, Any],
    loaded: dict[str, Any],
    close: float | None,
    profit: dict[str, Any],
) -> None:
    """添加流动性分析。"""
    profit_snapshot = dict(profit)
    liquidity = build_market_liquidity(
        {
            "close": close,
            "amount": loaded.get("amount"),
            "volume": loaded.get("volume"),
            "amount_avg_20": loaded.get("amount_avg_20"),
            "volume_avg_20": loaded.get("volume_avg_20"),
        },
        float_shares=loaded.get("float_shares"),
    )
    result["market_state"]["liquidity"] = liquidity
    assert_liquidity_does_not_touch_profit(profit_snapshot, result["profit"])
