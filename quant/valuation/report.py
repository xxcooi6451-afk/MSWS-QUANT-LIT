"""估值报告 Markdown 生成。"""
from __future__ import annotations

from typing import Any


def _fmt_yi(v: Any) -> str:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "—"
    return f"{x / 1e8:.2f} 亿"


def _fmt_num(v: Any, digits: int = 2) -> str:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "—"
    return f"{x:.{digits}f}"


def _fmt_pct(v: Any) -> str:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "—"
    return f"{x * 100:.1f}%"


def _profile_summary_bits(ctype: dict[str, Any]) -> list[str]:
    dims = ctype.get("dimensions") or {}
    if not dims and not ctype.get("applicable_models"):
        return []
    return [
        f"- 三维画像：行业 `{dims.get('industry_attr') or '—'}` · "
        f"模式 `{dims.get('business_model') or '—'}` · "
        f"阶段 `{dims.get('operating_stage') or '—'}`"
        f"（置信 {ctype.get('confidence') if ctype.get('confidence') is not None else '—'}）",
        f"- 适用模型：{', '.join(ctype.get('applicable_models') or []) or '—'}",
        f"- 不适用模型：{', '.join(ctype.get('inapplicable_models') or []) or '—'}",
    ]


def _model_honesty_tag(model: dict[str, Any] | None, key: str = "") -> str | None:
    """C15-1：正式 / 待校准 / PROXY / N/A，禁止未校准或代理冒充正式。"""
    m = model or {}
    st = str(m.get("status") or "")
    code = str(m.get("model_code") or key or "")
    if st == "N/A":
        return f"{code}(N/A:{m.get('reason') or '不适用'})"
    if (
        st == "PROXY"
        or code == "PROFIT_CAP_PROXY"
        or m.get("role") == "proxy_cross"
    ):
        return f"{code}(PROXY参考)"
    if (
        m.get("review_required")
        or m.get("review_flag") == "REVIEW_REQUIRED"
        or str(m.get("calibration_status") or "") == "uncalibrated"
    ):
        return f"{code}(待校准复核)"
    if st == "PASS":
        return f"{code}(正式)"
    return None


def _used_model_labels(vals: dict[str, Any]) -> list[str]:
    used_models = []
    for key, model in vals.items():
        tag = _model_honesty_tag(model, key)
        if tag and "(N/A:" not in tag:
            used_models.append(tag)
    if not used_models:
        used_models = ["暂无适用正式模型"]
    return used_models


def _forecast_drivers(forecast: dict[str, Any]) -> list[str]:
    drivers: list[str] = []
    for name in ("bear", "base", "bull"):
        row = (forecast.get("scenarios") or {}).get(name) or {}
        drivers.extend(row.get("assumptions") or [])
    return list(dict.fromkeys(drivers))[:4] or ["待补经营驱动拆解（销量/价格/产能）"]


def _top_risk(risks: list[dict[str, Any]], quality: dict[str, Any]) -> str:
    top_risk = "—"
    if risks:
        r0 = risks[0]
        top_risk = f"{r0.get('risk_type') or ''}：{r0.get('evidence') or ''}".strip("：")
    q_signals = quality.get("signals") or []
    if q_signals and top_risk == "—":
        top_risk = q_signals[0].get("title") or "—"
    return top_risk or "—"


def _manual_review_items(
    inputs: dict[str, Any], profit: dict[str, Any]
) -> list[str]:
    manual = []
    if (inputs.get("pit_status") or "") != "PIT_OK":
        manual.append("披露日/PIT")
    if profit.get("P2_deducted") is None:
        manual.append("扣非利润 P2")
    if inputs.get("shares") is None:
        manual.append("总股本")
    if not manual:
        manual = ["无强制缺项；建议复核台账与质量信号"]
    return manual


def _scenario_equity(model: dict[str, Any], name: str) -> Any:
    row = (model.get("scenarios") or {}).get(name) or {}
    return row.get("equity_value")


def _primary_scenario_band(
    primary_model: dict[str, Any], source: str
) -> tuple[str, str, str, str] | None:
    scenarios = primary_model.get("scenarios") or {}
    if scenarios and (scenarios.get("base") or scenarios.get("bear")):
        return (
            _fmt_yi(_scenario_equity(primary_model, "bear")),
            _fmt_yi(_scenario_equity(primary_model, "base")),
            _fmt_yi(_scenario_equity(primary_model, "bull")),
            f"主模型 {source} 三情景",
        )
    return None


def _central_primary_band(
    primary: dict[str, Any],
    primary_model: dict[str, Any],
    pe: dict[str, Any],
    source: str,
) -> tuple[str, str, str, str] | None:
    primary_eq = primary.get("equity_value")
    if primary_eq is None:
        primary_eq = (primary_model or {}).get("equity_value")
    if primary_eq is None:
        return None
    has_pe = any(
        (pe.get(n) or {}).get("equity_value") is not None
        for n in ("bear", "base", "bull")
    )
    if has_pe:
        return (
            _fmt_yi((pe.get("bear") or {}).get("equity_value")),
            _fmt_yi(primary_eq),
            _fmt_yi((pe.get("bull") or {}).get("equity_value")),
            f"中枢=主模型 {source}；悲观/乐观取 PE 参考带",
        )
    mid = _fmt_yi(primary_eq)
    return mid, mid, mid, f"主模型 {source} 仅中枢"


def _scenario_band(result: dict[str, Any]) -> tuple[str, str, str, str]:
    """区间优先主模型三情景；否则中枢=主估值，PE 情景作参考带。"""
    cv = result.get("cross_validation") or {}
    primary = cv.get("primary") or {}
    key = primary.get("key")
    vals = result.get("valuations") or {}
    primary_model = (vals.get(key) if key else None) or {}
    pe = (vals.get("PE") or {}).get("scenarios") or {}
    source = str(primary.get("model_code") or key or "PE")

    band = _primary_scenario_band(primary_model, source)
    if band is not None:
        return band
    band = _central_primary_band(primary, primary_model, pe, source)
    if band is not None:
        return band

    return (
        _fmt_yi((pe.get("bear") or {}).get("equity_value")),
        _fmt_yi((pe.get("base") or {}).get("equity_value")),
        _fmt_yi((pe.get("bull") or {}).get("equity_value")),
        "回退 PE 三情景",
    )


def _invalidation_conditions(result: dict[str, Any]) -> str:
    items = [
        "利润调整无证据或不为 CONFIRMED",
        "关键数据缺失或 DATA_HOLD / PROFIT_HOLD",
        "参数未校准仍给出正式结论",
        "披露日后数据被前视使用（PIT 不完整）",
        "过期缓存或股本/市值口径无法核对",
    ]
    pit = str((result.get("inputs") or {}).get("pit_status") or "PIT_INCOMPLETE")
    if pit != "PIT_OK":
        items.insert(0, f"当前 PIT={pit}，正式结论失效")
    stops = result.get("hard_stops") or []
    if stops:
        items.insert(0, "硬停止：" + "、".join(str(s) for s in stops[:3]))
    mon = result.get("invalidation_monitor") or {}
    triggers = mon.get("invalidation_triggers") or []
    if triggers:
        items.insert(0, "重跑监控触发：" + "、".join(str(t) for t in triggers[:5]))
    return "；".join(items)


def build_executive_answers(result: dict[str, Any]) -> list[dict[str, str]]:
    """方案 15.2：执行摘要必答题（可占位，不可省略）。"""
    ctype = ((result.get("company_type") or {}).get("primary")) or "待识别"
    profit = result.get("profit") or {}
    forecast = result.get("forecast") or {}
    vals = result.get("valuations") or {}
    rev = result.get("reverse") or {}
    quality = result.get("financial_quality") or {}
    used_models = _used_model_labels(vals)
    drivers = _forecast_drivers(forecast)
    bear, base, bull, band_note = _scenario_band(result)
    ops = rev.get("operating_requirements") or {}
    feasible = ops.get("feasibility") or rev.get("feasibility") or "—"

    return [
        {"q": "企业是什么类型？", "a": str(ctype)},
        {
            "q": "使用什么利润口径？",
            "a": "P4 标准化利润（P3 仅合并 CONFIRMED 台账；禁止单季×4）",
        },
        {
            "q": "标准化利润是多少？（真实可持续盈利能力）",
            "a": _fmt_yi(profit.get("P4_normalized")),
        },
        {"q": "未来三年关键驱动是什么？", "a": "；".join(drivers)},
        {
            "q": "采用哪些估值模型？为什么？",
            "a": "、".join(used_models)
            + "；类型适配，不适用者标 N/A 并保留原因",
        },
        {
            "q": "悲观、中性、乐观估值分别是多少？",
            "a": f"悲观 {bear} / 中性 {base} / 乐观 {bull}（{band_note}）",
        },
        {
            "q": "当前市值隐含了什么增长要求？",
            "a": (
                f"隐含利润 {_fmt_yi(rev.get('implied_profit'))}；"
                f"3年CAGR {_fmt_pct(rev.get('implied_cagr_3y'))}；"
                f"预期差 {rev.get('expectation_gap') or '—'}；"
                f"经营约束 {feasible}"
            ),
        },
        {
            "q": "最大风险是什么？",
            "a": _top_risk(result.get("risks") or [], quality),
        },
        {
            "q": "哪些假设失效会推翻结论？",
            "a": _invalidation_conditions(result),
        },
        {
            "q": "哪些数据还需要人工核实？",
            "a": "、".join(
                _manual_review_items(result.get("inputs") or {}, profit)
            ),
        },
    ]


def _pit_summary_line(inputs: dict[str, Any]) -> str:
    pit = inputs.get("pit_status") or "PIT_INCOMPLETE"
    return f"- PIT 完整性：`{pit}`" + (
        " · ⚠ 非正式结论" if pit != "PIT_OK" else ""
    )


def _summary_lines(result: dict[str, Any]) -> list[str]:
    c = result.get("company") or {}
    profit = result.get("profit") or {}
    versions = result.get("versions") or {}
    inputs = result.get("inputs") or {}
    answers = result.get("executive_answers") or build_executive_answers(result)
    lines = [
        f"# 企业估值报告 · {c.get('symbol') or result.get('symbol') or '—'}"
        f" {c.get('name') or ''}".rstrip(),
        "",
        "> **边界：** 本报告为研究工作流输出，不构成投资建议；不保证目标价或收益率。",
        "> **SOP：** PIT 不完整不得出正式结论；PROXY 模型仅交叉参考；自动运行审核态恒为 DRAFT。",
        "",
        "## 1. 执行摘要",
        "",
        f"- 证券代码：`{result.get('symbol')}`",
        f"- 估值日期（行情）：`{result.get('valuation_date')}`",
        f"- 数据截止（PIT）：`{result.get('data_cutoff_date')}`",
    ]
    vdate = str(result.get("valuation_date") or "")[:10]
    cutoff = str(result.get("data_cutoff_date") or "")[:10]
    if vdate and cutoff and vdate != cutoff:
        lines.append(
            f"- 日期分离（C13-1）：行情≠基本面 cutoff（`{vdate}` / `{cutoff}`）"
        )
    lines.extend(
        [
            _pit_summary_line(inputs),
            f"- 股本/市值口径：`{inputs.get('shares_basis') or 'total'}`（总股本×收盘）",
            f"- 企业类型：{((result.get('company_type') or {}).get('primary')) or '—'}",
            *_profile_summary_bits(result.get("company_type") or {}),
            f"- 利润口径：P4 标准化 = {_fmt_yi(profit.get('P4_normalized'))}",
            f"- 计算状态：`{result.get('compute_status') or result.get('status')}`",
            f"- 审核状态：`{result.get('review_status') or 'DRAFT'}`"
            f"（≠审批；自动路径不可 APPROVED）",
            f"- 模型/参数版本：`{versions.get('model_version')}` / "
            f"`{versions.get('parameter_version')}`",
            f"- 参数哈希：`{(versions.get('parameter_hash') or '—')[:12]}`",
            f"- 采用模型分层："
            f"{', '.join(_used_model_labels(result.get('valuations') or {}))}",
            "",
            "### 1.1 方案 15.2 必答题",
            "",
        ]
    )
    lines.extend(
        f"- **{item.get('q')}** {item.get('a') or '（待补充）'}"
        for item in answers
    )
    lines.append("")
    return lines


def _consistency_lines(checks: dict[str, Any]) -> list[str]:
    if not checks:
        return []
    lines = [f"- 勾稽状态：`{checks.get('status') or '—'}`"]
    lines.extend(
        f"- 勾稽[{finding.get('severity')}] "
        f"{finding.get('title')}: {finding.get('evidence')}"
        for finding in checks.get("findings") or []
        if finding.get("severity") in ("WARN", "HOLD")
    )
    lines.append("")
    return lines


def _liquidity_lines(mkt: dict[str, Any]) -> list[str]:
    liq = mkt.get("liquidity") or {}
    if not liq and mkt.get("amount") is None:
        return []
    band = liq.get("liquidity_band") or "unknown"
    amt_b = liq.get("amount_band") or "—"
    to_b = liq.get("turnover_band") or "—"
    vs = liq.get("vs_avg_amount")
    vs_txt = f"{vs:.2f}×均额" if isinstance(vs, (int, float)) else "—"
    risk = liq.get("trading_risk_note") or "不改基本面价值"
    return [
        f"- 流动性（独立层，不改 P4）：合成档 `{band}`"
        f"（成交额档 `{amt_b}` / 换手档 `{to_b}`） · "
        f"成交额 {_fmt_yi(liq.get('amount') or mkt.get('amount'))} · "
        f"20日均额 {_fmt_yi(liq.get('amount_avg_20') or mkt.get('amount_avg_20'))}"
        f"（相对 {vs_txt}） · "
        f"换手近似 {_fmt_pct(liq.get('turnover_approx'))}",
        f"- 交易风险讨论：{risk}",
    ]


def _data_lines(result: dict[str, Any]) -> list[str]:
    inputs = result.get("inputs") or {}
    quality = result.get("data_quality") or {}
    mkt = result.get("market_state") or {}
    checks = result.get("consistency_checks") or quality.get("consistency_checks") or {}
    lines = [
        "## 2. 数据与口径",
        "",
        f"- 数据准入：`{quality.get('status')}`",
        f"- 报告期：`{inputs.get('report_date') or '—'}`",
        f"- 股本口径：`{inputs.get('shares_basis') or mkt.get('shares_basis') or 'total'}`"
        f"（总市值 {_fmt_yi(mkt.get('market_cap_total') or mkt.get('market_cap'))}"
        f" / 流通市值 {_fmt_yi(mkt.get('market_cap_float'))}）",
        *_liquidity_lines(mkt),
        f"- 多期报告条数：`{inputs.get('history_n') or '—'}`"
        f" / 全量 `{inputs.get('history_total_n') or '—'}`",
        f"- 年报中枢样本：`{len(inputs.get('annual_history') or [])}` 年",
        f"- 调整台账：`{inputs.get('ledger_path') or '—'}`",
        f"- PIT 代理：`{inputs.get('pit_proxy') or 'report_date'}`"
        f" / 状态 `{inputs.get('pit_status') or 'PIT_INCOMPLETE'}`",
        *_schema_lines(inputs, quality),
        f"- 警告：{', '.join(quality.get('warnings') or []) or '无'}",
        *_dcf_input_lines(inputs),
        "",
    ]
    lines.extend(_consistency_lines(checks))
    return lines


def _dcf_input_lines(inputs: dict[str, Any]) -> list[str]:
    """正式 DCF 输入链路摘要（CAPEX/ΔNWC）；缺项诚实列出。"""
    trace = inputs.get("dcf_input_trace") or {}
    filled = trace.get("filled") or {}
    missing = list(trace.get("missing") or [])
    bits = [
        f"- 正式 DCF 输入：CAPEX {_fmt_yi(inputs.get('capex'))}"
        f" / ΔNWC {_fmt_yi(inputs.get('delta_nwc'))}"
        f" / DA {_fmt_yi(inputs.get('da'))}"
        f" / net_debt {_fmt_yi(inputs.get('net_debt'))}",
    ]
    if filled:
        srcs = [
            f"{k}←{(v or {}).get('source')}"
            for k, v in list(filled.items())[:6]
        ]
        bits.append(f"- DCF 输入来源：{'; '.join(srcs)}")
    if missing:
        bits.append(
            f"- DCF 缺组件（将 N/A）：{', '.join(missing)}（禁止预测代理填补）"
        )
    return bits


def _schema_lines(inputs: dict[str, Any], quality: dict[str, Any]) -> list[str]:
    schema = quality.get("schema") or {}
    status = schema.get("status") or inputs.get("schema_status")
    if not status:
        return []
    bits = [
        f"- Schema（C3-3）：`{status}` · 币种 `{schema.get('currency') or inputs.get('currency') or 'CNY'}`"
        f" · 合并 `{schema.get('consolidation') or inputs.get('consolidation') or '—'}`"
        f" · 字典 `{schema.get('dictionary_version') or inputs.get('dictionary_version') or '—'}`"
    ]
    if schema.get("missing_r0"):
        bits.append(f"- Schema R0 缺失：{', '.join(schema['missing_r0'])}（阻断正式）")
    if schema.get("missing_r1"):
        bits.append(f"- Schema R1 缺失：{', '.join(schema['missing_r1'])}")
    return bits


def _profit_lines(profit: dict[str, Any]) -> list[str]:
    lines = [
        "## 3. 利润标准化（P1–P4 并列，不互相覆盖）",
        "",
        "| 口径 | 金额 |",
        "|---|---:|",
        f"| P1 报告归母 | {_fmt_yi(profit.get('P1_reported'))} |",
        f"| P2 扣非归母 | {_fmt_yi(profit.get('P2_deducted'))} |",
        f"| p2_proxy（非扣非） | {_fmt_yi(profit.get('p2_proxy'))} |",
        f"| P3 调整后 | {_fmt_yi(profit.get('P3_adjusted'))} |",
        f"| P4 标准化 | {_fmt_yi(profit.get('P4_normalized'))} |",
    ]
    # C5-4：无意义 P5 不展示
    if profit.get("P5_cycle_mid") is not None:
        lines.append(f"| P5 周期中枢 | {_fmt_yi(profit.get('P5_cycle_mid'))} |")
    src = profit.get("P1_source")
    if src:
        lines.append(f"| P1 来源 | `{src}` |")
    lines.extend(
        [
            "",
            f"> {profit.get('note') or ''}",
            "",
        ]
    )
    applied = profit.get("adjustments_applied") or []
    if applied:
        lines += ["已应用调整项："]
        for a in applied:
            lines.append(
                f"- `{a.get('id') or 'adj'}` {a.get('direction')} "
                f"{_fmt_yi(a.get('amount_after_tax'))} · {a.get('evidence') or ''}"
            )
        lines.append("")
    return lines


def _forecast_lines(forecast: dict[str, Any]) -> list[str]:
    lines = [
        "## 4. 三情景盈利预测",
        "",
    ]
    sc = forecast.get("scenarios") or {}
    if sc:
        _add_forecast_header(lines, forecast)
        _add_forecast_table(lines, sc)
        _add_forecast_assumptions(lines, sc)
        _add_forecast_horizon(lines, forecast)
        _add_forecast_cashflow(lines, sc)
        lines.append(f"> {forecast.get('note') or ''}")
        lines.append("")
    else:
        lines.append(f"- 无法生成：{forecast.get('reason') or '—'}")
        lines.append("")
    return lines


def _add_forecast_header(lines: list[str], forecast: dict[str, Any]) -> None:
    lines.append(
        f"- 方法：`{forecast.get('method') or '—'}`"
        f" · 模板：`{forecast.get('template_id') or 'generic'}`"
    )
    lines.append("")


def _add_forecast_table(lines: list[str], sc: dict[str, Any]) -> None:
    lines += [
        "| 情景 | 净利润 | 收入(锚定后) | 毛利率 | 费用率 | 关键驱动 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name, row in sc.items():
        drivers = row.get("drivers") or {}
        drv = ", ".join(f"{k}={v}" for k, v in list(drivers.items())[:4])
        lines.append(
            f"| {name} | {_fmt_yi(row.get('np'))} | {_fmt_yi(row.get('revenue'))} "
            f"| {_fmt_pct(row.get('gross_margin'))} | {_fmt_pct(row.get('opex_ratio'))} "
            f"| {drv or '—'} |"
        )
    lines.append("")


def _add_forecast_assumptions(lines: list[str], sc: dict[str, Any]) -> None:
    lines.append("假设摘录：")
    for name, row in sc.items():
        assumptions = "；".join((row.get("assumptions") or [])[:3])
        lines.append(f"- **{name}**：{assumptions or '—'}")
    lines.append("")


def _add_forecast_horizon(lines: list[str], forecast: dict[str, Any]) -> None:
    path = forecast.get("horizon_path") or []
    if path:
        lines.append(
            f"- 多期路径（T+1…T+{forecast.get('horizon_years') or len(path)}，"
            f"隐含增速 {_fmt_pct((forecast.get('anchor') or {}).get('implied_g'))}）："
        )
        for step in path:
            np_cell = step.get("np") or {}
            lines.append(
                f"  - `{step.get('year')}` 净利润 {_fmt_yi(np_cell.get('value'))}"
                f" · 置信 {np_cell.get('confidence') if np_cell.get('confidence') is not None else '—'}"
            )
        lines.append("")


def _add_forecast_cashflow(lines: list[str], sc: dict[str, Any]) -> None:
    base_eng = ((sc.get("base") or {}).get("engine_outputs") or {})
    cf = (base_eng.get("cashflow") or {}).get("items") or {}
    if cf:
        lines.append(
            f"- 现金流代理（base）：CFO {_fmt_yi((cf.get('cfo') or {}).get('value'))}"
            f" / CAPEX {_fmt_yi((cf.get('capex') or {}).get('value'))}"
            f" / FCF {_fmt_yi((cf.get('fcf') or {}).get('value'))}"
        )
        lines.append("")


def _scenario_table_lines(scenarios: dict[str, Any], profit_label: str) -> list[str]:
    lines = [
        f"| 情景 | PE | {profit_label} | 股权价值 |",
        "|---|---:|---:|---:|",
    ]
    for name, row in scenarios.items():
        lines.append(
            f"| {name} | {_fmt_num(row.get('pe'))} | {_fmt_yi(row.get('profit'))} "
            f"| {_fmt_yi(row.get('equity_value'))} |"
        )
    lines.append("")
    return lines


def _pe_lines(pe: dict[str, Any]) -> list[str]:
    lines = ["## 5. 主估值 · PE 三情景", ""]
    if pe.get("status") != "PASS":
        lines.extend([f"- 不适用：{pe.get('reason') or pe.get('status')}", ""])
        return lines
    scenarios = pe.get("scenarios") or {}
    lines.extend(_scenario_table_lines(scenarios, "利润基础"))
    calib = pe.get("calibration_status") or "uncalibrated"
    flag = pe.get("review_flag") or (
        "REVIEW_REQUIRED" if pe.get("review_required") else "OK"
    )
    lines.append(f"- 参数来源：{pe.get('parameter_source')}")
    lines.append(f"- 校准状态：`{calib}` · 复核标记：`{flag}`")
    if pe.get("review_required") or flag == "REVIEW_REQUIRED":
        lines.append(
            f"- ⚠ {pe.get('note') or 'PE 未校准，不得作为正式定稿倍数'}"
        )
    ch = pe.get("pe_channel") or {}
    if ch:
        if ch.get("status") == "OK":
            lines.append(
                f"- PE 通道：n={ch.get('sample_count')} · "
                f"p25/p50/p75=`{_fmt_num(ch.get('p25'))}`/"
                f"`{_fmt_num(ch.get('p50'))}`/`{_fmt_num(ch.get('p75'))}` · "
                f"建议 base=`{_fmt_num(ch.get('suggested_base_pe'))}`"
            )
        else:
            lines.append(
                f"- PE 通道：`{ch.get('status')}` · {ch.get('note') or '样本不足'}"
            )
    lines.append("")
    return lines


def _cycle_pe_lines(cycle: dict[str, Any]) -> list[str]:
    lines = ["## 6. 周期 PE", ""]
    if cycle.get("status") != "PASS":
        lines.extend([f"- {cycle.get('reason') or cycle.get('status') or '—'}", ""])
        return lines
    scenarios = cycle.get("scenarios") or {}
    lines.extend(_scenario_table_lines(scenarios, "利润基础(P5)"))
    lines.extend([f"> {cycle.get('note') or ''}", ""])
    return lines


def _model_note_suffix(model: dict[str, Any]) -> str:
    note = model.get("note")
    return f" · {note}" if note else ""


def _cross_validation_lines(
    vals: dict[str, Any],
    cross: dict[str, Any] | None = None,
) -> list[str]:
    lines = ["## 7. 交叉验证（主模型 + 差异解释，禁止简单平均）", ""]
    cross = cross or {}
    primary = cross.get("primary") or {}
    if primary:
        if primary.get("status") == "PASS":
            lines.append(
                f"- **主模型** `{primary.get('model_code')}`："
                f"股权价值 {_fmt_yi(primary.get('equity_value'))}"
            )
        else:
            lines.append(
                f"- **主模型**：不可用（{primary.get('reason') or primary.get('status')}）"
            )
        lines.append("- 合成均价：不做（`NO_SIMPLE_AVERAGE`）")
        lines.append("")
    checks = cross.get("cross_checks")
    if checks:
        for c in checks:
            label = c.get("model_code") or c.get("key")
            status = c.get("status")
            if status in ("PASS", "PROXY"):
                tag = "PROXY参考" if c.get("role") == "proxy_cross" else "交叉"
                diff = c.get("diff_vs_primary") or ""
                lines.append(
                    f"- **{label}**（{tag}）：股权价值 {_fmt_yi(c.get('equity_value'))}"
                    f"（适用性 {c.get('applicability')}）"
                    f"{' · ' + diff if diff else ''}"
                    f"{' · ' + c.get('note') if c.get('note') else ''}"
                )
            else:
                lines.append(
                    f"- **{label}**：{c.get('note') or status or '—'}"
                )
        if cross.get("explanations"):
            lines.append("")
            lines.append("差异解释：")
            lines.extend(f"- {e}" for e in cross["explanations"][:6])
        lines.append("")
        return lines

    # 兼容：无 cross_validation 结构时回退旧列表
    for key in (
        "PB",
        "DIVIDEND_A",
        "DIVIDEND_B",
        "DIVIDEND_YIELD",
        "DCF_FORMAL",
        "EV_EBITDA",
        "SOTP",
        "DCF",
    ):
        model = vals.get(key) or {}
        label = str(model.get("model_code") or key)
        if key == "DCF" and label == "DCF":
            label = "PROFIT_CAP_PROXY"
        status = model.get("status")
        if status in ("PASS", "PROXY"):
            tag = "PROXY参考" if status == "PROXY" or label == "PROFIT_CAP_PROXY" else "正式"
            extra = ""
            if key == "PB" and model.get("quality_haircut") is not None:
                extra = f" · 净资产质量折价×{_fmt_num(model.get('quality_haircut'))}"
            lines.append(
                f"- **{label}**（{tag}）：股权价值 {_fmt_yi(model.get('equity_value'))}"
                f"（适用性 {model.get('applicability')}）"
                f"{extra}"
                f"{_model_note_suffix(model)}"
            )
        else:
            lines.append(
                f"- **{label}**：{model.get('reason') or status or '—'}"
            )
    lines.append("")
    return lines


def _reverse_chain_lines(rev: dict[str, Any]) -> list[str]:
    chain = rev.get("chain") or (rev.get("implied_ops") or {}).get("chain") or []
    if not chain:
        return []
    lines = ["", "隐含链路："]
    for step in chain:
        val = step.get("value")
        if isinstance(val, (int, float)):
            shown = (
                _fmt_yi(val)
                if step.get("unit") == "CNY"
                else _fmt_num(val, 3)
            )
        else:
            shown = str(val or step.get("reason") or "—")
        lines.append(f"- {step.get('label') or step.get('step')}: {shown}")
    return lines


def _reverse_pass_lines(rev: dict[str, Any]) -> list[str]:
    lines = [
        f"- 市值：{_fmt_yi(rev.get('market_cap'))}",
        f"- 假设 PE：{_fmt_num(rev.get('assumed_pe'))}",
        f"- 隐含利润：{_fmt_yi(rev.get('implied_profit'))}",
    ]
    if rev.get("implied_cagr_3y") is not None:
        lines.append(f"- 隐含 3 年 CAGR：{_fmt_pct(rev.get('implied_cagr_3y'))}")
    lines.append(f"- 预期差：{rev.get('expectation_gap') or '—'}")
    optional_rows = (
        ("implied_revenue", "隐含收入", _fmt_yi),
        ("implied_volume_index", "隐含销量指数", _fmt_num),
        ("implied_capacity_need", "隐含产能需求指数", _fmt_num),
        ("implied_capex_pressure", "隐含 CAPEX 压力指数", _fmt_num),
    )
    for key, label, formatter in optional_rows:
        if rev.get(key) is not None:
            if key == "implied_revenue":
                value = formatter(rev.get(key))
            else:
                value = formatter(rev.get(key), 3)  # type: ignore[call-arg]
            lines.append(f"- {label}：{value}")
    if rev.get("feasibility_label"):
        mark = "⚠ " if rev.get("realizability") == "UNREALIZABLE" else ""
        lines.append(f"- 产能可行性：{mark}`{rev.get('feasibility_label')}`")
    lines.extend(_reverse_chain_lines(rev))
    return lines


def _reverse_lines(rev: dict[str, Any]) -> list[str]:
    lines = ["## 8. 反向估值与市场隐含经营要求", ""]
    if rev.get("status") == "PASS":
        lines.extend(_reverse_pass_lines(rev))
    else:
        lines.append(f"- {rev.get('reason') or '—'}")
    lines.append("")
    return lines


def _quality_lines(quality: dict[str, Any]) -> list[str]:
    lines = ["## 8.5 财务质量（首期）", ""]
    if not quality:
        lines.extend(["- 未计算", ""])
        return lines
    lines.append(f"- 状态：`{quality.get('status')}` · 可用指标 `{quality.get('available_metric_count')}`")
    lines.append(f"> {quality.get('note') or ''}")
    lines.append("")
    cats = quality.get("categories") or {}
    labels = {
        "profitability": "盈利能力",
        "cashflow": "现金流质量",
        "operating": "营运效率",
        "leverage": "财务风险",
        "rd_capex": "研发与资本开支（代理）",
    }
    for key, title in labels.items():
        items = cats.get(key) or []
        bits = []
        for m in items:
            if m.get("available"):
                bits.append(f"{m.get('name')}={_fmt_num(m.get('value'))}{m.get('unit') or ''}")
            else:
                bits.append(f"{m.get('name')}=—")
        lines.append(f"- **{title}**：{'；'.join(bits) if bits else '—'}")
    signals = quality.get("signals") or []
    if signals:
        lines.append("")
        lines.append("质量信号：")
        lines.extend(
            f"- [{sig.get('severity')}] {sig.get('title')}："
            f"{sig.get('evidence')}"
            for sig in signals
        )
    lines.append("")
    return lines


def _risk_lines(
    risks: list[dict[str, Any]],
    risk_policy: dict[str, Any] | None = None,
) -> list[str]:
    lines = ["## 9. 风险清单", ""]
    policy = risk_policy or {}
    if policy.get("non_offsettable"):
        lines.append(
            f"- 政策：`不可评分抵消` · VETO={policy.get('veto_count', 0)} · "
            f"HIGH_REVIEW={policy.get('high_review_count', 0)}"
        )
        if policy.get("note"):
            lines.append(f"- 说明：{policy.get('note')}")
        lines.append("")
    if risks:
        for risk in risks:
            tier = risk.get("tier") or ""
            offset = "不可抵消" if risk.get("offsettable") is False else "可提示"
            tag = f"{tier or (risk.get('severity') or 'INFO')}/{offset}"
            lines.append(
                f"- [{tag}] {risk.get('risk_type')}: "
                f"{risk.get('evidence') or risk.get('trigger_metric') or ''}"
            )
    else:
        lines.append("- 暂无硬性风险触发")
    lines.append("")
    return lines


def _checklist_lines(result: dict[str, Any]) -> list[str]:
    cl = result.get("review_checklist") or {}
    items = cl.get("items") or []
    if not items:
        return []
    formal = "是" if cl.get("formal_conclusion_allowed") else "否"
    lines = [
        "## 10. 审核清单（C20）",
        "",
        f"- 正式结论允许：`{formal}`",
        f"- 回测资格：`{result.get('backtest_eligibility') or '—'}`",
        f"- 清单通过：`{cl.get('checklist_pass')}`",
    ]
    for it in items:
        flag = it.get("status") or "—"
        blk = " ·阻断" if it.get("blocking") and flag == "FAIL" else ""
        lines.append(
            f"- [{flag}] {it.get('title')}: {it.get('detail') or ''}{blk}".rstrip()
        )
    lines.append("")
    return lines


def _invalidation_monitor_lines(result: dict[str, Any]) -> list[str]:
    mon = result.get("invalidation_monitor") or {}
    if not mon:
        return ["- 重跑失效监控：未对比（可传 compare_run_id）"]
    status = mon.get("status") or "N/A"
    trig = mon.get("invalidation_triggers") or []
    line = f"- 重跑失效监控：`{status}`"
    if mon.get("before_run_id"):
        line += f" · vs `{mon.get('before_run_id')}`"
    if trig:
        line += " · 触发 " + ", ".join(str(t) for t in trig[:6])
    return [line, f"- 监控说明：{mon.get('note') or '仅提示复核'}"]


def _conclusion_lines(result: dict[str, Any]) -> list[str]:
    versions = result.get("versions") or {}
    stops = result.get("hard_stops") or []
    stop_line = (
        f"- 硬停止：{', '.join(stops)}"
        if stops
        else "- 硬停止：无"
    )
    return [
        "## 11. 结论与失效条件",
        "",
        "- 估值区间见上方悲观/中性/乐观情景；单一目标价不作为正式结论。",
        "- PROXY 模型仅供交叉参考，非正式结论。",
        "- 失效条件：利润调整无证据、关键数据缺失、参数未校准、披露日后数据被前视使用、过期缓存。",
        stop_line,
        *_invalidation_monitor_lines(result),
        f"- 计算/审核：`{result.get('compute_status') or result.get('status')}` / "
        f"`{result.get('review_status') or 'DRAFT'}`（自动运行不可 APPROVED）",
        "",
        "## 12. 审计",
        "",
        f"- run_id：`{result.get('run_id')}`",
        f"- 创建时间：`{result.get('created_at')}`",
        f"- 模型/参数：`{versions.get('model_version')}` / `{versions.get('parameter_version')}`",
        f"- 参数哈希：`{(versions.get('parameter_hash') or '—')[:16]}`",
        f"- 输入哈希：`{(versions.get('input_hash') or '—')[:16]}`",
        f"- git：`{(versions.get('git_commit') or '—')[:10]}`",
        f"- 快照只读：`{versions.get('snapshot_readonly') or result.get('immutable') or False}`",
        "- 输入快照：见 JSON 同名文件（历史 run 不可覆盖）",
        *_lineage_audit_lines(result),
        *_process_audit_lines(result),
        "",
    ]


def _lineage_audit_lines(result: dict[str, Any]) -> list[str]:
    lr = result.get("lineage_ref") or {}
    if not lr:
        return []
    fields = lr.get("fields") or {}
    lines = [
        f"- lineage_ref：`{lr.get('schema') or 'lineage_ref'}` "
        f"（input `{(lr.get('input_hash') or '—')[:12]}` / "
        f"param `{(lr.get('parameter_hash') or '—')[:12]}`）",
    ]
    for key in ("P4_normalized", "primary_model", "primary_equity", "publish_date"):
        item = fields.get(key) or {}
        if not item:
            continue
        lines.append(
            f"  - `{key}` ← `{item.get('path')}`"
            + (f" = `{item.get('value')}`" if item.get("value") is not None else "")
        )
    return lines


def _process_audit_lines(result: dict[str, Any]) -> list[str]:
    pc = result.get("process_checklist") or {}
    steps = pc.get("steps") or []
    if not steps:
        return []
    summary = pc.get("summary") or {}
    lines = [
        f"- 流程清单（C13-3）：PASS={summary.get('pass')} WARN={summary.get('warn')} "
        f"SKIP={summary.get('skip')} FAIL={summary.get('fail')}",
    ]
    lines.extend(
        f"  - Step{s.get('step')} [{s.get('status')}] "
        f"{s.get('title')}: {s.get('reason')}"
        for s in steps
        if s.get("status") in ("FAIL", "WARN", "SKIP")
    )
    return lines


def render_markdown(result: dict[str, Any]) -> str:
    vals = result.get("valuations") or {}
    if not result.get("executive_answers"):
        result = {**result, "executive_answers": build_executive_answers(result)}
    lines = _summary_lines(result)
    lines += _data_lines(result)
    lines += _profit_lines(result.get("profit") or {})
    lines += _forecast_lines(result.get("forecast") or {})
    lines += _pe_lines(vals.get("PE") or {})
    lines += _cycle_pe_lines(vals.get("CYCLE_PE") or {})
    lines += _cross_validation_lines(vals, result.get("cross_validation"))
    lines += _sensitivity_lines(result.get("sensitivity") or {})
    lines += _reverse_lines(result.get("reverse") or {})
    lines += _quality_lines(result.get("financial_quality") or {})
    lines += _risk_lines(
        result.get("risks") or [],
        result.get("risk_policy"),
    )
    lines += _checklist_lines(result)
    lines += _conclusion_lines(result)
    return "\n".join(lines)


def _sensitivity_lines(sens: dict[str, Any]) -> list[str]:
    lines = ["## 7.1 敏感性（PE × 利润）", ""]
    if not sens or sens.get("status") != "PASS":
        lines.extend(
            [f"- 不可用：{(sens or {}).get('reason') or sens.get('status') or '—'}", ""]
            if sens
            else ["- 未计算", ""]
        )
        return lines
    pe_labels = sens.get("pe_labels") or []
    header = "| 利润冲击 \\ PE冲击 | " + " | ".join(pe_labels) + " |"
    sep = "|" + "|".join(["---"] * (len(pe_labels) + 1)) + "|"
    lines.append(
        f"- 基准：PE=`{_fmt_num(sens.get('base_pe'))}` · "
        f"利润=`{_fmt_yi(sens.get('base_profit'))}` · "
        f"股权价值=`{_fmt_yi(sens.get('base_equity'))}`（来源 {sens.get('source')}）"
    )
    lines.append(f"- {sens.get('note') or ''}")
    lines.append("")
    lines.append(header)
    lines.append(sep)
    for row in sens.get("grid") or []:
        cells = " | ".join(_fmt_yi(v) for v in (row.get("values") or []))
        lines.append(f"| {row.get('label')} | {cells} |")
    lines.append("")
    return lines
