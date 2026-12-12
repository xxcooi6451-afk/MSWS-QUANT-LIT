"""Backtest-run adapters and plain backtest report renderers."""
from __future__ import annotations

from typing import Any

from quant.backtest.report_common import _safe_text
from quant.backtest.report_html import generate_html


def _build_portfolio_weights_from_run(run: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Build date-indexed portfolio weights from a multi-symbol run."""
    positions = run.get("positions", {})
    prices = run.get("prices", {})
    weights: dict[str, dict[str, float]] = {}
    for date, day_positions in positions.items():
        day_prices = prices.get(date, {})
        total = sum(
            day_positions.get(code, 0) * day_prices.get(code, 0)
            for code in day_positions
        )
        if total > 0:
            weights[date] = {
                code: (
                    day_positions.get(code, 0) * day_prices.get(code, 0) / total
                )
                for code in day_positions
            }
        else:
            weights[date] = dict.fromkeys(day_positions, 0.0)
    return weights


def _build_benchmark_weights_from_run(run: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Return benchmark weights and portfolio/benchmark sector returns."""
    return (
        run.get("benchmark_weights", {}),
        run.get("sector_returns_benchmark", {}),
        run.get("sector_returns_portfolio", {}),
    )


def _build_single_symbol_report(run: dict[str, Any], sym: str) -> dict[str, Any]:
    """Build a simplified attribution result for a single-symbol run."""
    del sym
    metrics = run.get("metrics", {})
    portfolio_return = metrics.get("total_return", 0) / 100.0
    benchmark_return = metrics.get("benchmark_return", 0) / 100.0
    active = portfolio_return - benchmark_return

    return {
        "start_date": run.get("start", "?"),
        "end_date": run.get("end", "?"),
        "cumulative": {
            "allocation": 0.0,
            "selection": active,
            "interaction": 0.0,
            "active": active,
            "portfolio_return": portfolio_return,
            "benchmark_return": benchmark_return,
        },
        "info_ratio": metrics.get("info_ratio", 0.0),
        "tracking_error": metrics.get("tracking_error", 0.0),
        "sector_summary": {},
        "per_day": [],
    }


def generate_backtest_html(run: dict[str, Any], *, max_trades: int = 200) -> str:
    """Render a plain backtest run record as an HTML report."""
    del max_trades
    run = run or {}
    symbol = str(run.get("symbol", "?"))
    result = _build_single_symbol_report(run, symbol)
    referee = _referee_payload(run)
    if referee is not None:
        result["referee"] = referee
    return generate_html(
        result,
        symbol=symbol,
        run_id=str(run.get("id", "?")),
        strategy=str(run.get("strategy", "?")),
    )


def _backtest_header(run: dict[str, Any]) -> list[str]:
    return [
        f"# 回测报告 {_safe_text(str(run.get('id', '?')), 80)}",
        "",
        f"- 标的：{_safe_text(str(run.get('symbol', '?')), 80)}",
        f"- 策略：{_safe_text(str(run.get('strategy', '?')), 80)}",
        f"- 区间：{_safe_text(str(run.get('start', '?')), 20)} "
        f"~ {_safe_text(str(run.get('end', '?')), 20)}",
        f"- 引擎：{_safe_text(str(run.get('engine_version', '?')), 40)}",
        f"- 生成于：{_safe_text(str(run.get('created', '?')), 40)}",
    ]


def _backtest_trading_rules(run: dict[str, Any]) -> list[str]:
    """Disclose the effective A-share rules (plan 3.5 finding F3)."""
    from quant.backtest.trading_rules import (
        collect_trading_rules,
        render_trading_rules,
        rules_hash,
    )

    rules = run.get("trading_rules")
    if not isinstance(rules, dict):
        rules = collect_trading_rules(run)
    lines = render_trading_rules(rules)
    lines.append(
        f"- 规则指纹：`{_safe_text(run.get('trading_rules_hash') or rules_hash(rules), 64)}`"
    )
    return lines


def _backtest_data_provenance(run: dict[str, Any]) -> list[str]:
    """Disclose where the data came from (plan 3.5 finding F2)."""
    from quant.backtest.data_provenance import render_data_provenance

    provenance = run.get("data_provenance")
    if not isinstance(provenance, dict) or not provenance:
        return [
            "",
            "## 数据来源",
            "",
            "- 未记录数据来源（旧 run）：无法追溯 provider / 抓取时间 / 数据指纹。",
        ]
    return render_data_provenance(provenance)


def _backtest_metrics(run: dict[str, Any]) -> list[str]:
    metrics = run.get("metrics") or {}
    rows: list[tuple[str, Any]] = [
        ("总收益(%)", metrics.get("total_return")),
        ("年化收益(%)", metrics.get("annual_return")),
        ("最大回撤(%)", metrics.get("max_drawdown")),
        ("夏普", metrics.get("sharpe")),
        ("胜率(%)", metrics.get("win_rate")),
        ("交易天数", metrics.get("days")),
        ("期末净值", metrics.get("final_value")),
        ("基准收益(%)", metrics.get("benchmark_return")),
    ]
    lines = ["", "## 指标", "", "| 指标 | 值 |", "|---|---|"]
    lines.extend(
        f"| {label} | {'-' if value is None else value} |"
        for label, value in rows
    )
    return lines


def _backtest_nav(run: dict[str, Any]) -> list[str]:
    nav = run.get("nav") or []
    lines = ["", "## 净值", ""]
    if not nav:
        lines.append("（无净值数据）")
        return lines

    first, last = nav[0], nav[-1]
    peak = max(nav, key=lambda item: item.get("value", 0.0))
    trough = min(nav, key=lambda item: item.get("value", 0.0))
    lines.extend([
        f"- 期初：{first.get('date', '?')} = {first.get('value', '?')}",
        f"- 期末：{last.get('date', '?')} = {last.get('value', '?')}",
        f"- 区间最高：{peak.get('date', '?')} = {peak.get('value', '?')}",
        f"- 区间最低：{trough.get('date', '?')} = {trough.get('value', '?')}",
        f"- 数据点数：{len(nav)}",
    ])
    return lines


def _backtest_trades(run: dict[str, Any], max_trades: int) -> list[str]:
    trades = run.get("trades") or []
    lines = ["", "## 交易", ""]
    if not trades:
        lines.append("（无交易记录）")
        return lines

    lines.extend(["| 日期 | 方向 | 价格 | 数量 | 费用 |", "|---|---|---|---|---|"])
    lines.extend(
        (
            f"| {trade.get('date', '?')} | {trade.get('side', '?')} "
            f"| {trade.get('price', '?')} | {trade.get('shares', '?')} "
            f"| {trade.get('fee', '?')} |"
        )
        for trade in trades[:max_trades]
    )
    if len(trades) > max_trades:
        lines.append(f"\n（共 {len(trades)} 笔，仅列前 {max_trades} 笔）")
    return lines


def _referee_payload(run: dict[str, Any]) -> dict[str, Any] | None:
    """Normalise the run's UMP fields for reports; ``None`` when absent."""
    impact = run.get("ump_impact") or {}
    blocked = [dict(row) for row in (run.get("ump_rejected") or [])]
    model = dict(run.get("ump_model") or {})
    enabled = bool(run.get("ump_enabled"))
    if not enabled and not impact and not blocked and not model:
        return None
    return {
        "enabled": enabled,
        "blocked": blocked,
        "model": model,
        "model_line": _referee_model_line(model) if model else "",
        "with": dict(impact.get("with") or {}),
        "without": dict(impact.get("without") or {}),
        "has_impact": bool(impact.get("with") and impact.get("without")),
    }


def _referee_model_line(model: dict[str, Any]) -> str:
    """Model identity line (plain text shared by the Markdown and HTML renders)."""
    path = _safe_text(model.get("path") or "?", 160)
    if not model.get("registered"):
        return f"模型：{path} · 未登记（没有上线凭据，训练切分与样本外效果无法追溯）"
    digest = str(model.get("digest") or "")[:12]
    verdict = "已认证" if model.get("proven") else "未认证"
    return (
        f"模型：{_safe_text(model.get('name') or '?', 64)}"
        f"（{_safe_text(model.get('kind') or '?', 16)}"
        f"·{_safe_text(model.get('mode') or '?', 16)}） · {verdict}"
        f" · 训练 {model.get('train_size', 0)} / 测试 {model.get('test_size', 0)}"
        f" · 样本外 pnl_delta {_fmt_signed(model.get('pnl_delta'))}"
        f" / 拦截精确率 {_fmt_optional(model.get('block_precision'))}"
        f" · 指纹 {digest}"
    )


def _fmt_signed(value: float | None) -> str:
    return "—" if value is None else f"{float(value):+.2f}"


def _backtest_referee(run: dict[str, Any]) -> list[str]:
    """Render the UMP referee section (before/after + what got blocked)."""
    payload = _referee_payload(run)
    lines = ["", "## 裁判（UMP）", ""]
    if payload is None:
        lines.append("- 未启用（本次回测未挂裁判）")
        return lines

    blocked = payload["blocked"]
    if payload["enabled"]:
        lines.append(f"- 状态：**已启用**，拦截 {len(blocked)} 笔买入信号")
    else:
        lines.append(f"- 状态：未启用（记录里有 {len(blocked)} 条裁判拦截）")
    if payload["model_line"]:
        lines.append(f"- {payload['model_line']}")

    if payload["has_impact"]:
        without, with_ = payload["without"], payload["with"]
        lines.extend(["", "| 口径 | 不挂裁判 | 挂裁判 | 变化 |", "|---|---|---|---|"])
        for label, key in (("总收益(%)", "total_return"), ("夏普", "sharpe"),
                           ("最大回撤(%)", "max_drawdown")):
            before, after = without.get(key), with_.get(key)
            delta = (None if before is None or after is None
                     else float(after) - float(before))
            lines.append(f"| {label} | {_fmt_optional(before)} "
                         f"| {_fmt_optional(after)} | {_fmt_signed(delta)} |")
        lines.extend(["", "对照口径：同一份行情、同一组目标持仓，仅去掉裁判插件重跑一遍。"])

    if blocked:
        lines.extend(["", "| 日期 | 标的 | 原因 |", "|---|---|---|"])
        lines.extend(
            (
                f"| {_safe_text(row.get('date', '?'), 32)} "
                f"| {_safe_text(row.get('security_id', '?'), 32)} "
                f"| {_safe_text(row.get('reason', ''), 120)} |"
            )
            for row in blocked[:20]
        )
        if len(blocked) > 20:
            lines.append(f"\n（共 {len(blocked)} 笔，仅列前 20 笔）")
    return lines


def _bars_for_tca(market_bars: Any) -> tuple[bool, list[Any] | None]:
    """Return ``(has_usable_bars, bars_arg)`` for one symbol's bar series."""
    has_bars = (
        isinstance(market_bars, list)
        and bool(market_bars)
        and isinstance(market_bars[0], dict)
        and "close" in market_bars[0]
    )
    return has_bars, (market_bars if isinstance(market_bars, list) else None)


def _tca_row(symbol: str, side: str, items: list[dict[str, Any]], bars_by_symbol: dict[str, Any]) -> tuple[Any, str] | None:
    """Analyse one (symbol, side) trade group into ``(result, markdown row)``."""
    from quant.execution.tca import analyze_execution

    fills = [
        {"price": float(item["price"]), "quantity": float(item.get("shares", 0))}
        for item in items
        if item.get("price") is not None and float(item.get("shares", 0) or 0) > 0
    ]
    if not fills:
        return None
    filled = sum(fill["quantity"] for fill in fills)
    commission = sum(float(item.get("fee", 0.0) or 0.0) for item in items)
    market_bars = bars_by_symbol.get(symbol)
    has_bars, bars_arg = _bars_for_tca(market_bars)
    try:
        arrival_price: float
        if has_bars and isinstance(market_bars, list) and market_bars:
            arrival_price = float(market_bars[0]["close"])
        else:
            arrival_price = float(fills[0]["price"])
        result = analyze_execution(
            fills,
            side=side,
            target_quantity=filled,
            arrival_price=arrival_price,
            market_bars=bars_arg,
            commission=commission,
            symbol=symbol,
        )
    except (TypeError, ValueError):
        return None
    safe_symbol = _safe_text(symbol)
    safe_side = _safe_text(side)
    row = (
        f"| {safe_symbol} | {safe_side} | {result.filled_quantity:.0f} "
        f"| {result.avg_exec_price:.4f} "
        f"| {result.implementation_shortfall_bps:.2f} "
        f"| {_fmt_optional(result.vwap_slippage_bps)} "
        f"| {_fmt_optional(result.twap_slippage_bps)} |"
    )
    return result, row


def _backtest_tca(run: dict[str, Any]) -> list[str]:
    """Aggregate trades per symbol/side into an IS / VWAP / TWAP section.

    Run records do not carry the original *target* quantity, so the TCA here
    covers executed cost + commission only (fill rate is 1 by construction and
    opportunity cost is unavailable); that limitation is stated in the report.
    """
    trades = run.get("trades") or []
    if not trades:
        return []

    from quant.execution.tca import aggregate_tca

    bars_by_symbol = run.get("bars") or {}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for trade in trades:
        symbol = str(
            trade.get("code") or trade.get("symbol") or run.get("symbol") or "?"
        )
        side = str(trade.get("side") or "buy").lower()
        grouped.setdefault((symbol, side), []).append(trade)

    results = []
    rows: list[str] = []
    for (symbol, side), items in grouped.items():
        built = _tca_row(symbol, side, items, bars_by_symbol)
        if built is None:
            continue
        results.append(built[0])
        rows.append(built[1])

    if not results:
        return []

    summary = aggregate_tca(results)
    lines = [
        "",
        "## TCA（交易成本分析）",
        "",
        "| 标的 | 方向 | 成交量 | 成交均价 | IS(bps) | VWAP滑点(bps) | TWAP滑点(bps) |",
        "|---|---|---|---|---|---|---|",
    ]
    lines.extend(rows)
    lines += [
        "",
        f"- 名义加权 IS：**{summary['implementation_shortfall_bps']:.2f} bps**"
        f"（{summary['count']} 组执行，佣金合计 {summary['total_commission']:.2f}）",
        "- 口径说明：run 记录不含目标量，机会成本不可得，fill rate 恒为 1；"
        "到达价优先取首个 bar 的收盘价，缺失时以首笔成交价作为到达价代理。",
    ]
    return lines


def _fmt_optional(value: float | None) -> str:
    return "—" if value is None else f"{float(value):.2f}"


def _backtest_known_biases() -> list[str]:
    return [
        "",
        "---",
        "",
        "## ⚠️ 已知偏差与局限",
        "",
        "- **清算风险**：末日信号若因数据尽头无法成交，会记为 cancelled（reason=end_of_data），不计入成交；实际交易中可能面临强平或隔夜风险。",
        "- **T+1 限制**：引擎默认 enforce_t1=False（当日买入可卖）；生产若启用 T+1，会导致当日回转受限，收益偏高。",
        "- **滑点模型**：默认 fixed 固定滑点（次开 0.1%）；未启用动态冲击模型（sqrt_impact + 波动率溢价），大单成交成本被低估。",
        "- **除权除息**：复权因子仅作前复权价格序列；分红再投资、配股缴款、拆分对持仓的现金流影响未建模（CorporateAction enabled=False）。",
        "- **价格限制**：涨跌停板（PriceLimitPolicy）默认启用（涨停买不进 / 跌停卖不出，宽度按板块自适应：主板 10% / 科创创业 20% / 北交所 30%）；仅在显式关闭或未提供标的代码时不建模，此时回测可能在涨停买不到、跌停卖不出的价格成交，收益被高估。",
    ]


def generate_backtest_markdown(run: dict[str, Any], *, max_trades: int = 200) -> str:
    """Render a deploy-runs record as a plain backtest Markdown report."""
    run = run or {}
    lines = _backtest_header(run)
    lines.extend(_backtest_trading_rules(run))
    lines.extend(_backtest_data_provenance(run))
    lines.extend(_backtest_metrics(run))
    lines.extend(_backtest_nav(run))
    lines.extend(_backtest_trades(run, max_trades))
    lines.extend(_backtest_referee(run))
    lines.extend(_backtest_tca(run))
    lines.extend(_backtest_known_biases())
    return "\n".join(lines) + "\n"
