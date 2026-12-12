"""汇总多日 StockDB / 东财对账报告，输出 JSON 和 Markdown。"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from quant.analysis.stockdb_fund_flow import (  # noqa: E402
    summarize_reconcile_reports,
    write_json_atomic,
)

_PATTERN = re.compile(r"stockdb_em_reconcile_(\d{8})\.json$")


def _percent(value: Any) -> str:
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return "-"


def _number(value: Any) -> str:
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "-"


def _markdown(summary: dict[str, Any]) -> str:
    window = summary["window"]
    lines = [
        "# StockDB 主线题材资金多日评估",
        "",
        f"- 窗口：{window['start']} 至 {window['end']}，共 {summary['days']} 个交易日",
        f"- 单日门禁：{summary['gate_passed_days']}/{summary['days']} 通过",
        "- 数据质量研究门禁（至少 5 日）："
        + ("通过" if summary["five_day_research_gate_passed"] else "未通过"),
        "- 评分接入：禁止；数据质量门禁不代表增量有效",
        "",
        "| 日期 | 股票数 | 股票覆盖 | 有效概念 | TDX名称匹配 | 概念覆盖 "
        "| 符号一致 | Pearson | 金额比中位数 | 门禁 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    lines.extend([
        (
            f"| {row['trade_date']} | {row['normalized_stocks']} "
            f"| {_percent(row['stock_coverage_rate'])} | {row['eligible_count']} "
            f"| {_percent(row['tdx_name_match_rate'])} "
            f"| {_percent(row['mean_coverage_rate'])} "
            f"| {_percent(row['sign_agree_rate'])} | {_number(row['pearson'])} "
            f"| {_number(row['median_magnitude_ratio'])} "
            f"| {'通过' if row['gate_passed'] else '未通过'} |"
        )
        for row in summary["day_rows"]
    ])
    lines.extend([
        "",
        "## 窗口统计",
        "",
        "| 指标 | 最小 | 均值 | 最大 |",
        "| --- | ---: | ---: | ---: |",
    ])
    labels = {
        "stock_coverage_rate": "股票覆盖率",
        "eligible_count": "有效概念数",
        "tdx_name_match_rate": "TDX名称匹配率",
        "mean_coverage_rate": "概念成分覆盖率",
        "sign_agree_rate": "资金符号一致率",
        "pearson": "Pearson",
        "median_magnitude_ratio": "金额比中位数",
    }
    percent_fields = {
        "stock_coverage_rate", "tdx_name_match_rate", "mean_coverage_rate",
        "sign_agree_rate",
    }
    for field, label in labels.items():
        values = summary["metrics"][field]
        formatter = _percent if field in percent_fields else _number
        lines.append(
            f"| {label} | {formatter(values['min'])} "
            f"| {formatter(values['mean'])} | {formatter(values['max'])} |"
        )
    lines.extend([
        "",
        "## 结论边界",
        "",
        "数据质量门禁通过只说明 StockDB 本地资金与东财方向具有稳定一致性，"
        "可以进入主线题材研究。",
        "它并不证明资金因子能提高收益，也不允许直接修改现有排名。",
        "个股资金口径差异数合计："
        + str(summary["main_not_equal_xl_plus_l_total"]) + "。",
        "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default=str(_REPO / "outputs" / "theme_fund" / "full"))
    args = parser.parse_args(argv)
    directory = Path(args.dir)
    files = [
        path for path in directory.glob("stockdb_em_reconcile_*.json")
        if _PATTERN.match(path.name)
    ]
    if not files:
        print(json.dumps(
            {"ok": False, "error": f"no reports in {directory}"},
            ensure_ascii=False,
        ))
        return 1
    try:
        reports = [json.loads(path.read_text(encoding="utf-8")) for path in files]
        summary = summarize_reconcile_reports(reports)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1
    json_path = write_json_atomic(
        directory / "stockdb_em_reconcile_summary.json", summary
    )
    markdown_path = directory / "stockdb_em_reconcile_summary.md"
    temporary = markdown_path.with_suffix(".md.tmp")
    temporary.write_text(_markdown(summary), encoding="utf-8", newline="\n")
    temporary.replace(markdown_path)
    print(json.dumps({
        "ok": True,
        "window": summary["window"],
        "days": summary["days"],
        "gate_passed_days": summary["gate_passed_days"],
        "five_day_research_gate_passed": summary["five_day_research_gate_passed"],
        "production_integration_allowed": False,
        "outputs": {"json": str(json_path), "markdown": str(markdown_path)},
    }, ensure_ascii=False, indent=2))
    return 0 if summary["five_day_research_gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
