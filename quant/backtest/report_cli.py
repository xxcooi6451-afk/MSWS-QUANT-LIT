"""Command-line entrypoint for generating attribution reports."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from quant.backtest.report_backtest import (
    _build_benchmark_weights_from_run,
    _build_portfolio_weights_from_run,
    _build_single_symbol_report,
)
from quant.backtest.report_common import _safe_path
from quant.backtest.report_markdown import generate_markdown
from quant.backtest.report_pdf import generate_pdf


def _validate_run_id(rid: str) -> str:
    """Validate the CLI run id and strip an optional .json suffix."""
    rid = rid.removesuffix(".json")
    if not re.match(r"^\d{14}_[0-9a-f]{6}$", rid):
        raise ValueError(
            f"run_id 格式非法：{rid!r}（期望 YYYYMMDDhhmmss_<6hex>）"
        )
    return rid


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成 Brinson 归因报告")
    parser.add_argument("run_id", help="回测 run_id（YYYYMMDDhhmmss_<6hex>）")
    parser.add_argument("--output", "-o", default="report.md",
                        help="输出文件路径（.md / .pdf）")
    parser.add_argument("--symbol", default="?", help="标的代码")
    parser.add_argument("--strategy", default="?", help="策略名称")
    parser.add_argument("--include-daily", action="store_true",
                        help="Markdown 包含每日明细")
    parser.add_argument("--no-chart", action="store_true",
                        help="禁用图表生成（matplotlib 未安装时自动回退）")
    return parser.parse_args(argv)


def _load_run(rid: str) -> tuple[dict[str, Any] | None, int]:
    runs_dir = Path(__file__).resolve().parents[2] / "deploy" / "runs"
    run_path = (runs_dir / f"{rid}.json").resolve()
    try:
        run_path.relative_to(runs_dir.resolve())
    except ValueError:
        print(f"[ERROR] 路径穿越检测：{rid!r}", file=sys.stderr)
        return None, 2

    if not run_path.exists():
        print(f"[ERROR] run 不存在: {run_path}", file=sys.stderr)
        return None, 1

    with run_path.open(encoding="utf-8") as handle:
        return json.load(handle), 0


def _build_result(run: dict[str, Any], symbol: str) -> dict[str, Any]:
    is_multi_symbol = (
        "positions" in run
        or "holdings" in run
        or "sector_returns" in run
    )
    if not is_multi_symbol:
        print(
            f"[INFO] 单标的回测（{symbol}），Brinson 归因不适用（无 sector 维度）。"
            "生成基础报告。",
            file=sys.stderr,
        )
        return _build_single_symbol_report(run, symbol)

    from quant.backtest.attribution import AttributionEngine, AttributionResult

    portfolio_weights = _build_portfolio_weights_from_run(run)
    benchmark_weights, benchmark_returns, portfolio_returns = (
        _build_benchmark_weights_from_run(run)
    )
    result = AttributionEngine().compute_brinson(
        portfolio_weights=portfolio_weights,
        benchmark_weights=benchmark_weights,
        sector_returns_portfolio=portfolio_returns,
        sector_returns_benchmark=benchmark_returns,
    )
    if hasattr(result, "to_dict"):
        return result.to_dict()
    if isinstance(result, AttributionResult):
        return result.to_dict()
    return dict(result)


def _write_pdf(result: dict[str, Any], out_path: Path, symbol: str, rid: str,
               strategy: str, enable_chart: bool) -> int:
    try:
        pdf = generate_pdf(
            result,
            symbol=symbol,
            run_id=rid,
            strategy=strategy,
            enable_chart=enable_chart,
        )
        out_path.write_bytes(pdf)
    except ImportError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        import traceback

        print(f"[ERROR] PDF 生成失败: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 3
    else:
        print(f"[OK] PDF 已生成: {out_path}")
        return 0


def _write_markdown(result: dict[str, Any], out_path: Path, symbol: str, rid: str,
                    strategy: str, include_daily: bool,
                    enable_chart: bool) -> int:
    try:
        markdown = generate_markdown(
            result,
            symbol=symbol,
            run_id=rid,
            strategy=strategy,
            include_daily=include_daily,
            enable_chart=enable_chart,
        )
        out_path.write_text(markdown, encoding="utf-8")
    except Exception as exc:
        import traceback

        print(f"[ERROR] Markdown 生成失败: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 3
    else:
        print(f"[OK] Markdown 已生成: {out_path}")
        return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        rid = _validate_run_id(args.run_id)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    try:
        out_path = _safe_path(args.output)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    run, status = _load_run(rid)
    if run is None:
        return status

    symbol = args.symbol if args.symbol != "?" else run.get("symbol", "?")
    try:
        result = _build_result(run, symbol)
    except Exception as exc:
        import traceback

        print(f"[ERROR] 归因计算失败: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1

    enable_chart = not args.no_chart
    if out_path.suffix.lower() == ".pdf":
        return _write_pdf(
            result, out_path, symbol, rid, args.strategy, enable_chart
        )
    return _write_markdown(
        result,
        out_path,
        symbol,
        rid,
        args.strategy,
        args.include_daily,
        enable_chart,
    )
