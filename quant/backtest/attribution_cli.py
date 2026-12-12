"""W3.6 CLI 入口 — Brinson-Fachler 业绩归因。

用法:
    python -m quant.backtest.attribution <run_id> [options]

示例:
    # 人可读表格（默认）
    python -m quant.backtest.attribution 20260912091550_c1ba6f

    # JSON 输出（管道到 jq 等）
    python -m quant.backtest.attribution <run_id> --output json

    # CSV 输出（每日明细）
    python -m quant.backtest.attribution <run_id> --output csv

    # 指定行业映射文件
    python -m quant.backtest.attribution <run_id> \\
        --sector-map ./sector_map.json

    # 多 run 批量归因
    python -m quant.backtest.attribution <run1> <run2> <run3> --output json
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path
from typing import Any, cast

from quant.backtest.attribution import AttributionEngine


def _build_parser() -> argparse.ArgumentParser:
    """构造 argparse。"""
    parser = argparse.ArgumentParser(
        prog="python -m quant.backtest.attribution",
        description="W3.6 Brinson-Fachler 业绩归因 CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "run_ids", nargs="+",
        help="回测 run_id（deploy/runs/ 下的文件名，不含 .json）"
    )
    parser.add_argument(
        "--output", "-o", choices=["text", "json", "csv"],
        default="text", help="输出格式（默认 text）",
    )
    parser.add_argument(
        "--sector-map", type=str, default=None,
        help="行业映射文件路径（JSON 格式：{code: sector_code}）",
    )
    parser.add_argument(
        "--benchmark", type=str, default="sh000001",
        help="基准代码（默认 sh000001 上证指数）",
    )
    parser.add_argument(
        "--runs-dir", type=str, default=None,
        help="deploy/runs 目录覆盖（用于测试 / 自定义路径）",
    )
    parser.add_argument(
        "--pretty", action="store_true",
        help="JSON 缩进输出（仅 --output json 生效）",
    )
    return parser


def _load_sector_map(path: str | None) -> dict[str, str] | None:
    """加载行业映射文件。"""
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"sector_map 不存在: {path}")
    with p.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise TypeError(f"sector_map 必须是 JSON 对象，got {type(data).__name__}")
    return data


def _resolve_runs_dir(runs_dir: str | None) -> Path:
    """定位 deploy/runs 目录。"""
    if runs_dir:
        return Path(runs_dir)
    # 默认：项目根/deploy/runs
    return Path(__file__).resolve().parents[2] / "deploy" / "runs"


def _load_run_json(runs_dir: Path, run_id: str) -> dict[str, Any]:
    """读取 run JSON（支持带或不带 .json 后缀）。"""
    rid = run_id
    rid = rid.removesuffix(".json")
    path = runs_dir / f"{rid}.json"
    if not path.exists():
        raise FileNotFoundError(f"run 不存在: {path}")
    with path.open(encoding="utf-8") as f:
        return cast(dict[str, Any], json.load(f))


def compute_one_run(
    run_id: str, *,
    sector_map: dict[str, str] | None = None,
    benchmark_code: str = "sh000001",
    runs_dir: Path | None = None,
) -> dict[str, Any]:
    """对单个 run 计算归因（CLI / API 共用）。

    Returns:
        {"run_id": str, "symbol": str, "attribution": dict}
        错误时 {"run_id": str, "error": str}

    Notes:
        W3.6 CLI 路径：直接调 AttributionEngine，避免 BacktestService 内部
        RUNS_D 硬编码冲突；sector_map 在 holdings_to_weights 时注入。
    """
    del benchmark_code
    target_dir = runs_dir or _resolve_runs_dir(None)
    rec_path = target_dir / f"{run_id}.json"
    if not rec_path.exists():
        return {"run_id": run_id, "error": "run_not_found", "path": str(rec_path)}

    try:
        with rec_path.open(encoding="utf-8") as f:
            rec = json.load(f)

        symbol = rec.get("symbol", "UNKNOWN")
        from quant.backtest.attribution import build_brinson_inputs_from_run

        inputs = build_brinson_inputs_from_run(rec, sector_map=sector_map)
        if inputs is None:
            return {"run_id": run_id, "error": "insufficient_nav",
                    "symbol": symbol}

        portfolio_weights, benchmark_weights, sector_returns_p, sector_returns_b = inputs
        result = AttributionEngine.compute_brinson(
            portfolio_weights=portfolio_weights,
            benchmark_weights=benchmark_weights,
            sector_returns_portfolio=sector_returns_p,
            sector_returns_benchmark=sector_returns_b,
        )
        return {
            "run_id": run_id,
            "symbol": symbol,
            "attribution": result.to_dict(),
        }
    except FileNotFoundError as exc:
        return {"run_id": run_id, "error": "run_not_found", "detail": str(exc)}
    except Exception as exc:
        return {"run_id": run_id, "error": "compute_failed", "detail": str(exc)}


# ── 内置 helpers（CLI 独立路径，避免 BacktestService 内部硬编码 RUNS_D）────

def _build_daily_weights(
    nav: list[dict[str, Any]], trades: list[dict[str, Any]],
    sector_map: dict[str, str] | None
) -> dict[str, dict[str, float]]:
    """从 trades 重建每日行业权重。"""
    weights_by_date: dict[str, dict[str, float]] = {}
    holdings: dict[str, float] = {}
    cash = float(nav[0]["value"]) if nav else 0
    if not nav:
        return weights_by_date
    nav_by_date: dict[str, dict[str, Any]] = {n["date"]: n for n in nav}

    for t in trades:
        date = t.get("date")
        if date not in nav_by_date:
            continue
        code = t.get("code") or "UNKNOWN"
        shares_delta = t.get("shares", 0)
        if t.get("side") == "buy":
            holdings[code] = holdings.get(code, 0) + shares_delta
            cash -= t.get("price", 0) * shares_delta + t.get("fee", 0)
        elif t.get("side") == "sell":
            holdings[code] = holdings.get(code, 0) - shares_delta
            cash += t.get("price", 0) * shares_delta - t.get("fee", 0)

        total_value = nav_by_date[date]["value"]
        if total_value <= 0:
            continue
        sector = (sector_map or {}).get(code, code) or "UNKNOWN"
        w: dict[str, float] = {}
        w[sector] = 1.0 - max(0, cash / total_value)
        w["CASH"] = max(0.0, cash / total_value)
        weights_by_date[date] = w

    if weights_by_date:
        last_w = next(iter(weights_by_date.values()))
        for n in nav:
            date = n.get("date")
            if isinstance(date, str) and date not in weights_by_date:
                weights_by_date[date] = last_w
    return weights_by_date


def _build_daily_returns(
    weights: dict[str, dict[str, float]], nav: list[dict[str, Any]]
) -> dict[str, dict[str, float]]:
    """组合日收益 = nav 当日相对收益。"""
    nav_by_date: dict[str, dict[str, Any]] = {n["date"]: n for n in nav}
    out: dict[str, dict[str, float]] = {}
    sorted_dates: list[str] = sorted(weights.keys())
    prev_value: float | None = None
    for d in sorted_dates:
        n = nav_by_date.get(d)
        if n is None:
            continue
        v = n["value"]
        r = 0.0 if prev_value is None or prev_value == 0 else (v / prev_value - 1)
        prev_value = v
        out[d] = dict.fromkeys(weights[d], r)
    return out


def _daily_return(nav: list[dict[str, Any]], i: int) -> float:
    if i == 0:
        return 0.0
    v0 = nav[i - 1]["value"]
    v1 = nav[i]["value"]
    return 0.0 if v0 == 0 else (v1 / v0 - 1)


# ── 格式化输出 ────────────────────────────────────────────────────────────

def _fmt_pct(x: float, width: int = 8) -> str:
    return f"{x * 100:>{width}.2f}%"


def _fmt_num(x: float, width: int = 10) -> str:
    return f"{x:>{width}.4f}"


def format_text(result: dict[str, Any]) -> str:
    """人可读表格输出。"""
    if "error" in result:
        return f"[ERROR] {result['run_id']}: {result['error']} ({result.get('detail', '')})"

    attr = result.get("attribution", {})
    cum = attr.get("cumulative", {})
    sym = result.get("symbol", "?")

    lines = []
    lines.append("=" * 70)
    lines.append(f"Run: {result['run_id']}   Symbol: {sym}")
    lines.append(f"Period: {attr.get('start_date', '?')} → {attr.get('end_date', '?')}")
    lines.append("=" * 70)
    lines.append("")
    lines.append("─── Cumulative Brinson-Fachler ───")
    lines.append(f"  Allocation   : {_fmt_pct(cum.get('allocation', 0))}")
    lines.append(f"  Selection    : {_fmt_pct(cum.get('selection', 0))}")
    lines.append(f"  Interaction  : {_fmt_pct(cum.get('interaction', 0))}")
    lines.append("  ─────────────────────────────")
    lines.append(f"  Active       : {_fmt_pct(cum.get('active', 0))}")
    lines.append("")
    lines.append("─── Cumulative Returns ───")
    lines.append(f"  Portfolio    : {_fmt_pct(cum.get('portfolio_return', 0))}")
    lines.append(f"  Benchmark    : {_fmt_pct(cum.get('benchmark_return', 0))}")
    lines.append("")
    lines.append("─── Risk Metrics (Annualized) ───")
    lines.append(f"  Info Ratio   : {_fmt_num(attr.get('info_ratio', 0), 8)}")
    lines.append(f"  Tracking Err : {_fmt_pct(attr.get('tracking_error', 0))}")

    # 行业明细
    sec = attr.get("sector_summary", {})
    if sec:
        lines.append("")
        lines.append("─── Sector Summary ───")
        lines.append(f"  {'Sector':<14}{'Alloc':>9}{'Select':>9}{'Inter':>9}{'Total':>9}{'AvgW':>9}")
        for s, v in sorted(sec.items(), key=lambda kv: -abs(kv[1].get("total", 0))):
            lines.append(
                f"  {s:<14}"
                f"{v.get('allocation', 0) * 100:>8.2f}%"
                f"{v.get('selection', 0) * 100:>8.2f}%"
                f"{v.get('interaction', 0) * 100:>8.2f}%"
                f"{v.get('total', 0) * 100:>8.2f}%"
                f"{v.get('avg_weight', 0) * 100:>8.2f}%"
            )

    lines.append("")
    lines.append("=" * 70)
    return "\n".join(lines)


def format_json(result: dict[str, Any], *, pretty: bool = False) -> str:
    """JSON 输出。"""
    indent = 2 if pretty else None
    if "error" in result:
        return json.dumps(result, ensure_ascii=False, indent=indent)
    return json.dumps(result, ensure_ascii=False, indent=indent)


def format_csv(result: dict[str, Any]) -> str:
    """CSV 输出（每日明细）。"""
    buf = io.StringIO()
    if "error" in result:
        buf.write(f"# error: {result['error']}\n")
        return buf.getvalue()

    attr = result.get("attribution", {})
    per_day = attr.get("per_day", [])
    writer = csv.writer(buf)
    writer.writerow([
        "run_id", "symbol", "date",
        "portfolio_return", "benchmark_return", "active_return",
        "allocation", "selection", "interaction",
    ])
    sym = result.get("symbol", "")
    for d in per_day:
        writer.writerow([
            result["run_id"], sym, d.get("date", ""),
            d.get("portfolio_return", 0),
            d.get("benchmark_return", 0),
            d.get("active_return", 0),
            d.get("allocation", 0),
            d.get("selection", 0),
            d.get("interaction", 0),
        ])
    return buf.getvalue()


# ── 入口 ──────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    # 加载行业映射
    try:
        sector_map = _load_sector_map(args.sector_map)
    except (FileNotFoundError, TypeError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    runs_dir = Path(args.runs_dir) if args.runs_dir else _resolve_runs_dir(None)

    results = []
    for rid in args.run_ids:
        r = compute_one_run(
            run_id=rid,
            sector_map=sector_map,
            benchmark_code=args.benchmark,
            runs_dir=runs_dir,
        )
        results.append(r)

    # 输出
    if args.output == "json":
        # 多 run：数组；单 run：直接对象
        if len(results) == 1:
            print(format_json(results[0], pretty=args.pretty))
        else:
            print(format_json({"results": results}, pretty=args.pretty))
    elif args.output == "csv":
        for r in results:
            sys.stdout.write(format_csv(r))
            sys.stdout.write("\n")
    else:  # text
        for i, r in enumerate(results):
            if i > 0:
                print()
            print(format_text(r))

    # 错误统计
    errors = sum(1 for r in results if "error" in r)
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
