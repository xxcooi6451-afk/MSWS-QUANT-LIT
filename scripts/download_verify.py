"""scripts/download_verify.py

本地数据下载 + 无偏差核验命令行入口（日线 / 分钟线 + 抽样交叉抽查）。

用法示例：
  python scripts/download_verify.py sh600519 20260101 20260630
  python scripts/download_verify.py 000001.SZ 20260101 20260630 --snapshot-root data/snapshots
  python scripts/download_verify.py sh600519 20260101 20260110 --period 15m \
      --crosscheck-size 2 --crosscheck-tolerance 0.01

退出码：0 = 下载并核验通过；1 = 无数据 / 交易日缺失 / 抽查偏差（存在偏差）；
        2 = 参数错误/异常。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quant.data.bars import validate_granularity  # noqa: E402
from quant.data.local_download import (  # noqa: E402
    DEFAULT_DOWNLOAD_CONFIG,
    download_and_verify,
)


def _fmt_date(s: str) -> str:
    s = s.replace("-", "")
    if len(s) != 8:
        raise argparse.ArgumentTypeError(f"无效日期: {s}（应为 YYYYMMDD 或 YYYY-MM-DD）")
    return f"{s[:4]}-{s[4:6]}-{s[6:]}"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="download_verify",
        description="RDS/多源取数 → 本地快照 → 无偏差核验（日线/分钟线）",
    )
    p.add_argument("code", help="股票代码，如 sh600519 或 000001.SZ")
    p.add_argument("start", type=_fmt_date, help="起始日 YYYYMMDD")
    p.add_argument("end", type=_fmt_date, help="结束日 YYYYMMDD")
    p.add_argument("--period", default=DEFAULT_DOWNLOAD_CONFIG.period,
                   help="粒度 1d/5m/15m/30m/60m，默认 1d")
    p.add_argument("--adjust", default=DEFAULT_DOWNLOAD_CONFIG.adjust,
                   help="复权，默认 qfq")
    p.add_argument("--snapshot-id", default=None, help="快照 ID（自动生成）")
    p.add_argument("--snapshot-root", default=None, help="快照根目录")
    p.add_argument("--force", action="store_true",
                   default=DEFAULT_DOWNLOAD_CONFIG.force, help="覆盖已存在快照")
    p.add_argument("--drop-auction-bar", action=argparse.BooleanOptionalAction,
                   default=DEFAULT_DOWNLOAD_CONFIG.drop_auction_bar,
                   help="分钟线下丢弃每交易日 09:30 集合竞价扁 bar（对齐 16 bar/日）；"
                        "--no-drop-auction-bar 保留原始 17 bar")
    p.add_argument("--crosscheck-size", type=int,
                   default=DEFAULT_DOWNLOAD_CONFIG.crosscheck_size,
                   help="交叉抽查抽样交易日数；0 关闭抽查（默认 3）")
    p.add_argument("--crosscheck-tolerance", type=float,
                   default=DEFAULT_DOWNLOAD_CONFIG.crosscheck_tolerance,
                   help="OHLC 相对偏差容差（默认 0.01）")
    p.add_argument("--crosscheck-max-missing-days", type=int,
                   default=DEFAULT_DOWNLOAD_CONFIG.crosscheck_max_missing,
                   help="抽样日整日备用源取数失败的容忍天数；默认 1（数值偏差不受此豁免）")
    p.add_argument("--json", action="store_true", help="以 JSON 全量输出报告")
    return p


def _validate_args(args: argparse.Namespace) -> None:
    args.period = validate_granularity(args.period)
    if args.crosscheck_size < 0:
        raise ValueError("--crosscheck-size 不能为负")
    if args.crosscheck_max_missing_days < 0:
        raise ValueError("--crosscheck-max-missing-days 不能为负")
    if not 0 <= args.crosscheck_tolerance <= 1:
        raise ValueError("--crosscheck-tolerance 应在 [0, 1] 内")


def _download_report(args: argparse.Namespace) -> dict[str, Any] | None:
    try:
        return download_and_verify(
            args.code, args.start, args.end,
            period=args.period,
            adjust=args.adjust,
            snapshot_id=args.snapshot_id,
            snapshot_root=args.snapshot_root,
            force=args.force,
            drop_auction_bar=args.drop_auction_bar,
            crosscheck_size=args.crosscheck_size,
            crosscheck_tolerance=args.crosscheck_tolerance,
            crosscheck_max_missing=args.crosscheck_max_missing_days,
        )
    except Exception as e:  # noqa: BLE001 — CLI 兜底
        print(f"[错误] {e}", file=sys.stderr)
        return None


def _print_json_report(report: dict[str, Any]) -> None:
    print(json.dumps(report, ensure_ascii=False, indent=2))


def _print_summary(report: dict[str, Any]) -> None:
    comp = report["completeness"]
    period = report["request"]["period"]
    print(f"快照 ID     ：{report['snapshot_id']}")
    print(f"路径        ：{report['path']}")
    print(f"粒度        ：{period}")
    print(f"数据源      ：{report['delivered']['provider']}")
    print(f"条数        ：{report['delivered']['records']}"
          f"（期望交易日 {comp['expected_trading_days']}）")
    print(f"有效区间    ：{report['delivered']['first_date']} ~ {report['delivered']['last_date']}")
    print(f"校验和核验  ：{'通过' if report['checksum_verified'] else '失败'}")
    print(f"交易日完整性：{'无偏差' if comp['ok'] else f'缺失 {len(comp["missing"])} 天'}")
    _print_crosscheck(report["crosscheck"])


def _print_crosscheck(cc: dict[str, Any]) -> None:
    if not cc.get("enabled"):
        print("交叉抽查    ：已关闭")
        return

    ind = "独立源" if cc.get("independent") else "同源兜底(未独立)"
    missing_info = (f"，整日缺失 {cc.get('missing_days')}/{cc.get('max_missing_days')}"
                    if cc.get("missing_days") else "")
    print(f"交叉抽查    ：抽查 {cc.get('checked_bars')} 根 bar，"
          f"偏差 {cc.get('mismatch_count')}{missing_info}，"
          f"源 {cc.get('crosscheck_provider') or 'N/A'}（{ind}）")
    for m in cc.get("mismatches", []):
        line = m.get("key") or m.get("date")
        if m.get("reason") == "day_missing":
            print(f"  抽查失败：{m['date']} 备用源整日无数据"
                 f"（容忍上限 {cc.get('max_missing_days')} 天）", file=sys.stderr)
        elif m.get("reason") == "alt_missing":
            print(f"  抽查偏差：{line} 备用源缺失", file=sys.stderr)
        else:
            print(f"  抽查偏差：{line} {m['field']} "
                 f"主={m['primary']} 备={m['alt']} "
                 f"rel={m['rel_diff']}", file=sys.stderr)


def _print_completeness_failures(comp: dict[str, Any]) -> None:
    if comp["missing"]:
        print(f"  缺失交易日：{', '.join(comp['missing'])}", file=sys.stderr)
    if comp["extra"]:
        print(f"  区间外日期：{', '.join(comp['extra'])}", file=sys.stderr)


def _report_exit_code(report: dict[str, Any]) -> int:
    comp = report["completeness"]
    cc = report["crosscheck"]
    if not comp["ok"]:
        return 1
    if cc.get("enabled") and not cc.get("ok"):
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        _validate_args(args)
    except ValueError as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 2

    report = _download_report(args)
    if report is None:
        return 1
    if args.json:
        _print_json_report(report)
    _print_summary(report)
    _print_completeness_failures(report["completeness"])
    return _report_exit_code(report)


if __name__ == "__main__":
    raise SystemExit(main())
