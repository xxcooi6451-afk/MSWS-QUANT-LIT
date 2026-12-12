"""P4-3 每日数据一致性巡检：akshare vs tencent 日线对齐抽查。

用法：
    python -m deploy.daily_inspection           # 默认近45天、3个代表样本
    python -m deploy.daily_inspection --days 60 --codes sh600519,sz000001

输出 logs/inspection/YYYYmmdd.json；任一样本 ERROR → exit 1（供任务计划判失败）。
只读网络 + 只写巡检目录，不触碰业务文件。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime, timedelta

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from deploy.data_consistency import (
    ConsistencyCase,
    ConsistencyReport,
    inspect_case,
    tencent_fetch,
)

_DEFAULT_SAMPLES = [
    ("sh600519", "贵州茅台(沪市A股)"),
    ("sz000001", "平安银行(深市A股)"),
    ("sh510300", "沪深300ETF"),
]
_DEFAULT_OUT = os.path.join(_REPO, "logs", "inspection")


def default_window(days: int = 45) -> tuple[str, str]:
    today = date.today()
    return (today - timedelta(days=days)).isoformat(), today.isoformat()


def default_cases(start: str, end: str,
                  samples=None) -> list[ConsistencyCase]:
    return [ConsistencyCase(code=c, label=l, start=start, end=end)
            for c, l in (samples or _DEFAULT_SAMPLES)]


def run_inspection(out_dir: str = _DEFAULT_OUT, days: int = 45,
                   samples=None, fetch_ak=None, fetch_tc=None,
                   fetch_rds=None,
                   sleep_s: float = 0.5) -> tuple[int, dict]:
    """跑一轮巡检，返回 (退出码, 报告doc)。fetch_* 可注入（测试用）。

    时钟容错：若主机时钟快于真实行情（end 落在未来），先按原窗口探第一个样本，
    把窗口右端钳制到 tencent 真实最后一根 K 线，避免 akshare 因未来日期返空。
    """
    # 时钟容错：若主机时钟快于真实行情（end 落在未来），先探有效样本，
    # 把窗口右端钳制到 tencent 真实最后一根 K 线，避免 akshare 因未来日期返空。
    # M-Q3 fix: 跳过空 probe（首样本停牌时顺延下一样本），全部失败则用原始窗口。
    start, end = default_window(days)
    eff_samples = samples or _DEFAULT_SAMPLES
    clock_adjusted = False
    for code, _ in eff_samples:
        try:  # M-Q4: 探测异常只跳过该探测，不中止整轮
            probe = (fetch_tc or tencent_fetch)(code, start, end)
        except Exception:
            continue
        if probe and probe[-1]["date"][:10] < end:
            end = probe[-1]["date"][:10]
            start = (date.fromisoformat(end) - timedelta(days=days)).isoformat()
            clock_adjusted = True
            break
    cases = default_cases(start, end, eff_samples)
    if fetch_rds is not None:  # RDS 对照源:akshare 被封时仍有 RDS↔tencent 信号
        cases = cases + [ConsistencyCase(code=c.code, label=c.label + " ·RDS",
                                         start=c.start, end=c.end)
                         for c in cases]
    # M-Q1: 每个样本独立隔离；任一样本抓取/解析异常 → 该样本 ERROR，其余继续
    reports = []
    for c in cases:
        is_rds = c.label.endswith(" ·RDS")
        fa = fetch_rds if is_rds else fetch_ak
        try:
            # RDS 对照例:复权口径差(上游恒回原始价)不参与降级,price_tol=None
            reports.append(inspect_case(c, fetch_ak=fa, fetch_tc=fetch_tc,
                                       sleep_s=sleep_s,
                                       price_tol=None if is_rds else 0.02))
        except Exception as exc:
            # M-Q4: 异常摘要落盘（截断 200 字符），排障不再是黑盒
            reports.append(ConsistencyReport(
                code=c.code, label=c.label,
                status="ERROR",
                error=f"{type(exc).__name__}: {exc}"[:200],
            ))
            # 非落盘日志：已入库的样本不受单点异常影响
    rank = {"OK": 0, "WARNING": 1, "ERROR": 2}
    worst = max((r.status for r in reports), key=lambda s: rank[s], default="OK")
    doc = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "window": {"start": start, "end": end, "days": days,
                   "clock_adjusted": clock_adjusted},
        "worst_status": worst,
        "cases": [r.to_dict() for r in reports],
    }
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, datetime.now().strftime("%Y%m%d") + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
    return (1 if worst == "ERROR" else 0), doc


def provenance_from_report(doc: dict, path: str) -> dict:
    """Map an inspection report into backtest provenance cross-check fields.

    Feed this into a backtest run (``data_provenance.collect_data_provenance``
    accepts the JSON path directly) so the run records that its data was
    cross-checked and where the evidence lives.
    """
    worst = str(doc.get("worst_status") or "")
    return {
        "cross_checked": worst.strip().upper() == "OK",
        "cross_check_report": path,
        "worst_status": worst or None,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="每日数据一致性巡检(akshare vs tencent)")
    p.add_argument("--days", type=int, default=45, help="回看天数,默认45")
    p.add_argument("--codes", default="", help="逗号分隔代码,缺省用3个代表样本")
    p.add_argument("--out", default=_DEFAULT_OUT, help="报告输出目录")
    p.add_argument("--emit-provenance", action="store_true",
                   help="额外输出可直接并入回测数据的 provenance JSON")
    args = p.parse_args(argv)

    samples = None
    if args.codes:
        samples = [(c.strip(), c.strip()) for c in args.codes.split(",") if c.strip()]

    # RDS 对照源:任一实例可用(已配 key)才追加一轮;不可用保持原行为
    fetch_rds = None
    try:
        from deploy.data_consistency import rds_fetch
        from quant.data.provider import build_rds_providers
        if any(p.is_available() for p in build_rds_providers().values()):
            fetch_rds = rds_fetch
    except Exception:
        fetch_rds = None

    code, doc = run_inspection(out_dir=args.out, days=args.days, samples=samples,
                               fetch_rds=fetch_rds)
    w = doc["window"]
    print(f"[inspection] 窗口 {w['start']} ~ {w['end']} | worst={doc['worst_status']}")
    for r in doc["cases"]:
        print(f"  {r['status']:7s} {r['code']:9s} {r['label']}: "
              f"corr={r['price_correlation'] or 0:.4f} "
              f"max_pct={r['close_max_pct_diff'] or 0:.3f}% "
              f"dir={r['direction_agreement'] or 0:.1f}% "
              f"common={r['common_days']}"
              + (f" error={r['error']}" if r.get("error") else ""))
    if args.emit_provenance:
        report_path = os.path.join(
            args.out, datetime.now().strftime("%Y%m%d") + ".json"
        )
        print(json.dumps(
            provenance_from_report(doc, report_path), ensure_ascii=False
        ))
    return code


if __name__ == "__main__":
    sys.exit(main())
