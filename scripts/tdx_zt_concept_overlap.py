#!/usr/bin/env python3
"""涨停股概念重合度排序 → 热门概念。

口径：当日涨停集合 S 中，概念 C 的重合度 = |S ∩ C| / |S|；
按 overlap_count（重合只数）排序，最高者为热门概念。一只股可挂多概念。
默认逐事件日使用当时最近的 TDX 全成分快照；缺快照时明确失败。

用法：
  python scripts/tdx_zt_concept_overlap.py --db data/tdx_concept.db \\
      --from-date 2026-10-19 --to-date 2026-11-17 --out outputs/lianban/concept_overlap
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant.data.tdx_concept_store import (  # noqa: E402
    ConceptSnapshotNotFound,
    TdxConceptStore,
)

# 工具型/过宽概念不参与热门
DEFAULT_EXCLUDE = frozenset({
    "通达信88", "ST板块", "次新股", "含H股", "含B股", "含GDR", "含可转债",
    "融资融券", "沪股通", "深股通", "标普道琼斯", "富时罗素", "MSCI中国",
})


def _setup_font() -> None:
    for path in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ):
        if Path(path).is_file():
            font_manager.fontManager.addfont(path)
            name = font_manager.FontProperties(fname=path).get_name()
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def chart_daily_hot(leaders: list[dict], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 5.5))
    xs = [r["date"][5:] for r in leaders]
    ys = [r["overlap_count"] for r in leaders]
    labels = [r["hot_concept"] for r in leaders]
    bars = ax.bar(xs, ys, color="#c0392b", width=0.72)
    ax.set_title("每日热门概念（涨停股概念重合度最高）")
    ax.set_ylabel("重合涨停只数 overlap_count")
    plt.xticks(rotation=60, ha="right")
    for bar, lab, r in zip(bars, labels, leaders, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.15,
            f"{lab}\n{r['overlap_ratio']:.0%}",
            ha="center", va="bottom", fontsize=7, rotation=50,
        )
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def chart_period_rank(period: list[dict], out: Path, top_n: int = 20) -> None:
    rows = period[:top_n]
    fig, ax = plt.subplots(figsize=(11, max(4, 0.38 * len(rows) + 1)))
    labels = [
        f"{r['name']} (Top1×{r['days_as_top1']}, peak={r['peak_overlap']})"
        for r in rows
    ]
    vals = [r["overlap_sum"] for r in rows]
    ax.barh(range(len(rows)), vals[::-1], color="#2980b9")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels[::-1], fontsize=8)
    ax.set_xlabel("区间重合累计 overlap_sum（每日 |S∩C| 之和）")
    ax.set_title("区间热门概念排行（按涨停股概念重合度）")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def write_summary(path: Path, result: dict) -> None:
    lines = [
        f"# 涨停股概念重合度 {result['start']} ~ {result['end']}",
        "",
        "口径：当日涨停集合 S，概念 C 的 **重合度** = `|S∩C| / |S|`；"
        "按 `overlap_count=|S∩C|` 排序，最高者为热门。一只股可属多个概念。",
        "",
        f"- 交易日：{result['trade_days']}",
        f"- 成分模式：{result.get('membership_mode', 'point_in_time')}",
        "",
    ]
    snapshots = result.get("membership_snapshots") or []
    if snapshots:
        lines.append("- 逐日成分快照：")
        lines.extend(
            (
                f"  - {snapshot['date']}: `{snapshot['snapshot_id']}` "
                f"(source={snapshot['source_snapshot_at']})"
            )
            for snapshot in snapshots
        )
        lines.append("")
    lines += [
        "## 每日热门（重合度第 1）",
        "",
        "| 日期 | 热门概念 | 重合只数 | 当日涨停 | 重合度 |",
        "|---|---|---|---|---|",
    ]
    for r in result["daily_leaders"]:
        lines.append(
            f"| {r['date']} | {r['hot_concept']} | {r['overlap_count']} | "
            f"{r['zt_total']} | {r['overlap_ratio']:.1%} |"
        )
    lines += [
        "", "## 区间累计 Top20", "",
        "| 名次 | 概念 | 累计重合 | 登顶天数 | 峰值重合 | 峰值重合度 |",
        "|---|---|---|---|---|---|",
    ]
    for r in result["period_rank"][:20]:
        lines.append(
            f"| {r['rank']} | {r['name']} | {r['overlap_sum']} | "
            f"{r['days_as_top1']} | {r['peak_overlap']} | {r['peak_ratio']:.1%} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_outputs(out: Path, result: dict) -> None:
    _write_csv(
        out / "daily_hot_by_overlap.csv",
        result["daily_leaders"],
        [
            "date", "hot_concept", "concept_id", "overlap_count", "zt_total",
            "overlap_ratio", "snapshot_id", "source_snapshot_at",
        ],
    )
    _write_csv(
        out / "daily_overlap_top10.csv",
        result["daily_top"],
        ["date", "rank", "name", "concept_id", "overlap_count", "zt_total",
         "overlap_ratio", "member_count", "snapshot_id", "source_snapshot_at"],
    )
    _write_csv(
        out / "period_overlap_rank.csv",
        result["period_rank"],
        ["rank", "name", "concept_id", "overlap_sum", "days_as_top1",
         "days_in_top", "peak_overlap", "peak_ratio", "member_count"],
    )
    write_summary(out / "overlap_summary.md", result)
    chart_daily_hot(result["daily_leaders"], out / "chart_daily_hot_overlap.png")
    chart_period_rank(result["period_rank"], out / "chart_period_overlap_rank.png")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="涨停股概念重合度 → 热门概念")
    ap.add_argument("--db", default=str(ROOT / "data" / "tdx_concept.db"))
    ap.add_argument("--from-date", default="2026-10-19")
    ap.add_argument("--to-date", default="2026-11-17")
    ap.add_argument(
        "--out",
        default=str(ROOT / "outputs" / "lianban" / "concept_overlap"),
    )
    ap.add_argument("--kind", default="GN")
    ap.add_argument("--max-members", type=int, default=350)
    ap.add_argument("--min-members", type=int, default=5)
    ap.add_argument("--daily-top", type=int, default=10)
    ap.add_argument(
        "--membership-mode",
        choices=("point_in_time", "current"),
        default="point_in_time",
        help="历史成分模式；current 仅用于明确兼容当前视图",
    )
    args = ap.parse_args(argv)

    if not Path(args.db).is_file():
        print(f"FAIL: 概念库不存在 {args.db}，请先跑 scripts/tdx_build_concept_db.py")
        return 2

    _setup_font()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with TdxConceptStore(args.db) as store:
        if store.count_zt_events() == 0:
            print("FAIL: zt_event 为空，请先 --ingest-zt lianban_ladder_range.csv")
            return 2
        try:
            result = store.zt_concept_overlap_range(
                args.from_date, args.to_date,
                kind=args.kind,
                min_members=args.min_members,
                max_members=args.max_members,
                exclude_names=DEFAULT_EXCLUDE,
                daily_top=args.daily_top,
                membership_mode=args.membership_mode,
            )
        except ConceptSnapshotNotFound as exc:
            print(f"FAIL: {exc}")
            return 2

    _write_outputs(out, result)

    print(f"trade_days={result['trade_days']} out={out}")
    print("\n== 每日热门（重合度最高） ==")
    for r in result["daily_leaders"]:
        print(
            f"  {r['date']}  {r['hot_concept']:<12}  "
            f"重合 {r['overlap_count']}/{r['zt_total']}  ({r['overlap_ratio']:.0%})"
        )
    print("\n== 区间累计 Top10 ==")
    for r in result["period_rank"][:10]:
        print(
            f"  #{r['rank']:<2} {r['name']:<12} sum={r['overlap_sum']:<4} "
            f"top1={r['days_as_top1']}d  peak={r['peak_overlap']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
