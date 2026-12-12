"""通达信本地：概念涨停/跌停热度与持续图表（10-19~11-17 等区间）。

数据：
  - 日线 vipdoc/{sh,sz,bj}/lday/*.day → 每日涨停/跌停个股
  - T0002/hq_cache/infoharbor_block.dat → GN 概念成分

用法：
  python scripts/tdx_concept_heat.py --tdx D:/tdx \\
      --from-date 20261019 --to-date 20261117 \\
      --out outputs/lianban/concept_heat
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tdx_lianban import (  # noqa: E402
    DEFAULT_TDX,
    _slice_asof,
    board_of,
    limit_price,
    list_trade_dates,
    read_names,
    scan_daily,
)

# 过宽/工具型概念，默认不参与「热门」排名
DEFAULT_EXCLUDE = frozenset(
    {
        "通达信88",
        "ST板块",
        "次新股",
        "含H股",
        "含B股",
        "含GDR",
        "含可转债",
        "融资融券",
        "沪股通",
        "深股通",
        "标普道琼斯",
        "富时罗素",
        "MSCI中国",
    }
)


def _setup_chinese_font() -> str | None:
    candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ]
    for path in candidates:
        if Path(path).is_file():
            font_manager.fontManager.addfont(path)
            name = font_manager.FontProperties(fname=path).get_name()
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    return None


def read_gn_blocks(tdx: str, *, max_members: int = 350) -> dict[str, set[str]]:
    """Parse GN concepts → {concept_name: {code6, ...}}."""
    path = Path(tdx) / "T0002" / "hq_cache" / "infoharbor_block.dat"
    if not path.is_file():
        raise FileNotFoundError(f"缺少概念成分文件: {path}")
    text = path.read_bytes().decode("gbk", "ignore")
    blocks: dict[str, set[str]] = {}
    name = None
    members: set[str] = set()

    def flush():
        nonlocal name, members
        if (
            name
            and members
            and len(members) <= max_members
            and name not in DEFAULT_EXCLUDE
        ):
            blocks[name] = members
        name, members = None, set()

    for ln in text.splitlines():
        if ln.startswith("#"):
            flush()
            head = ln[1:].split(",")[0]
            if head.startswith("GN_"):
                name = head[3:]
                members = set()
            else:
                name = None
                members = set()
            continue
        if name is None:
            continue
        for token in ln.split(","):
            token = token.strip()
            if not token or "#" not in token:
                continue
            # 0#000001 / 1#600000
            code = token.split("#", 1)[1].strip()
            if len(code) == 6 and code.isdigit():
                members.add(code)
    flush()
    return blocks


def invert_blocks(blocks: dict[str, set[str]]) -> dict[str, list[str]]:
    """code6 → [concepts]."""
    inv: dict[str, list[str]] = defaultdict(list)
    for concept, codes in blocks.items():
        for code in codes:
            inv[code].append(concept)
    return inv


def _is_limit_up(close: float, prev: float, pct: Decimal) -> bool:
    lp = limit_price(prev, pct)
    return abs(close - lp) < 0.005 and close > prev


def _is_limit_down(close: float, prev: float, pct: Decimal) -> bool:
    lp = limit_price(prev, -pct)
    return abs(close - lp) < 0.005 and close < prev


@dataclass
class DayBoard:
    date: int
    zt_codes: list[str]
    dt_codes: list[str]
    concept_zt: dict[str, int]
    concept_dt: dict[str, int]


def classify_day(data, names, code_to_concepts, asof: int) -> DayBoard:
    sliced = _slice_asof(data, asof)
    zt, dt = [], []
    for (m, code), bars in sliced.items():
        name = names.get(code, "")
        if not name or len(bars) < 2:
            continue
        _board, pct = board_of(m, code, name)
        prev, close = bars[-2][4], bars[-1][4]
        if _is_limit_up(close, prev, pct):
            zt.append(code)
        elif _is_limit_down(close, prev, pct):
            dt.append(code)

    c_zt: dict[str, int] = defaultdict(int)
    c_dt: dict[str, int] = defaultdict(int)
    for code in zt:
        for c in code_to_concepts.get(code, []):
            c_zt[c] += 1
    for code in dt:
        for c in code_to_concepts.get(code, []):
            c_dt[c] += 1
    return DayBoard(asof, zt, dt, dict(c_zt), dict(c_dt))


def daily_leaders(boards: list[DayBoard]) -> list[dict]:
    """Find daily limit-up leaders and their lowest limit-down counts."""
    rows = []
    for b in boards:
        if not b.concept_zt:
            rows.append(
                {
                    "date": _iso(b.date),
                    "top_zt_concept": "",
                    "top_zt_count": 0,
                    "min_dt_concept": "",
                    "min_dt_count": "",
                    "zt_total": len(b.zt_codes),
                    "dt_total": len(b.dt_codes),
                }
            )
            continue
        top_c, top_n = max(
            b.concept_zt.items(), key=lambda kv: (kv[1], -b.concept_dt.get(kv[0], 0))
        )
        # 跌停最少：当日有涨停贡献的概念里，跌停家数最少（并列取涨停多者）
        active = [(c, b.concept_dt.get(c, 0), n) for c, n in b.concept_zt.items()]
        min_c, min_dt, _ = min(active, key=lambda t: (t[1], -t[2], t[0]))
        rows.append(
            {
                "date": _iso(b.date),
                "top_zt_concept": top_c,
                "top_zt_count": top_n,
                "min_dt_concept": min_c,
                "min_dt_count": min_dt,
                "zt_total": len(b.zt_codes),
                "dt_total": len(b.dt_codes),
            }
        )
    return rows


def hot_streaks(
    boards: list[DayBoard], *, top_k: int = 5, min_zt: int = 3
) -> list[dict]:
    """Consecutive days a concept stays in daily top-K by zt count (and zt>=min_zt)."""
    # per day set of hot concepts
    hot_by_day: list[tuple[int, set[str]]] = []
    for b in boards:
        ranked = sorted(b.concept_zt.items(), key=lambda kv: (-kv[1], kv[0]))
        hot = {c for c, n in ranked[:top_k] if n >= min_zt}
        hot_by_day.append((b.date, hot))

    # merge consecutive
    active: dict[str, dict] = {}
    finished: list[dict] = []

    def close_all(day_idx: int):
        for _c, st in list(active.items()):
            st["end"] = _iso(hot_by_day[day_idx - 1][0]) if day_idx > 0 else st["start"]
            st["days"] = day_idx - st["_i0"]
            finished.append({k: v for k, v in st.items() if not k.startswith("_")})
        active.clear()

    for i, (day, hot) in enumerate(hot_by_day):
        # end streaks that dropped out
        for c in list(active):
            if c not in hot:
                st = active.pop(c)
                st["end"] = _iso(hot_by_day[i - 1][0]) if i else _iso(day)
                st["days"] = i - st["_i0"]
                finished.append({k: v for k, v in st.items() if not k.startswith("_")})
        for c in hot:
            if c not in active:
                # peak zt that day
                n = next(b for b in boards if b.date == day).concept_zt.get(c, 0)
                active[c] = {
                    "concept": c,
                    "start": _iso(day),
                    "end": _iso(day),
                    "days": 1,
                    "peak_zt": n,
                    "_i0": i,
                }
            else:
                n = next(b for b in boards if b.date == day).concept_zt.get(c, 0)
                active[c]["peak_zt"] = max(active[c]["peak_zt"], n)
                active[c]["end"] = _iso(day)
                active[c]["days"] = i - active[c]["_i0"] + 1
    close_all(len(hot_by_day))
    finished.sort(key=lambda r: (-r["days"], -r["peak_zt"], r["concept"]))
    return finished


def panel_matrix(
    boards: list[DayBoard], concepts: list[str]
) -> tuple[list[str], list[str], list[list[int]]]:
    dates = [_iso(b.date) for b in boards]
    mat = [[b.concept_zt.get(c, 0) for b in boards] for c in concepts]
    return concepts, dates, mat


def _iso(d: int) -> str:
    s = str(d)
    return f"{s[:4]}-{s[4:6]}-{s[6:8]}"


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def chart_daily_leader(leaders: list[dict], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 5))
    xs = [r["date"][5:] for r in leaders]  # MM-DD
    ys = [r["top_zt_count"] for r in leaders]
    labels = [r["top_zt_concept"] or "—" for r in leaders]
    bars = ax.bar(xs, ys, color="#e74c3c", width=0.7)
    ax.set_title("每日涨停家数最多的概念（热门龙头）")
    ax.set_ylabel("涨停家数")
    ax.set_xlabel("日期")
    plt.xticks(rotation=60, ha="right")
    for bar, lab in zip(bars, labels, strict=False):
        if bar.get_height() <= 0:
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.2,
            lab,
            ha="center",
            va="bottom",
            fontsize=7,
            rotation=60,
        )
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def chart_min_dt(leaders: list[dict], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 5))
    xs = [r["date"][5:] for r in leaders]
    ys = [int(r["min_dt_count"]) if r["min_dt_count"] != "" else 0 for r in leaders]
    labels = [r["min_dt_concept"] or "—" for r in leaders]
    bars = ax.bar(xs, ys, color="#27ae60", width=0.7)
    ax.set_title("当日有涨停的概念中：跌停家数最少的概念")
    ax.set_ylabel("跌停家数")
    plt.xticks(rotation=60, ha="right")
    for bar, lab in zip(bars, labels, strict=False):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.05,
            lab,
            ha="center",
            va="bottom",
            fontsize=7,
            rotation=60,
        )
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def chart_heatmap(
    concepts: list[str], dates: list[str], mat: list[list[int]], out: Path
) -> None:
    import numpy as np

    arr = np.array(mat, dtype=float)
    fig, ax = plt.subplots(figsize=(14, max(4, 0.35 * len(concepts) + 2)))
    im = ax.imshow(arr, aspect="auto", cmap="YlOrRd")
    ax.set_yticks(range(len(concepts)))
    ax.set_yticklabels(concepts, fontsize=8)
    ax.set_xticks(range(len(dates)))
    ax.set_xticklabels([d[5:] for d in dates], rotation=60, ha="right", fontsize=8)
    ax.set_title("热门概念涨停家数热力图（持续越长=横向红块越长）")
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02, label="涨停家数")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def chart_streaks(streaks: list[dict], out: Path, top_n: int = 20) -> None:
    rows = [s for s in streaks if s["days"] >= 2][:top_n]
    if not rows:
        rows = streaks[:top_n]
    fig, ax = plt.subplots(figsize=(12, max(4, 0.4 * len(rows) + 1)))
    labels = [f"{r['concept']} ({r['start'][5:]}~{r['end'][5:]})" for r in rows]
    vals = [r["days"] for r in rows]
    ax.barh(range(len(rows)), vals[::-1], color="#3498db")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels[::-1], fontsize=8)
    ax.set_xlabel("连续热门天数（日 Top5 且涨停≥3）")
    ax.set_title("概念热门持续时间排行")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def pick_focus_concepts(boards: list[DayBoard], n: int = 12) -> list[str]:
    score: dict[str, float] = defaultdict(float)
    for b in boards:
        for c, zt in b.concept_zt.items():
            score[c] += zt
            # bonus if top of day
        if b.concept_zt:
            top = max(b.concept_zt.items(), key=lambda kv: kv[1])[0]
            score[top] += 5
    return [c for c, _ in sorted(score.items(), key=lambda kv: -kv[1])[:n]]


def write_summary_md(path: Path, leaders: list[dict], streaks: list[dict]) -> None:
    lines = [
        f"# 概念热度报告 {leaders[0]['date']} ~ {leaders[-1]['date']}",
        "",
        "## 每日龙头（涨停最多）",
        "",
        "| 日期 | 概念 | 涨停家数 | 跌停最少概念 | 其跌停数 | 全市场涨停 | "
        "全市场跌停 |",
        "|---|---|---|---|---|---|---|",
    ]
    lines.extend(
        f"| {r['date']} | {r['top_zt_concept']} | {r['top_zt_count']} | "
        f"{r['min_dt_concept']} | {r['min_dt_count']} | "
        f"{r['zt_total']} | {r['dt_total']} |"
        for r in leaders
    )
    lines += [
        "",
        "## 热门持续（≥2 天）",
        "",
        "| 概念 | 起 | 止 | 天数 | 峰值涨停 |",
        "|---|---|---|---|---|",
    ]
    for s in streaks:
        if s["days"] < 2:
            continue
        lines.append(
            f"| {s['concept']} | {s['start']} | {s['end']} | "
            f"{s['days']} | {s['peak_zt']} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_reports(
    out: Path,
    boards: list[DayBoard],
    leaders: list[dict],
    streaks: list[dict],
) -> None:
    panel_rows = [
        {
            "date": _iso(b.date),
            "concept": c,
            "zt_count": zt,
            "dt_count": b.concept_dt.get(c, 0),
        }
        for b in boards
        for c, zt in b.concept_zt.items()
    ]

    write_csv(
        out / "daily_concept_leaders.csv",
        leaders,
        [
            "date",
            "top_zt_concept",
            "top_zt_count",
            "min_dt_concept",
            "min_dt_count",
            "zt_total",
            "dt_total",
        ],
    )
    write_csv(
        out / "concept_hot_streaks.csv",
        streaks,
        ["concept", "start", "end", "days", "peak_zt"],
    )
    write_csv(
        out / "concept_daily_panel.csv",
        panel_rows,
        ["date", "concept", "zt_count", "dt_count"],
    )
    write_summary_md(out / "concept_heat_summary.md", leaders, streaks)

    print("[4/5] 绑图 …")
    chart_daily_leader(leaders, out / "chart_daily_top_zt.png")
    chart_min_dt(leaders, out / "chart_daily_min_dt.png")
    chart_streaks(streaks, out / "chart_hot_duration.png")
    focus = pick_focus_concepts(boards, n=12)
    concepts, ds, mat = panel_matrix(boards, focus)
    chart_heatmap(concepts, ds, mat, out / "chart_concept_heatmap.png")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="概念涨停/跌停热度与持续图表")
    ap.add_argument("--tdx", default=DEFAULT_TDX)
    ap.add_argument("--from-date", default="20261019")
    ap.add_argument("--to-date", default="20261117")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "lianban" / "concept_heat"))
    ap.add_argument(
        "--max-members", type=int, default=350, help="概念成分上限（过宽剔除）"
    )
    ap.add_argument("--top-k", type=int, default=5, help="热门定义：日 Top-K")
    ap.add_argument("--min-zt", type=int, default=3, help="热门定义：至少涨停家数")
    args = ap.parse_args(argv)

    _setup_chinese_font()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("[1/5] 读取 GN 概念成分 …")
    blocks = read_gn_blocks(args.tdx, max_members=args.max_members)
    code_to_c = invert_blocks(blocks)
    print(f"  concepts={len(blocks)} mapped_codes={len(code_to_c)}")

    print("[2/5] 扫描 vipdoc 日线 …")
    data, latest = scan_daily(args.tdx, lookback=120)
    names = read_names(args.tdx)
    start, end = int(args.from_date), int(args.to_date)
    dates = list_trade_dates(data, start=start, end=min(end, latest))
    if not dates:
        print(f"FAIL: 无交易日 in {start}-{end} (latest={latest})")
        return 2
    print(f"  trade_days={len(dates)} {dates[0]}→{dates[-1]}")

    print("[3/5] 逐日统计概念涨停/跌停 …")
    boards = [classify_day(data, names, code_to_c, d) for d in dates]
    leaders = daily_leaders(boards)
    streaks = hot_streaks(boards, top_k=args.top_k, min_zt=args.min_zt)
    _write_reports(out, boards, leaders, streaks)

    print("[5/5] 完成")
    print(f"  out={out}")
    print(
        f"  leaders={len(leaders)} streaks>={2}: "
        f"{sum(1 for s in streaks if s['days'] >= 2)}"
    )
    # console peek
    print("\n== 每日涨停最多概念 ==")
    for r in leaders:
        print(
            f"  {r['date']}  {r['top_zt_concept']:<12} zt={r['top_zt_count']}  "
            f"minDT={r['min_dt_concept']}({r['min_dt_count']})"
        )
    print("\n== 热门持续 Top10 ==")
    for s in streaks[:10]:
        print(
            f"  {s['concept']:<12} {s['start']}~{s['end']}  "
            f"{s['days']}天  peak={s['peak_zt']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
