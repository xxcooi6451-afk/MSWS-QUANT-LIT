"""通达信本地数据 -> 连板天梯（A股）。

数据源：
  1) 日线：<tdx>/vipdoc/{sh,sz,bj}/lday/*.day
  2) 名称：<tdx>/T0002/hq_cache/infoharbor_ex.code
  3) 流通股本：<tdx>/T0002/hq_cache/base.dbf (LTAG，单位万股)
  4) 通达信云端缓存（收盘后本地缓存，非付费接口）：
     - T0002/cloud_cache/list/func_zdtfx101_1.jsn  个股涨停分析
     - T0002/cloud_cache/list/func_lbtt101_1.jsn   板块连板天梯

用法：
  python scripts/tdx_lianban.py --tdx D:/tdx --out outputs/lianban
  python scripts/tdx_lianban.py --date 20261113 --mode daily
  python scripts/tdx_lianban.py --mode daily --days 30 --out outputs/lianban
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import struct
from collections import defaultdict
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

MARKETS = ("sh", "sz", "bj")
DEFAULT_TDX = os.environ.get("TDX_PATH", r"D:\tdx")

# 只保留 A 股股票代码段，排除指数/基金/债券/B股
CODE_PREFIX = {
    "sh": ("600", "601", "603", "605", "688", "689"),
    "sz": ("000", "001", "002", "003", "300", "301"),
    "bj": (
        "430",
        "830",
        "831",
        "832",
        "833",
        "834",
        "835",
        "836",
        "837",
        "838",
        "839",
        "870",
        "871",
        "872",
        "873",
        "874",
        "875",
        "876",
        "877",
        "878",
        "920",
    ),
}


def read_day(path):
    """读取通达信 .day：date,open,high,low,close(分),amount(float),volume,reserved。"""
    bars = []
    path = Path(path)
    size = path.stat().st_size
    if size < 32:
        return bars
    with path.open("rb") as f:
        for _ in range(size // 32):
            raw = f.read(32)
            if len(raw) < 32:
                break
            d, o, h, low, c, amt, vol, _res = struct.unpack("<IIIIIfII", raw)
            if d < 19900101:
                continue
            bars.append(
                (d, o / 100.0, h / 100.0, low / 100.0, c / 100.0, amt, vol)
            )
    return bars


def read_names(tdx):
    names = {}
    p = Path(tdx) / "T0002" / "hq_cache" / "infoharbor_ex.code"
    if p.exists():
        with p.open("rb") as f:
            for line in f.read().decode("gbk", "ignore").splitlines():
                parts = line.split("|")
                if len(parts) >= 2 and parts[0].strip():
                    names[parts[0].strip()] = parts[1].strip()
    return names


def read_float_shares(tdx):
    """base.dbf -> {code: 流通股本(万股)}。"""
    p = Path(tdx) / "T0002" / "hq_cache" / "base.dbf"
    out = {}
    if not p.exists():
        return out
    with p.open("rb") as f:
        raw = f.read()
    hlen = struct.unpack("<H", raw[8:10])[0]
    rlen = struct.unpack("<H", raw[10:12])[0]
    nrec = struct.unpack("<I", raw[4:8])[0]
    fields, foff = [], 1
    off = 32
    while raw[off] != 0x0D:
        fname = raw[off : off + 11].split(b"\x00")[0].decode("gbk", "ignore")
        flen = raw[off + 16]
        fields.append((fname, foff, flen))
        foff += flen
        off += 32
    lt = next((f for f in fields if f[0] == "LTAG"), None)
    codef = next((f for f in fields if f[0] == "GPDM"), None)
    if not lt or not codef:
        return out
    for i in range(nrec):
        rec = raw[hlen + i * rlen : hlen + (i + 1) * rlen]
        if len(rec) < rlen or rec[:1] == b"*":
            continue
        code = rec[codef[1] : codef[1] + codef[2]].decode("gbk", "ignore").strip()
        val = rec[lt[1] : lt[1] + lt[2]].decode("gbk", "ignore").strip()
        with contextlib.suppress(ValueError):
            out[code] = float(val)
    return out


def board_of(market, code, name):
    if market == "bj":
        return "北交所", Decimal("0.30")
    if code.startswith(("688", "689")):
        return "科创板", Decimal("0.20")
    if code.startswith(("300", "301")):
        return "创业板", Decimal("0.20")
    if "ST" in name.upper():
        return "主板ST", Decimal("0.05")
    return "主板", Decimal("0.10")


def limit_price(prev_close, pct):
    p = (Decimal(str(prev_close)) * (Decimal(1) + pct)).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )
    return float(p)


def board_type(bar, lp):
    _, o, h, low, c, _, _ = bar
    if abs(o - lp) < 0.005 and abs(low - lp) < 0.005 and abs(c - lp) < 0.005:
        return "一字板"
    if abs(o - lp) < 0.005 and abs(c - lp) < 0.005:
        return "T字板"
    return "换手板"


def is_stock(market, code):
    return any(code.startswith(p) for p in CODE_PREFIX[market])


def scan_daily(tdx, lookback=90):
    """返回 (codes:{(market,code):bars}, 最新日期)。"""
    data, latest = {}, 0
    for m in MARKETS:
        directory = Path(tdx) / "vipdoc" / m / "lday"
        if not directory.is_dir():
            continue
        for path in directory.iterdir():
            if path.suffix != ".day":
                continue
            code = path.stem[len(m) :]
            if not is_stock(m, code):
                continue
            bars = read_day(path)
            if not bars:
                continue
            latest = max(latest, bars[-1][0])
            data[(m, code)] = bars[-lookback:]
    return data, latest


def _slice_asof(data, asof: int):
    """Truncate bars to ``<= asof`` and drop symbols with no bar on ``asof``."""
    keep = {}
    for key, bars in data.items():
        sliced = [b for b in bars if b[0] <= asof]
        if sliced and sliced[-1][0] == asof:
            keep[key] = sliced
    return keep


def daily_ladder_from_data(data, names, shares, asof: int):
    """Compute limit-up ladder for one trade date from preloaded bars."""
    sliced = _slice_asof(data, asof)
    rows = []
    for (m, code), bars in sliced.items():
        name = names.get(code, "")
        if not name:
            continue
        board, pct = board_of(m, code, name)
        if len(bars) < 6:
            continue
        limit_idx = []
        for i in range(1, len(bars)):
            prev = bars[i - 1][4]
            lp = limit_price(prev, pct)
            if abs(bars[i][4] - lp) < 0.005 and bars[i][4] > prev:
                limit_idx.append(i)
        if not limit_idx or limit_idx[-1] != len(bars) - 1:
            continue
        lb = 0
        for i in range(len(bars) - 1, 0, -1):
            if i in limit_idx:
                lb += 1
            else:
                break
        bar = bars[-1]
        prev = bars[-2][4]
        base = bars[len(bars) - 1 - lb][4]
        rows.append(
            {
                "date": latdate(asof),
                "lbts": lb,
                "code": code,
                "name": name,
                "market": m,
                "board": board,
                "limit_pct": float(pct * 100),
                "close": bar[4],
                "prev_close": prev,
                "pct_chg": round((bar[4] / prev - 1) * 100, 3),
                "limit_price": limit_price(prev, pct),
                "board_type": board_type(bar, limit_price(prev, pct)),
                "amount_wan": round(bar[5] / 1e4, 2),
                "float_mv_yi": round(shares[code] * 1e4 * bar[4] / 1e8, 2)
                if code in shares
                else "",
                "streak_chg_pct": round((bar[4] / base - 1) * 100, 2) if base else "",
                "fde": "",
                "first_zt_time": "",
                "last_zt_time": "",
                "break_count": "",
                "theme": "",
                "source": "lday",
            }
        )
    prev_day = prev_trade_date(sliced, asof)
    prev_total, prev_counts = 0, {}
    if prev_day:
        prev_total, prev_counts = day_counts(sliced, names, prev_day)
    groups = group_rows(rows, prev_counts, prev_total)
    return rows, groups, asof, prev_day


def daily_ladder(tdx, asof=None, lookback=90):
    data, latest = scan_daily(tdx, lookback=lookback)
    if asof is None:
        asof = latest
    names = read_names(tdx)
    shares = read_float_shares(tdx)
    return daily_ladder_from_data(data, names, shares, int(asof))


def list_trade_dates(
    data, start: int | None = None, end: int | None = None
) -> list[int]:
    dates = sorted({b[0] for bars in data.values() for b in bars})
    if start is not None:
        dates = [d for d in dates if d >= start]
    if end is not None:
        dates = [d for d in dates if d <= end]
    return dates


def _ymd_int(dt: datetime) -> int:
    return int(dt.strftime("%Y%m%d"))


def write_daily_outputs(
    out_dir, rows, groups, date, source, sector_rows=None, *, latest_alias=True
):
    out_dir = Path(out_dir)
    dated = out_dir / f"lianban_ladder_{date}.csv"
    write_csv(dated, rows, FIELDS)
    write_csv(
        out_dir / f"lianban_groups_{date}.csv",
        groups,
        ["lbts", "count", "promote_rate", "prev_denom", "stocks"],
    )
    write_summary(
        out_dir / f"lianban_summary_{date}.md",
        rows,
        groups,
        date,
        source,
        sector_rows,
    )
    if latest_alias:
        write_csv(out_dir / "lianban_ladder_latest.csv", rows, FIELDS)
    return str(dated)


def latdate(d):
    return datetime.strptime(str(d), "%Y%m%d").strftime("%Y-%m-%d")


def prev_trade_date(data, latest):
    ds = sorted({b[0] for v in data.values() for b in v if b[0] < latest})
    return ds[-1] if ds else 0


def day_counts(data, names, day):
    """统计某日各连板数家数与涨停总数。"""
    counts, total = defaultdict(int), 0
    for (m, code), bars in data.items():
        name = names.get(code, "")
        if not name:
            continue
        _board, pct = board_of(m, code, name)
        idx = None
        for i, b in enumerate(bars):
            if b[0] == day:
                idx = i
                break
        if idx is None or idx == 0:
            continue
        lp = limit_price(bars[idx - 1][4], pct)
        if not (abs(bars[idx][4] - lp) < 0.005 and bars[idx][4] > bars[idx - 1][4]):
            continue
        lb = 0
        for i in range(idx, 0, -1):
            plp = limit_price(bars[i - 1][4], pct)
            if abs(bars[i][4] - plp) < 0.005 and bars[i][4] > bars[i - 1][4]:
                lb += 1
            else:
                break
        counts[lb] += 1
        total += 1
    return total, counts


def group_rows(rows, prev_counts, prev_total):
    groups = defaultdict(list)
    for r in rows:
        groups[r["lbts"]].append(r)
    out = []
    for lb in sorted(groups, reverse=True):
        n = len(groups[lb])
        if lb == 1:
            rate = n / prev_total * 100 if prev_total else None
        else:
            denom = prev_counts.get(lb - 1, 0)
            rate = n / denom * 100 if denom else None
        out.append(
            {
                "lbts": lb,
                "count": n,
                "promote_rate": round(rate, 2) if rate is not None else "",
                "stocks": "、".join(
                    f"{r['name']}({r['code']})"
                    for r in sorted(groups[lb], key=lambda x: x["code"])
                ),
                "prev_denom": prev_total if lb == 1 else prev_counts.get(lb - 1, 0),
            }
        )
    return out


def read_json_gbk(path):
    with Path(path).open("rb") as f:
        raw = f.read()
    try:
        text = raw.decode("gbk")
    except UnicodeDecodeError:
        text = raw.decode("utf-8-sig")
    obj = json.loads(text)
    if isinstance(obj, list):
        obj = obj[0]
    return obj["colheader"], obj["data"]


def cache_ladder(tdx):
    """解析通达信云端缓存，返回 (个股天梯, 板块天梯, 日期YYYYMMDD)。"""
    names = read_names(tdx)
    cache_dir = Path(tdx) / "T0002" / "cloud_cache" / "list"
    zt_path = cache_dir / "func_zdtfx101_1.jsn"
    lb_path = cache_dir / "func_lbtt101_1.jsn"
    stock_rows, sector_rows, date = [], [], ""
    if zt_path.exists():
        h, data = read_json_gbk(zt_path)
        idx = {k: i for i, k in enumerate(h)}
        for r in data:
            if r[idx["ztlx"]] != "涨停":
                continue
            code = r[idx["$ZQDM"]]
            date = r[idx["ztrq"]]
            m = (
                "sh"
                if r[idx["$SC"]] == "1"
                else ("sz" if r[idx["$SC"]] == "0" else "bj")
            )
            stock_rows.append(
                {
                    "date": latdate(int(date)),
                    "lbts": int(r[idx["lbts"]] or 0),
                    "code": code,
                    "name": names.get(code, ""),
                    "market": m,
                    "board": "",
                    "limit_pct": "",
                    "close": "",
                    "prev_close": "",
                    "pct_chg": "",
                    "limit_price": "",
                    "board_type": r[idx["bx"]],
                    "amount_wan": "",
                    "float_mv_yi": "",
                    "streak_chg_pct": "",
                    "fde": "",
                    "first_zt_time": r[idx["ztsj1"]],
                    "last_zt_time": r[idx["ztsj2"]],
                    "break_count": r[idx["ztcs"]],
                    "theme": r[idx["yy"]],
                    "zt_count_total": r[idx["ztcs1"]],
                    "source": "tdx_cache",
                }
            )
        for row in stock_rows:
            if not row["name"]:
                row["name"] = names.get(row["code"], row["code"])
            row["board"], pct = board_of(row["market"], row["code"], row["name"])
            row["limit_pct"] = float(pct * 100)

    if lb_path.exists() and date:
        h, data = read_json_gbk(lb_path)
        idx = {k: i for i, k in enumerate(h)}
        for r in data:
            if r[idx["rq"]] != date:
                continue
            sector_rows.append(
                {
                    "date": latdate(int(r[idx["rq"]])),
                    "code": r[idx["$ZQDM"]],
                    "name": r[idx["mc"]].lstrip("*"),
                    "seal": r[idx["ztjs"]],
                    "break": r[idx["zbs"]],
                    "prev_board": r[idx["zrzt"]],
                    "lbts": r[idx["lbs"]],
                    "height": r[idx["lbgd"]],
                    "total_height": r[idx["hzgd"]],
                    "promote_rate": r[idx["lbjjl"]],
                }
            )
        sector_rows.sort(
            key=lambda s: (
                -(int(s["total_height"]) if s["total_height"] else 0),
                -(int(s["seal"]) if s["seal"] else 0),
                -(int(s["height"]) if s["height"] else 0),
            )
        )
    return stock_rows, sector_rows, date


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_summary(path, rows, groups, date, source, sectors=None):
    lines = [f"# 连板天梯 {latdate(int(date))}", ""]
    lines.append(f"- 数据来源：{source}")
    lines.append(
        f"- 涨停家数：{len(rows)}；最高连板：{groups[0]['lbts'] if groups else 0} 板"
    )
    lines.append("")
    lines.append("## 连板分组")
    lines.append("")
    lines.append("| 连板数 | 家数 | 晋级率 | 股票 |")
    lines.append("|---|---|---|---|")
    for g in groups:
        pr = f"{g['promote_rate']}%" if g["promote_rate"] != "" else "—"
        lines.append(f"| {g['lbts']} | {g['count']} | {pr} | {g['stocks']} |")
    if sectors:
        lines += [
            "",
            "## 概念/行业连板排行（前15）",
            "",
            "| 板块 | 封板 | 炸板 | 昨板 | 连板 | 高度 | 总高 | 晋级率 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for s in sectors[:15]:
            lines.append(
                f"| {s['name']} | {s['seal']} | {s['break']} | {s['prev_board']} | "
                f"{s['lbts']} | {s['height']} | {s['total_height']} | "
                f"{s['promote_rate']} |"
            )
    lines += [
        "",
        "## 字段与口径",
        "",
        "- `lbts`：连板数，连续涨停交易日数量（含最新交易日）。",
        "- `board_type`：一字板/T字板/换手板（缓存源直接给出；日线源由开高低收推断）。",
        "- `first_zt_time`/`last_zt_time`：首次/最后封板时间，精度到分钟（缓存源）。",
        "- `break_count`：炸板次数（缓存源）。",
        "- `theme`：涨停题材/原因（缓存源）。",
        "- `fde`：封单额——通达信本地文件不落盘，需盘中 Level-1 买一量，离线无法还原。",
        "",
    ]
    with Path(path).open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))


FIELDS = [
    "date",
    "lbts",
    "code",
    "name",
    "market",
    "board",
    "limit_pct",
    "close",
    "prev_close",
    "pct_chg",
    "limit_price",
    "board_type",
    "amount_wan",
    "float_mv_yi",
    "streak_chg_pct",
    "fde",
    "first_zt_time",
    "last_zt_time",
    "break_count",
    "theme",
    "source",
]
SECTOR_FIELDS = [
    "date",
    "code",
    "name",
    "seal",
    "break",
    "prev_board",
    "lbts",
    "height",
    "total_height",
    "promote_rate",
]


def print_ladder(rows, groups, title):
    del rows
    print(f"\n== {title} ==")
    for g in groups:
        pr = f"{g['promote_rate']}%" if g["promote_rate"] != "" else "—"
        print(f"[{g['lbts']}板] 共{g['count']}只 晋级率{pr}  {g['stocks'][:120]}")


def run_daily_range(
    tdx: str, out_dir: str, *, start: int, end: int, lookback: int = 120
) -> int:
    """Scan vipdoc once, emit ladder CSV/MD for every trade day in ``[start, end]``."""
    print(f"[range] scanning vipdoc lookback={lookback} …")
    data, latest = scan_daily(tdx, lookback=lookback)
    names = read_names(tdx)
    shares = read_float_shares(tdx)
    dates = list_trade_dates(data, start=start, end=min(end, latest))
    if not dates:
        print(f"FAIL: 区间 {start}-{end} 无交易日（vipdoc latest={latest}）")
        return 2
    print(f"[range] {len(dates)} 个交易日：{dates[0]} → {dates[-1]}")
    source = "通达信日线 lday 计算"
    for i, day in enumerate(dates, 1):
        rows, groups, asof, prev_day = daily_ladder_from_data(data, names, shares, day)
        rows = sorted(rows, key=lambda r: (-r["lbts"], r["code"]))
        dated = write_daily_outputs(
            out_dir,
            rows,
            groups,
            str(asof),
            source,
            latest_alias=(i == len(dates)),
        )
        prev_label = latdate(prev_day) if prev_day else "—"
        print(
            f"[{i}/{len(dates)}] {latdate(asof)}  "
            f"涨停 {len(rows)} 只 / {len(groups)} 组  "
            f"昨={prev_label}  -> {Path(dated).name}"
        )
    # 合并近一个月个股明细
    merged = []
    for day in dates:
        path = Path(out_dir) / f"lianban_ladder_{day}.csv"
        if not path.exists():
            continue
        with path.open(encoding="utf-8-sig", newline="") as f:
            merged.extend(list(csv.DictReader(f)))
    if merged:
        write_csv(Path(out_dir) / "lianban_ladder_range.csv", merged, FIELDS)
        print(f"[range] 合并明细 lianban_ladder_range.csv  rows={len(merged)}")
    return 0


def _run_requested_range(args) -> int:
    end = int(args.to_date) if args.to_date else _ymd_int(datetime.now())
    if args.from_date:
        start = int(args.from_date)
    elif args.days > 0:
        start = _ymd_int(datetime.now() - timedelta(days=args.days))
    else:
        start = end
    return run_daily_range(args.tdx, args.out, start=start, end=end)


def _select_mode(mode, cache_rows, daily_date, cache_date) -> str:
    if mode != "auto":
        return mode
    if cache_rows and (not daily_date or int(cache_date) >= daily_date):
        return "cache"
    return "daily"


def main(argv=None):
    ap = argparse.ArgumentParser(description="通达信本地连板天梯")
    ap.add_argument("--tdx", default=DEFAULT_TDX)
    ap.add_argument(
        "--out",
        default=str(Path(__file__).parent / ".." / "outputs" / "lianban"),
    )
    ap.add_argument("--date", default="", help="YYYYMMDD，仅 daily 单日模式")
    ap.add_argument(
        "--days",
        type=int,
        default=0,
        help="按自然日回溯 N 天的全部交易日批量导出（daily 模式）",
    )
    ap.add_argument("--from-date", default="", help="区间起点 YYYYMMDD（daily）")
    ap.add_argument("--to-date", default="", help="区间终点 YYYYMMDD（daily）")
    ap.add_argument("--mode", choices=["auto", "cache", "daily"], default="auto")
    args = ap.parse_args(argv)
    Path(args.out).mkdir(parents=True, exist_ok=True)

    # 近 N 天 / 显式区间 → 批量 daily
    if args.days > 0 or args.from_date or args.to_date:
        return _run_requested_range(args)

    cache_rows, sector_rows, cache_date = cache_ladder(args.tdx)
    daily_rows, daily_groups, daily_date, prev_day = daily_ladder(
        args.tdx,
        int(args.date) if args.date else None,
    )

    mode = _select_mode(args.mode, cache_rows, daily_date, cache_date)

    if mode == "cache":
        rows = sorted(cache_rows, key=lambda r: (-r["lbts"], r["code"]))
        groups = group_rows(rows, defaultdict(int), 0)
        date = cache_date
        source = "通达信云端缓存 func_zdtfx101_1.jsn（个股涨停分析）"
        print_ladder(rows, groups, f"通达信缓存（{latdate(int(date))}）")
    else:
        rows = sorted(daily_rows, key=lambda r: (-r["lbts"], r["code"]))
        groups = daily_groups
        date = str(daily_date)
        source = "通达信日线 lday 计算"
        prev_label = latdate(prev_day) if prev_day else "—"
        print_ladder(
            rows,
            groups,
            f"日线计算（{latdate(daily_date)}，上一交易日 {prev_label}）",
        )

    dated = write_daily_outputs(args.out, rows, groups, date, source, sector_rows)
    if sector_rows and cache_date:
        write_csv(
            Path(args.out) / f"concept_ladder_{cache_date}.csv",
            sector_rows,
            SECTOR_FIELDS,
        )
    if (
        mode == "cache"
        and daily_rows
        and daily_date
        and cache_date
        and daily_date < int(cache_date)
    ):
        write_csv(
            Path(args.out) / f"lianban_ladder_daily_{daily_date}.csv",
            sorted(daily_rows, key=lambda r: (-r["lbts"], r["code"])),
            FIELDS,
        )
    print(f"\n已输出：{dated}")
    print(f"共 {len(rows)} 只，{len(groups)} 个连板分组；数据日期 {date}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
