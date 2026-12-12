#!/usr/bin/env python3
"""从本机 StockDB 拉取宽基/指数 ETF 日K，落盘并与在线（新浪）核对。

依据 StockDB AI 策略文档：本地 ``127.0.0.1:7899`` / ``gp.get`` 同源数据，
Python 侧走 ``quant.data.providers.stockdb_local``（``rd.vals("日k")``）。

落盘目录：``home/data/etf_stockdb/``
NOT_REAL_INTENT。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant.analysis.capital_flow import load_universe, universe_code_index
from quant.data.providers.stockdb_local import (
    preflight,
    read_moneyflow_days,
    read_stockdb_bars,
)

DEFAULT_STORE = ROOT / "home" / "data" / "etf_stockdb"
INTENT = "NOT_REAL_INTENT"


def _f(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if v != v:  # NaN
        return None
    return v


def _ymd(d: Any) -> str:
    s = str(d or "").strip().replace("/", "-")
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return s[:10]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def fetch_online_bars(code: str, exchange: str, start: str, end: str) -> list[dict[str, Any]]:
    """新浪 ETF 日K（与 capital_flow 净值兜底同源）。"""
    import akshare as ak

    ex = (exchange or "").upper() or ("SH" if code.startswith(("5", "6", "9")) else "SZ")
    sym = ("sh" if ex == "SH" else "sz") + code
    try:
        df = ak.fund_etf_hist_sina(symbol=sym)
    except Exception as exc:
        return [{"_error": str(exc)}]
    if df is None or getattr(df, "empty", True):
        return []
    out: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        d = _ymd(r.get("date"))
        if not d or d < start or d > end:
            continue
        out.append(
            {
                "date": d,
                "open": _f(r.get("open")),
                "high": _f(r.get("high")),
                "low": _f(r.get("low")),
                "close": _f(r.get("close")),
                "volume": _f(r.get("volume")),
                "amount": _f(r.get("amount")),
                "source": "sina",
                "code": code,
            }
        )
    return out


def reconcile_bars(
    stockdb: list[dict[str, Any]],
    online: list[dict[str, Any]],
    *,
    close_tol: float = 0.015,
    vol_tol: float = 0.08,
) -> dict[str, Any]:
    """按 date 对齐 close/volume；容差相对比例。"""
    sd = {str(r.get("date")): r for r in stockdb if r.get("date") and not r.get("_error")}
    od = {str(r.get("date")): r for r in online if r.get("date") and not r.get("_error")}
    common = sorted(set(sd) & set(od))
    only_s = sorted(set(sd) - set(od))
    only_o = sorted(set(od) - set(sd))
    close_mismatch: list[dict[str, Any]] = []
    vol_mismatch: list[dict[str, Any]] = []
    close_ok = 0
    vol_ok = 0
    for d in common:
        a, b = sd[d], od[d]
        ca, cb = _f(a.get("close")), _f(b.get("close"))
        va, vb = _f(a.get("volume")), _f(b.get("volume"))
        if ca is None or cb is None or cb == 0:
            close_mismatch.append({"date": d, "stockdb": ca, "online": cb, "reason": "null"})
        else:
            rel = abs(ca - cb) / abs(cb)
            if rel <= close_tol:
                close_ok += 1
            else:
                close_mismatch.append(
                    {"date": d, "stockdb": ca, "online": cb, "rel": round(rel, 6)}
                )
        if va is None or vb is None or vb == 0:
            vol_mismatch.append({"date": d, "stockdb": va, "online": vb, "reason": "null_or_zero"})
        else:
            # 量纲可能差 100（手/股）；先比相对，再试 ×100
            rel = abs(va - vb) / abs(vb)
            rel100 = abs(va - vb * 100) / abs(vb * 100) if vb else 1.0
            rel001 = abs(va * 100 - vb) / abs(vb) if vb else 1.0
            best = min(rel, rel100, rel001)
            if best <= vol_tol:
                vol_ok += 1
            else:
                vol_mismatch.append(
                    {
                        "date": d,
                        "stockdb": va,
                        "online": vb,
                        "rel": round(rel, 6),
                        "rel_vs_online_x100": round(rel100, 6),
                    }
                )
    n = len(common) or 1
    return {
        "common_n": len(common),
        "only_stockdb_n": len(only_s),
        "only_online_n": len(only_o),
        "only_stockdb_sample": only_s[-5:],
        "only_online_sample": only_o[-5:],
        "close_match_n": close_ok,
        "close_match_rate": round(close_ok / n, 4),
        "close_mismatch_n": len(close_mismatch),
        "close_mismatch_sample": close_mismatch[:8],
        "volume_match_n": vol_ok,
        "volume_match_rate": round(vol_ok / n, 4),
        "volume_mismatch_n": len(vol_mismatch),
        "volume_mismatch_sample": vol_mismatch[:8],
        "close_tol": close_tol,
        "vol_tol": vol_tol,
    }


def probe_moneyflow(code: str, dates: list[str]) -> dict[str, Any]:
    try:
        rows = read_moneyflow_days(code, dates=dates)
    except Exception as exc:
        return {"ok": False, "error": str(exc), "n": 0}
    return {"ok": True, "n": len(rows or []), "sample": (rows or [])[:2]}


def sync_one(
    code: str,
    meta: dict[str, Any],
    *,
    start: str,
    end: str,
    store: Path,
    sleep_s: float,
) -> dict[str, Any]:
    name = str(meta.get("name") or code)
    exchange = str(meta.get("exchange") or "")
    result: dict[str, Any] = {
        "code": code,
        "name": name,
        "exchange": exchange,
        "category_id": meta.get("category_id"),
        "category_name": meta.get("category_name"),
    }
    try:
        sdb = read_stockdb_bars(code, start=start, end=end, fq="")
    except Exception as exc:
        sdb = []
        result["stockdb_error"] = str(exc)
    result["stockdb_n"] = len(sdb)
    _write_json(store / "stockdb" / f"{code}.json", {
        "code": code,
        "name": name,
        "source": "stockdb",
        "start": start,
        "end": end,
        "n": len(sdb),
        "bars": sdb,
        "intent_flag": INTENT,
    })

    online = fetch_online_bars(code, exchange, start, end)
    if online and online[0].get("_error"):
        result["online_error"] = online[0]["_error"]
        online = []
    result["online_n"] = len(online)
    _write_json(store / "online" / f"{code}.json", {
        "code": code,
        "name": name,
        "source": "sina",
        "start": start,
        "end": end,
        "n": len(online),
        "bars": online,
        "intent_flag": INTENT,
    })

    rec = reconcile_bars(sdb, online)
    result["reconcile"] = rec
    _write_json(store / "reconcile" / f"{code}.json", {
        "code": code,
        "name": name,
        "start": start,
        "end": end,
        **rec,
        "intent_flag": INTENT,
    })

    # 资金流：多数 ETF 在 StockDB 无表
    d8s = [d.replace("-", "") for d in sorted({str(r.get("date")) for r in sdb if r.get("date")})[-5:]]
    mf = probe_moneyflow(code, d8s) if d8s else {"ok": False, "n": 0, "error": "no_bars"}
    result["moneyflow"] = mf
    time.sleep(sleep_s)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="Sync ETF bars from StockDB + reconcile online")
    ap.add_argument("--days", type=int, default=60, help="回溯自然日（默认 60）")
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--store", default=str(DEFAULT_STORE))
    ap.add_argument("--sleep", type=float, default=0.25)
    ap.add_argument("--codes", default="", help="逗号分隔，空=universe 全量")
    args = ap.parse_args()

    end = args.end or date.today().isoformat()
    start = args.start or (date.today() - timedelta(days=int(args.days))).isoformat()
    store = Path(args.store)
    store.mkdir(parents=True, exist_ok=True)
    (store / "stockdb").mkdir(exist_ok=True)
    (store / "online").mkdir(exist_ok=True)
    (store / "reconcile").mkdir(exist_ok=True)

    pf = preflight(force=True)
    if not pf.get("ok"):
        print(json.dumps({"ok": False, "preflight": pf}, ensure_ascii=False, indent=2))
        return 2

    idx = universe_code_index(load_universe())
    if args.codes.strip():
        want = {c.strip().zfill(6)[-6:] for c in args.codes.split(",") if c.strip()}
        idx = {k: v for k, v in idx.items() if k in want}

    rows: list[dict[str, Any]] = []
    for code in sorted(idx):
        print(f"sync {code} …", flush=True)
        rows.append(
            sync_one(
                code,
                idx[code],
                start=start,
                end=end,
                store=store,
                sleep_s=float(args.sleep),
            )
        )

    close_rates = [r["reconcile"]["close_match_rate"] for r in rows if r.get("reconcile")]
    vol_rates = [r["reconcile"]["volume_match_rate"] for r in rows if r.get("reconcile")]
    mf_empty = sum(1 for r in rows if (r.get("moneyflow") or {}).get("n", 0) == 0)
    summary = {
        "ok": True,
        "intent_flag": INTENT,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "store": str(store),
        "start": start,
        "end": end,
        "preflight": {
            "ok": pf.get("ok"),
            "host": pf.get("host"),
            "port": pf.get("port"),
            "hint": pf.get("hint"),
        },
        "doc_ref": "http://a.123128.xyz/docs/AI策略界面开发接口文档.md",
        "n_codes": len(rows),
        "avg_close_match_rate": round(sum(close_rates) / len(close_rates), 4) if close_rates else None,
        "avg_volume_match_rate": round(sum(vol_rates) / len(vol_rates), 4) if vol_rates else None,
        "moneyflow_empty_n": mf_empty,
        "notes": [
            "StockDB 日K 经 rd.vals('日k')，对应文档 gp.get frequency=1d",
            "在线对照：ak.fund_etf_hist_sina（收盘/量）",
            "ETF 资金流表在本机 StockDB 常为空——缺口记入 moneyflow，不填假 0",
            "成交量单位可能差 100（手/股），核对已尝试 ×100 容差",
        ],
        "items": rows,
    }
    _write_json(store / "summary.json", summary)

    # markdown audit
    lines = [
        "# ETF StockDB × 在线核对报告",
        "",
        f"- 生成：{summary['generated_at']}",
        f"- 区间：{start} ~ {end}",
        f"- 标的数：{len(rows)}",
        f"- 收盘价平均吻合率：{summary['avg_close_match_rate']}",
        f"- 成交量平均吻合率（含量纲容差）：{summary['avg_volume_match_rate']}",
        f"- 资金流空表只数：{mf_empty}/{len(rows)}",
        f"- StockDB：{pf.get('host')}:{pf.get('port')} · {pf.get('hint')}",
        "",
        "| 代码 | 名称 | SDB条数 | 在线条数 | 收盘吻合 | 量吻合 | 资金流 |",
        "|------|------|---------|----------|----------|--------|--------|",
    ]
    for r in rows:
        rec = r.get("reconcile") or {}
        mf = r.get("moneyflow") or {}
        lines.append(
            f"| {r['code']} | {r.get('name','')} | {r.get('stockdb_n')} | {r.get('online_n')} "
            f"| {rec.get('close_match_rate')} | {rec.get('volume_match_rate')} "
            f"| {mf.get('n', 0)} |"
        )
    lines.extend(["", "## 说明", ""])
    lines.extend(f"- {n}" for n in summary["notes"])
    md = store / "AUDIT.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "store": str(store),
                "n": len(rows),
                "avg_close_match_rate": summary["avg_close_match_rate"],
                "avg_volume_match_rate": summary["avg_volume_match_rate"],
                "moneyflow_empty_n": mf_empty,
                "audit": str(md),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
