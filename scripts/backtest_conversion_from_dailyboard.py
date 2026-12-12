"""近 1 个月主线批研评分板 → 转换池标的 → tdx_conversion_multi 组合回测。

用法:
  python -u scripts/backtest_conversion_from_dailyboard.py
  python -u scripts/backtest_conversion_from_dailyboard.py --top 20 --no-update-pool

NOT_REAL_INTENT；研究回测，不构成买卖建议。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BOARD_DIR = ROOT / "outputs" / "research_daily"
OUT_JSON = ROOT / "outputs" / "theme_path_vote" / "conversion_dailyboard_bt.json"
OUT_MD = ROOT / "outputs" / "theme_path_vote" / "conversion_dailyboard_bt.md"
POOL_ID = "52f5f8b135"


def _ymd_stem(d: date) -> str:
    return d.strftime("%Y%m%d")


def collect_symbols(*, days: int = 31, top: int = 30) -> dict[str, Any]:
    cutoff = (date.today() - timedelta(days=days)).strftime("%Y%m%d")
    # 会话锚定：评分板最新日为 2026-12-09 量级
    files = sorted(p for p in BOARD_DIR.glob("????????.json") if p.stem >= cutoff)
    if not files:
        files = sorted(BOARD_DIR.glob("????????.json"))[-20:]
    picked: Counter[str] = Counter()
    names: dict[str, str] = {}
    asofs: list[str] = []
    for path in files:
        board = json.loads(path.read_text(encoding="utf-8"))
        asof = str(board.get("asof") or path.stem)
        asofs.append(asof[:10])
        items = list(board.get("items") or [])
        for row in items:
            sym = str(row.get("symbol") or "")[-6:]
            if len(sym) != 6 or not sym.isdigit():
                continue
            names[sym] = str(row.get("name") or names.get(sym) or sym)
            if row.get("hitrate_focus") or row.get("hitrate_streak3_sweet"):
                picked[sym] += 2
        ranked = sorted(
            [x for x in items if x.get("composite") is not None],
            key=lambda z: float(z["composite"]),
            reverse=True,
        )[:5]
        for row in ranked:
            sym = str(row.get("symbol") or "")[-6:]
            if len(sym) != 6:
                continue
            picked[sym] += 1
            names[sym] = str(row.get("name") or names.get(sym) or sym)
    symbols = [s for s, _ in picked.most_common(top)]
    return {
        "symbols": symbols,
        "names": {s: names.get(s, s) for s in symbols},
        "scores": {s: int(picked[s]) for s in symbols},
        "board_files": [p.name for p in files],
        "asof_from": asofs[0] if asofs else None,
        "asof_to": asofs[-1] if asofs else None,
        "n_boards": len(files),
    }


def update_pool(symbols: list[str], *, item_id: str = POOL_ID) -> dict[str, Any]:
    from quant.backtest.strategies import conversion_pool as cp

    row = cp.get_item(item_id)
    if row is None:
        raise SystemExit(f"conversion pool item not found: {item_id}")
    row = dict(row)
    row["symbols"] = list(symbols)
    row["status"] = "active"
    tags = list(row.get("tags") or [])
    if "dailyboard_1m" not in tags:
        tags.append("dailyboard_1m")
    row["tags"] = tags
    row["desc"] = (
        (row.get("desc") or "")
        + f"｜近1月评分板选股 {len(symbols)} 只回测绑定"
    ).strip("｜")
    return cp.upsert_item(row)


def _slice_nav(nav: list[dict[str, Any]], start: str) -> list[dict[str, Any]]:
    out = [r for r in nav if str(r.get("date") or "")[:10] >= start[:10]]
    return out or list(nav)


def _metrics_from_nav(nav: list[dict[str, Any]]) -> dict[str, Any]:
    if len(nav) < 2:
        return {"n": len(nav)}
    vals = []
    for r in nav:
        v = r.get("equity")
        if v is None:
            v = r.get("nav")
        if v is None:
            v = r.get("value")
        try:
            vals.append(float(v))
        except (TypeError, ValueError):
            continue
    if len(vals) < 2 or vals[0] <= 0:
        return {"n": len(vals)}
    rets = [vals[i] / vals[i - 1] - 1.0 for i in range(1, len(vals))]
    total = vals[-1] / vals[0] - 1.0
    peak = vals[0]
    max_dd = 0.0
    for v in vals:
        peak = max(peak, v)
        if peak > 0:
            max_dd = min(max_dd, v / peak - 1.0)
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / max(len(rets) - 1, 1)
    vol = var**0.5
    sharpe = (mean / vol * (252**0.5)) if vol > 1e-12 else None
    return {
        "n": len(vals),
        "start": str(nav[0].get("date") or "")[:10],
        "end": str(nav[-1].get("date") or "")[:10],
        "total_return": round(total, 4),
        "max_drawdown": round(max_dd, 4),
        "sharpe": None if sharpe is None else round(sharpe, 3),
        "start_equity": round(vals[0], 2),
        "end_equity": round(vals[-1], 2),
    }


def _prune_and_align(
    bars_map: dict[str, list[dict[str, Any]]],
    *,
    min_bars: int = 120,
    min_coverage: float = 0.92,
) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    """丢缺历严重标的，再按日期交集对齐（组合引擎要求同日历）。"""
    from quant.analysis.theme_path_series import align_bar_paths

    cleaned = {
        k: v
        for k, v in bars_map.items()
        if isinstance(v, list) and len(v) >= min_bars
    }
    dropped: list[str] = [k for k in bars_map if k not in cleaned]
    if len(cleaned) < 2:
        dates, aligned = align_bar_paths(cleaned)
        return aligned, dropped + [k for k, v in aligned.items() if len(v) < min_bars]

    # 以最长序列为参照日历
    ref_sid = max(cleaned, key=lambda s: len(cleaned[s]))
    ref_dates = {str(b.get("date") or "")[:10] for b in cleaned[ref_sid]}
    ref_dates.discard("")
    kept: dict[str, list[dict[str, Any]]] = {}
    for sid, bars in cleaned.items():
        ds = {str(b.get("date") or "")[:10] for b in bars}
        ds.discard("")
        cov = len(ds & ref_dates) / max(len(ref_dates), 1)
        if cov >= min_coverage:
            kept[sid] = bars
        else:
            dropped.append(sid)
    dates, aligned = align_bar_paths(kept)
    final: dict[str, list[dict[str, Any]]] = {}
    for sid, bars in aligned.items():
        if len(bars) >= min_bars:
            final[sid] = bars
        else:
            dropped.append(sid)
    return final, dropped


def run_backtest(symbols: list[str], *, start: str, end: str, cash: float) -> dict[str, Any]:
    from quant.backtest.strategies.adapters import make_entry, make_exit, make_overlay
    from quant.backtest.strategies.risk.atr_stop import apply_atr_stop
    from quant.backtest.strategies.spec import StrategySpec
    from quant.services import BacktestService

    entry_params = {
        "execution_lag": 1,
        "require_accum_gate": 1,
        "accum_streak_min": 2,
        "accum_mrs_min": 1.0,
        "min_bars": 120,
        "price_lo": 4.0,
        "price_hi": 35.0,
    }
    entry = make_entry(
        "tdx_conversion_multi",
        entry_params,
        name="tdx_conversion_multi",
        min_history=120,
        private_exits=(make_exit("ma_cross", {"short": 5, "long": 20}, name="ma_exit"),),
    )
    spec = StrategySpec(
        name="通达信转换·评分板1月",
        style="event",
        entries=(entry,),
        overlays=(make_overlay(apply_atr_stop, {"atr_period": 14, "multiplier": 2.0}, name="atr"),),
        cash=cash,
    )
    cfg = {
        "engine_version": "portfolio",
        "data_source": "stockdb",
        "start": start,
        "end": end,
        "cash": cash,
        "fee_rate": 0.0003,
        "slippage_rate": 0.001,
        "max_position_pct": 0.25,
        "strategy_name": "转换池·评分板近1月",
        "strategy_id": f"conversion_pool:{POOL_ID}",
        "portfolio": {
            "codes": symbols,
            "mode": "equal_weight",
            "spec": spec,
            "lot_size": 100,
        },
        "submit_to_store": False,
    }

    svc = BacktestService()
    # 组合引擎要求全标的同日历；取数后对齐再跑
    orig_prepare = svc._prepare_portfolio_run

    def _prepare_aligned(app: Any, config: dict[str, Any], run_id_prefix: str) -> dict[str, Any]:
        prepared = orig_prepare(app, config, run_id_prefix)
        aligned, dropped = _prune_and_align(dict(prepared.get("bars_map") or {}))
        if len(aligned) < 1:
            from quant.exceptions import ConfigurationError

            raise ConfigurationError(
                f"对齐后无可用标的（dropped={dropped[:12]}…）"
            )
        prepared["bars_map"] = aligned
        prepared["codes"] = list(aligned.keys())
        prepared["port"] = dict(prepared.get("port") or {})
        prepared["port"]["codes"] = list(aligned.keys())
        prepared["align_dropped"] = dropped
        prepared["align_n"] = len(aligned)
        print(
            f"aligned codes={len(aligned)} dropped={len(dropped)} "
            f"bars={len(next(iter(aligned.values())))}"
        )
        if dropped[:8]:
            print("dropped sample:", ", ".join(dropped[:8]))
        return prepared

    svc._prepare_portfolio_run = _prepare_aligned  # type: ignore[method-assign]
    result = svc.run(cfg)
    return result if isinstance(result, dict) else {"raw": result}


def _write_report(payload: dict[str, Any]) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    uni = payload.get("universe") or {}
    full = payload.get("metrics_full") or {}
    month = payload.get("metrics_1m") or {}
    lines = [
        "# 转换池 · 近1月评分板选股回测",
        "",
        f"- 评分板区间：`{uni.get('asof_from')}` → `{uni.get('asof_to')}`（{uni.get('n_boards')} 份）",
        f"- 标的数：{len(uni.get('symbols') or [])}",
        f"- 策略：`tdx_conversion_multi` + 建仓代理门控 + `ma_cross` 退出 + ATR 止损",
        f"- 回测窗：`{payload.get('bt_start')}` → `{payload.get('bt_end')}` · 源 `{payload.get('data_source')}`",
        f"- intent：`NOT_REAL_INTENT`",
        "",
        "## 全样本指标",
        "",
        f"- 收益：{full.get('total_return')}",
        f"- 最大回撤：{full.get('max_drawdown')}",
        f"- Sharpe：{full.get('sharpe')}",
        f"- 权益：{full.get('start_equity')} → {full.get('end_equity')}（n={full.get('n')}）",
        "",
        "## 近1月切片",
        "",
        f"- 收益：{month.get('total_return')}",
        f"- 最大回撤：{month.get('max_drawdown')}",
        f"- Sharpe：{month.get('sharpe')}",
        f"- 区间：{month.get('start')} → {month.get('end')}",
        "",
        "## 标的",
        "",
    ]
    names = uni.get("names") or {}
    scores = uni.get("scores") or {}
    for s in uni.get("symbols") or []:
        lines.append(f"- `{s}` {names.get(s, '')} · pick_score={scores.get(s)}")
    err = payload.get("error")
    if err:
        lines.extend(["", "## 错误", "", f"```\n{err}\n```"])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=31)
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--start", default="2026-05-01", help="含信号预热的取数起点")
    ap.add_argument("--end", default=None)
    ap.add_argument("--cash", type=float, default=1_000_000.0)
    ap.add_argument("--no-update-pool", action="store_true")
    ap.add_argument("--month-start", default=None, help="近1月切片起点，默认评分板 asof_from")
    args = ap.parse_args()

    uni = collect_symbols(days=args.days, top=args.top)
    symbols = list(uni["symbols"])
    if not symbols:
        print("no symbols from dailyboard", file=sys.stderr)
        return 2
    print(f"universe n={len(symbols)} boards={uni['n_boards']} {uni['asof_from']}→{uni['asof_to']}")
    print("symbols:", ", ".join(f"{s}:{uni['names'].get(s)}" for s in symbols[:12]), "...")

    if not args.no_update_pool:
        updated = update_pool(symbols)
        print("pool updated", updated.get("id"), "n_sym", len(updated.get("symbols") or []))

    end = args.end or date.today().isoformat()
    payload: dict[str, Any] = {
        "ok": False,
        "intent_flag": "NOT_REAL_INTENT",
        "universe": uni,
        "bt_start": args.start,
        "bt_end": end,
        "pool_id": POOL_ID,
    }
    try:
        result = run_backtest(symbols, start=args.start, end=end, cash=args.cash)
        payload["ok"] = True
        payload["data_source"] = result.get("data_source")
        payload["run_id"] = result.get("id") or result.get("run_id")
        payload["engine_metrics"] = result.get("metrics")
        nav = list(result.get("nav") or [])
        payload["metrics_full"] = _metrics_from_nav(nav)
        month_start = args.month_start or uni.get("asof_from") or "2026-11-09"
        payload["metrics_1m"] = _metrics_from_nav(_slice_nav(nav, str(month_start)))
        payload["n_trades"] = len(result.get("trades") or [])
        # 精简 trades 摘要
        trades = result.get("trades") or []
        by_sid: Counter[str] = Counter()
        for t in trades:
            by_sid[str(t.get("security_id") or t.get("code") or "?")] += 1
        payload["trades_by_sid"] = dict(by_sid.most_common(20))
        if result.get("error"):
            payload["error"] = result.get("error")
            payload["ok"] = False
    except Exception as exc:
        payload["error"] = f"{type(exc).__name__}: {exc}"
        print("BACKTEST FAIL", payload["error"], file=sys.stderr)

    _write_report(payload)
    print("wrote", OUT_MD)
    print("wrote", OUT_JSON)
    if payload.get("ok"):
        print("FULL", payload.get("metrics_full"))
        print("1M  ", payload.get("metrics_1m"))
        print("trades", payload.get("n_trades"), payload.get("trades_by_sid"))
    return 0 if payload.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
