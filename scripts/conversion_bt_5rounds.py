"""转换池 · 近1月评分板：专家诊断后 5 轮改参/改码对比回测。

基准问题（R0）：
- 30 票过散 → 资金稀释 + 过频交易（179 笔）
- 退出用 MA5/20 对事件信号偏慢；无明确短持纪律
- 无资金时 soft not_climax 过宽
- 用 11 月底板选出的票回测 5–12 月 = 选股前视偏误；近板切片才是诚实窗

目标：提高近板期切片与全样本的风险调整收益（不保证盈利，NOT_REAL_INTENT）。

用法:
  python -u scripts/conversion_bt_5rounds.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.backtest_conversion_from_dailyboard import (  # noqa: E402
    _metrics_from_nav,
    _prune_and_align,
    _slice_nav,
    collect_symbols,
    update_pool,
)

OUT_DIR = ROOT / "outputs" / "theme_path_vote"
OUT_JSON = OUT_DIR / "conversion_bt_5rounds.json"
OUT_MD = OUT_DIR / "conversion_bt_5rounds.md"
POOL_ID = "52f5f8b135"


def apply_max_hold(
    bars: list[dict[str, float]],
    signals_in: list[float],
    params: dict[str, Any] | None = None,
) -> list[float]:
    """持仓满 N 根强制 -1（研究 overlay，≠真实止盈）。"""
    p = params or {}
    max_hold = max(int(p.get("max_hold_bars", 5)), 1)
    n = len(signals_in)
    out = [float(x) for x in signals_in]
    held = 0
    for i in range(n):
        s = out[i]
        if held <= 0:
            if s > 0:
                held = 1
            continue
        held += 1
        if s < 0:
            held = 0
            continue
        if held > max_hold:
            out[i] = -1.0
            held = 0
    return out


def _select_symbols(uni: dict[str, Any], mode: str) -> list[str]:
    symbols = list(uni.get("symbols") or [])
    scores = dict(uni.get("scores") or {})
    if mode == "top30":
        return symbols[:30]
    if mode == "top10":
        return symbols[:10]
    if mode == "score_ge2":
        return [s for s in symbols if int(scores.get(s, 0)) >= 2]
    if mode == "top5":
        return symbols[:5]
    if mode == "focus_like":
        # pick_score>=2 优先，不足则补 top10
        core = [s for s in symbols if int(scores.get(s, 0)) >= 2]
        if len(core) >= 5:
            return core
        return symbols[:10]
    return symbols[:10]


# 诊断：本样本上 sig6/sig7≈0，真实成交来自 sig8/sig9/sig10；
# 旧 soft=not_climax 会二次误杀「放量」日。改用 allow + 保留有效信号。
ROUNDS: list[dict[str, Any]] = [
    {
        "id": "R0_baseline",
        "thesis": "原报告基准：30票全信号+慢退出（对照）",
        "universe": "top30",
        "entry": {
            "execution_lag": 1,
            "require_accum_gate": 1,
            "accum_soft_mode": "allow",
            "min_bars": 120,
            "enable_sig2": 1,
            "enable_sig6": 1,
            "enable_sig7": 1,
            "enable_sig8": 1,
            "enable_sig9": 1,
            "enable_sig10": 1,
        },
        "exit_ma": {"short": 5, "long": 20},
        "atr": {"atr_period": 14, "multiplier": 2.0},
        "max_hold_bars": None,
        "max_position_pct": 0.25,
        "cash_buffer": 1.0,
    },
    {
        "id": "R1_concentrate",
        "thesis": "top10集中；保留有效信号8/9/10；关掉空信号2/6/7；快退出",
        "universe": "top10",
        "entry": {
            "execution_lag": 1,
            "require_accum_gate": 1,
            "accum_soft_mode": "allow",
            "min_bars": 120,
            "enable_sig2": 0,
            "enable_sig6": 0,
            "enable_sig7": 0,
            "enable_sig8": 1,
            "enable_sig9": 1,
            "enable_sig10": 1,
            "price_hi": 80.0,
        },
        "exit_ma": {"short": 3, "long": 12},
        "atr": {"atr_period": 14, "multiplier": 2.0},
        "max_hold_bars": None,
        "max_position_pct": 0.35,
        "cash_buffer": 1.0,
    },
    {
        "id": "R2_short_hold",
        "thesis": "短持max_hold=5 + 紧ATR；天量偏弱仍否决(close_loc)",
        "universe": "top10",
        "entry": {
            "execution_lag": 1,
            "require_accum_gate": 1,
            "accum_soft_mode": "allow",
            "accum_climax_vol_z": 2.0,
            "accum_close_loc_min": 0.40,
            "min_bars": 120,
            "enable_sig2": 0,
            "enable_sig6": 0,
            "enable_sig7": 0,
            "enable_sig8": 1,
            "enable_sig9": 1,
            "enable_sig10": 1,
            "price_hi": 80.0,
        },
        "exit_ma": {"short": 3, "long": 10},
        "atr": {"atr_period": 10, "multiplier": 1.6},
        "max_hold_bars": 5,
        "max_position_pct": 0.35,
        "cash_buffer": 0.9,
    },
    {
        "id": "R3_quality_univ",
        "thesis": "pick_score≥2 质量票；sig8/10 为主；短持4",
        "universe": "score_ge2",
        "entry": {
            "execution_lag": 1,
            "require_accum_gate": 1,
            "accum_soft_mode": "allow",
            "min_bars": 120,
            "enable_sig2": 0,
            "enable_sig6": 0,
            "enable_sig7": 0,
            "enable_sig8": 1,
            "enable_sig9": 1,
            "enable_sig10": 1,
            "price_lo": 4.0,
            "price_hi": 80.0,
        },
        "exit_ma": {"short": 3, "long": 10},
        "atr": {"atr_period": 10, "multiplier": 1.5},
        "max_hold_bars": 4,
        "max_position_pct": 0.40,
        "cash_buffer": 0.85,
    },
    {
        "id": "R4_momentum",
        "thesis": "top5 + 仅动量收敛sig10 + 短持3 + 紧止损",
        "universe": "top5",
        "entry": {
            "execution_lag": 1,
            "require_accum_gate": 1,
            "accum_soft_mode": "allow",
            "min_bars": 120,
            "enable_sig2": 0,
            "enable_sig6": 0,
            "enable_sig7": 0,
            "enable_sig8": 0,
            "enable_sig9": 0,
            "enable_sig10": 1,
            "price_hi": 80.0,
        },
        "exit_ma": {"short": 2, "long": 8},
        "atr": {"atr_period": 8, "multiplier": 1.4},
        "max_hold_bars": 3,
        "max_position_pct": 0.45,
        "cash_buffer": 0.85,
    },
    {
        "id": "R5_best_blend",
        "thesis": "质量票+sig8/9/10+短持4+中仓；硬否决天量偏弱",
        "universe": "focus_like",
        "entry": {
            "execution_lag": 1,
            "require_accum_gate": 1,
            "accum_soft_mode": "allow",
            "accum_climax_vol_z": 2.2,
            "accum_close_loc_min": 0.35,
            "min_bars": 120,
            "enable_sig2": 0,
            "enable_sig6": 0,
            "enable_sig7": 0,
            "enable_sig8": 1,
            "enable_sig9": 1,
            "enable_sig10": 1,
            "price_lo": 4.0,
            "price_hi": 80.0,
        },
        "exit_ma": {"short": 3, "long": 10},
        "atr": {"atr_period": 10, "multiplier": 1.5},
        "max_hold_bars": 4,
        "max_position_pct": 0.38,
        "cash_buffer": 0.88,
    },
]


def run_round(
    round_cfg: dict[str, Any],
    uni: dict[str, Any],
    *,
    start: str,
    end: str,
    cash: float,
) -> dict[str, Any]:
    from quant.backtest.strategies.adapters import make_entry, make_exit, make_overlay
    from quant.backtest.strategies.risk.atr_stop import apply_atr_stop
    from quant.backtest.strategies.spec import SizingSpec, StrategySpec
    from quant.services import BacktestService

    symbols = _select_symbols(uni, str(round_cfg["universe"]))
    if not symbols:
        return {"ok": False, "error": "empty universe", "id": round_cfg["id"]}

    entry_params = dict(round_cfg.get("entry") or {})
    exit_ma = dict(round_cfg.get("exit_ma") or {"short": 5, "long": 20})
    atr = dict(round_cfg.get("atr") or {"atr_period": 14, "multiplier": 2.0})
    max_hold = round_cfg.get("max_hold_bars")
    cash_buffer = float(round_cfg.get("cash_buffer") or 1.0)

    overlays = [make_overlay(apply_atr_stop, atr, name="atr")]
    if max_hold:
        overlays.append(
            make_overlay(apply_max_hold, {"max_hold_bars": int(max_hold)}, name="max_hold")
        )

    sizing = SizingSpec(mode="fixed_fraction", fraction=1.0, cash_buffer=cash_buffer)
    entry = make_entry(
        "tdx_conversion_multi",
        entry_params,
        name="tdx_conversion_multi",
        min_history=120,
        private_exits=(make_exit("ma_cross", exit_ma, name="ma_exit"),),
        sizing=sizing,
    )
    spec = StrategySpec(
        name=f"转换池·{round_cfg['id']}",
        style="event",
        entries=(entry,),
        overlays=tuple(overlays),
        sizing=sizing,
        cash=cash,
    )
    cfg = {
        "engine_version": "portfolio",
        # StockDB data1 Corruption 时回退通达信 vipdoc（近端日K可用）
        "data_source": str(round_cfg.get("data_source") or "tdx"),
        "start": start,
        "end": end,
        "cash": cash,
        "fee_rate": 0.0003,
        "slippage_rate": 0.001,
        # 少标的时单票预算常 >10%；默认 CostPolicy=0.1 会把买单全部作废
        "max_order_value_pct": float(round_cfg.get("max_order_value_pct") or 1.0),
        "max_position_pct": float(round_cfg.get("max_position_pct") or 0.25),
        "strategy_name": round_cfg["id"],
        "strategy_id": f"conversion_pool:{POOL_ID}:{round_cfg['id']}",
        "portfolio": {
            "codes": symbols,
            "mode": "equal_weight",
            "spec": spec,
            "lot_size": 100,
        },
        "submit_to_store": False,
    }

    svc = BacktestService()
    orig_prepare = svc._prepare_portfolio_run

    def _prepare_aligned(app: Any, config: dict[str, Any], run_id_prefix: str) -> dict[str, Any]:
        prepared = orig_prepare(app, config, run_id_prefix)
        aligned, dropped = _prune_and_align(dict(prepared.get("bars_map") or {}))
        if not aligned:
            from quant.exceptions import ConfigurationError

            raise ConfigurationError(f"对齐后无标的 dropped={dropped[:10]}")
        prepared["bars_map"] = aligned
        prepared["codes"] = list(aligned.keys())
        prepared["port"] = dict(prepared.get("port") or {})
        prepared["port"]["codes"] = list(aligned.keys())
        prepared["align_dropped"] = dropped
        return prepared

    svc._prepare_portfolio_run = _prepare_aligned  # type: ignore[method-assign]
    t0 = time.time()
    result = svc.run(cfg)
    elapsed = round(time.time() - t0, 2)
    nav = list((result or {}).get("nav") or [])
    month_start = str(uni.get("asof_from") or "2026-11-27")
    out = {
        "ok": True,
        "id": round_cfg["id"],
        "thesis": round_cfg["thesis"],
        "symbols": symbols,
        "n_symbols": len(symbols),
        "elapsed_sec": elapsed,
        "n_trades": len((result or {}).get("trades") or []),
        "metrics_full": _metrics_from_nav(nav),
        "metrics_1m": _metrics_from_nav(_slice_nav(nav, month_start)),
        "engine_metrics": (result or {}).get("metrics"),
        "run_id": (result or {}).get("id") or (result or {}).get("run_id"),
        "data_source": (result or {}).get("data_source"),
        "config_snapshot": {
            "universe": round_cfg["universe"],
            "entry": entry_params,
            "exit_ma": exit_ma,
            "atr": atr,
            "max_hold_bars": max_hold,
            "max_position_pct": round_cfg.get("max_position_pct"),
            "max_order_value_pct": cfg.get("max_order_value_pct"),
            "cash_buffer": cash_buffer,
            "data_source": cfg.get("data_source"),
        },
    }
    return out


def _fmt_pct(x: Any) -> str:
    if x is None:
        return "—"
    try:
        return f"{float(x) * 100:.2f}%"
    except (TypeError, ValueError):
        return str(x)


def write_report(payload: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# 转换池 · 5 轮改善对比（评分板近1月）",
        "",
        "> NOT_REAL_INTENT；研究回测，**不保证盈利**。近板切片才是相对诚实评价窗。",
        "",
        "## 专家诊断（R0）",
        "",
        "1. **仓位稀释**：30 票等权 + 事件信号 → 单笔太碎，摩擦吞噬边缘。",
        "2. **进出不匹配**：通达信副图偏短线结构，却用 MA5/20 慢退出 → 利润回吐。",
        "3. **软门控过宽**：无主力资金字段时 `not_climax` 几乎常真，建仓门控名存实亡。",
        "4. **选股前视**：用 11/27–12/09 板上的名字回测 5–12 月，全样本含前视；看 **近1月切片**。",
        "5. **质量稀疏**：多数票 pick_score=1（只上榜一天），应优先反复上榜/聚焦票。",
        "6. **单笔上限误杀**：默认 `max_order_value_pct=0.1`，少标的等权时单票预算>10% → 买单全作废（R3–R5 曾零成交）。本轮统一放宽至 1.0。",
        "7. **行情源**：StockDB `data1` Corruption（缺 ldb）导致日K停在 2026-08-07；本轮改用通达信 vipdoc（`data_source=tdx`）。",
        "",
        "## 轮次对照",
        "",
        "| 轮次 | 票数 | 成交 | 全样本收益 | 全样本回撤 | 近1月收益 | 近1月回撤 | Sharpe1m |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    best = None
    for r in payload.get("rounds") or []:
        if not r.get("ok"):
            lines.append(
                f"| {r.get('id')} | — | — | ERR | — | — | — | — |"
            )
            continue
        f = r.get("metrics_full") or {}
        m = r.get("metrics_1m") or {}
        lines.append(
            "| {id} | {n} | {tr} | {fr} | {fd} | {mr} | {md} | {sh} |".format(
                id=r.get("id"),
                n=r.get("n_symbols"),
                tr=r.get("n_trades"),
                fr=_fmt_pct(f.get("total_return")),
                fd=_fmt_pct(f.get("max_drawdown")),
                mr=_fmt_pct(m.get("total_return")),
                md=_fmt_pct(m.get("max_drawdown")),
                sh=m.get("sharpe") if m.get("sharpe") is not None else "—",
            )
        )
        score = float(m.get("total_return") or -9)
        # 近1月收益优先，回撤惩罚
        score -= 0.25 * abs(float(m.get("max_drawdown") or 0))
        if best is None or score > best[0]:
            best = (score, r)

    lines.extend(["", "## 各轮 thesis", ""])
    for r in payload.get("rounds") or []:
        lines.append(f"### {r.get('id')}")
        lines.append("")
        lines.append(f"- thesis：{r.get('thesis')}")
        if r.get("ok"):
            lines.append(f"- 标的：{', '.join(r.get('symbols') or [])}")
            lines.append(f"- 配置：`{json.dumps(r.get('config_snapshot'), ensure_ascii=False)}`")
        else:
            lines.append(f"- 错误：{r.get('error')}")
        lines.append("")

    if best:
        r = best[1]
        lines.extend(
            [
                "## 本轮推荐（相对最优，非保证）",
                "",
                f"- **{r.get('id')}**：近1月 {_fmt_pct((r.get('metrics_1m') or {}).get('total_return'))}，"
                f"回撤 {_fmt_pct((r.get('metrics_1m') or {}).get('max_drawdown'))}，成交 {r.get('n_trades')}",
                f"- 建议写入转换池的参数：universe=`{(r.get('config_snapshot') or {}).get('universe')}`，"
                f"entry/exit 见上表 config_snapshot。",
                "",
                "## 下一步（若继续）",
                "",
                "1. 接入 StockDB 资金流字段，让 `accum_soft_mode=reject` 可工作。",
                "2. 按交易日滚动：仅允许当日评分板成员开仓（消除静态宇宙前视）。",
                "3. 对齐 hitrate 政策：连3∩甜区优先，T+1 开盘了结。",
                "",
            ]
        )
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    uni = collect_symbols(days=31, top=30)
    print(
        f"boards={uni['n_boards']} {uni['asof_from']}→{uni['asof_to']} "
        f"unique_top={len(uni['symbols'])}"
    )
    start, end, cash = "2026-05-01", "2026-12-09", 1_000_000.0
    rounds_out: list[dict[str, Any]] = []
    best_for_pool: dict[str, Any] | None = None
    best_score = -9.0

    for cfg in ROUNDS:
        print("=" * 60)
        print("RUN", cfg["id"], cfg["thesis"])
        try:
            row = run_round(cfg, uni, start=start, end=end, cash=cash)
        except Exception as exc:
            row = {
                "ok": False,
                "id": cfg["id"],
                "thesis": cfg["thesis"],
                "error": f"{type(exc).__name__}: {exc}",
            }
            print("FAIL", row["error"])
        rounds_out.append(row)
        if row.get("ok"):
            m = row.get("metrics_1m") or {}
            print(
                "1M",
                m.get("total_return"),
                "dd",
                m.get("max_drawdown"),
                "trades",
                row.get("n_trades"),
                "n",
                row.get("n_symbols"),
            )
            score = float(m.get("total_return") or -9) - 0.25 * abs(
                float(m.get("max_drawdown") or 0)
            )
            if score > best_score:
                best_score = score
                best_for_pool = row

    payload = {
        "ok": True,
        "intent_flag": "NOT_REAL_INTENT",
        "disclaimer": "研究回测不保证盈利；近1月切片相对诚实",
        "universe_meta": {
            "asof_from": uni.get("asof_from"),
            "asof_to": uni.get("asof_to"),
            "n_boards": uni.get("n_boards"),
        },
        "bt_start": start,
        "bt_end": end,
        "rounds": rounds_out,
        "recommended": (best_for_pool or {}).get("id"),
    }
    write_report(payload)

    # 把相对最优配置写回转换池
    if best_for_pool and best_for_pool.get("ok"):
        snap = best_for_pool.get("config_snapshot") or {}
        symbols = list(best_for_pool.get("symbols") or [])
        from quant.backtest.strategies import conversion_pool as cp

        item = cp.get_item(POOL_ID) or {}
        item = dict(item)
        item["id"] = POOL_ID
        item["symbols"] = symbols
        item["status"] = "active"
        params = dict(item.get("params") or {})
        params.update(dict(snap.get("entry") or {}))
        params["exit_ma"] = snap.get("exit_ma")
        params["atr"] = snap.get("atr")
        params["max_hold_bars"] = snap.get("max_hold_bars")
        params["max_position_pct"] = snap.get("max_position_pct")
        params["max_order_value_pct"] = snap.get("max_order_value_pct") or 1.0
        params["round_id"] = best_for_pool.get("id")
        params["registry_key"] = "tdx_conversion_multi"
        item["params"] = params
        item["desc"] = (
            f"5轮改善优选 {best_for_pool.get('id')}；"
            f"近1月收益={(best_for_pool.get('metrics_1m') or {}).get('total_return')}"
        )
        update_pool(symbols, item_id=POOL_ID)
        # 再 upsert 完整 params
        cp.upsert_item(item)
        print("pool updated with", best_for_pool.get("id"), "n", len(symbols))

    print("wrote", OUT_MD)
    print("recommended", payload.get("recommended"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
