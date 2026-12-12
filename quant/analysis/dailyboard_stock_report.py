"""主线批研评分板 · 个股深报（200 日资金 + 筹码峰 + 题材共振）。

研究证据链，≠买卖建议。intent_flag 恒为 NOT_REAL_INTENT。
供评分板刷新后挂到每只候选股，UI 可直接展示摘要。
"""
from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Any

logger = logging.getLogger(__name__)

INTENT_FLAG = "NOT_REAL_INTENT"
VERSION = "dailyboard_stock_report_v1"
LOOKBACK_TRADING = 200
CALENDAR_PAD = 320  # 约覆盖 200 交易日


def _f(v: Any, default: float = 0.0) -> float:
    try:
        if v is None:
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _day8(value: Any) -> str:
    digits = "".join(ch for ch in str(value or "") if ch.isdigit())
    return digits[:8] if len(digits) >= 8 else ""


def _analyze_capital_200d(
    fund_rows: list[dict[str, Any]],
    day_bars: list[dict[str, Any]],
) -> dict[str, Any]:
    if not fund_rows:
        return {
            "status": "empty",
            "lookback": LOOKBACK_TRADING,
            "note": "无资金流数据",
            "intent_flag": INTENT_FLAG,
        }
    rows = fund_rows[-LOOKBACK_TRADING:]
    amt_by: dict[str, float] = {}
    for b in day_bars:
        d = _day8(b.get("date") or b.get("datetime"))
        if d:
            amt_by[d] = _f(b.get("amount"))

    mains: list[float] = []
    mrs_list: list[float] = []
    for r in rows:
        super_i = _f(r.get("super_inflow"))
        big_i = _f(r.get("big_inflow"))
        mid_i = _f(r.get("mid_inflow"))
        small_i = _f(r.get("small_inflow"))
        main = super_i + big_i
        if r.get("main_force_inflow") is not None:
            main = _f(r.get("main_force_inflow"))
        elif r.get("net_inflow") is not None and r.get("super_inflow") is None:
            main = _f(r.get("net_inflow"))
        retail = mid_i + small_i
        if r.get("retail_inflow") is not None:
            retail = _f(r.get("retail_inflow"))
        mains.append(main)
        d = _day8(r.get("trade_date") or r.get("date"))
        amount = amt_by.get(d) or _f(r.get("amount"))
        if amount > 0:
            mrs_list.append((main - retail) / amount * 100.0)

    pos_days = sum(1 for m in mains if m > 0)
    neg_days = sum(1 for m in mains if m < 0)
    streak = 0
    for m in reversed(mains):
        if m > 0:
            streak += 1
        else:
            break
    main_sum = sum(mains)
    last = rows[-1]
    last_main = mains[-1] if mains else 0.0
    pct = last.get("change_pct")
    if pct is None:
        pct = last.get("pct_chg")
    pct_f = _f(pct, default=float("nan"))
    div = "none"
    if pct_f == pct_f:
        if pct_f > 0.5 and last_main < 0:
            div = "price_up_fund_out"
        elif pct_f < -0.5 and last_main > 0:
            div = "price_down_fund_in"
    mrs_avg = round(sum(mrs_list) / len(mrs_list), 4) if mrs_list else None
    recent = mains[-20:] if len(mains) >= 5 else mains
    recent_sum = sum(recent)
    return {
        "status": "ok",
        "lookback": len(rows),
        "target_lookback": LOOKBACK_TRADING,
        "main_net_sum_yi": round(main_sum / 1e8, 4),
        "recent20_net_yi": round(recent_sum / 1e8, 4),
        "pos_days": pos_days,
        "neg_days": neg_days,
        "pos_ratio": round(pos_days / len(mains), 4) if mains else None,
        "main_pos_streak": streak,
        "mrs_avg": mrs_avg,
        "latest_main_net_yi": round(last_main / 1e8, 4),
        "price_fund_div_latest": div,
        "asof": last.get("trade_date") or last.get("date"),
        "intent_flag": INTENT_FLAG,
        "note": "分单资金为券商口径推断，≠真实主力账户；窗长至多200交易日",
    }


def _analyze_chip_peaks(day_bars: list[dict[str, Any]], *, code: str = "") -> dict[str, Any]:
    bars = day_bars[-LOOKBACK_TRADING:] if len(day_bars) > LOOKBACK_TRADING else day_bars
    if len(bars) < 30:
        return {
            "status": "empty",
            "source": "cyq_v1",
            "note": "日K不足，无法计算筹码峰",
            "intent_flag": INTENT_FLAG,
        }
    # 补换手
    prepared: list[dict[str, Any]] = []
    for b in bars:
        row = dict(b)
        d = _day8(row.get("date") or row.get("datetime"))
        if len(d) == 8:
            row["date"] = f"{d[:4]}-{d[4:6]}-{d[6:8]}"
        if row.get("turnover") is None and row.get("turnover_rate") is None:
            float_mv = _f(row.get("float_mv"), default=float("nan"))
            close = _f(row.get("close"), default=float("nan"))
            vol = _f(row.get("volume"))
            if float_mv == float_mv and float_mv > 0 and close == close and close > 0 and vol > 0:
                mv = float_mv * 1e8 if float_mv < 1e6 else float_mv
                shares = mv / close
                if shares > 0:
                    row["turnover"] = min(1.0, vol / shares)
        prepared.append(row)
    has_turn = sum(
        1 for b in prepared
        if b.get("turnover") is not None or b.get("turnover_rate") is not None
    )
    if has_turn < 20:
        return {
            "status": "empty",
            "source": "cyq_v1",
            "gaps": ["turnover_missing"],
            "note": "缺换手率，筹码峰跳过（禁止伪峰）",
            "intent_flag": INTENT_FLAG,
        }
    try:
        from quant.chips.engine import CyqConfig
        from quant.chips.report import build_chip_report

        report = build_chip_report(
            prepared,
            code=code,
            config=CyqConfig(lookback=min(120, len(prepared)), bins=150),
            min_bars=20,
            histogram=False,
        )
    except Exception as exc:
        logger.debug("chip peaks failed %s: %s", code, exc, exc_info=True)
        return {
            "status": "empty",
            "source": "cyq_v1",
            "note": f"CYQ 失败：{exc}",
            "intent_flag": INTENT_FLAG,
        }
    if not report.get("ok"):
        return {
            "status": "empty",
            "source": "cyq_v1",
            "note": str(report.get("error") or "CYQ 窗口不足"),
            "intent_flag": INTENT_FLAG,
        }
    phase = report.get("phase") if isinstance(report.get("phase"), dict) else {}
    mig = report.get("migration") if isinstance(report.get("migration"), dict) else {}
    morph = report.get("morphology") if isinstance(report.get("morphology"), dict) else {}
    metrics = report.get("metrics") if isinstance(report.get("metrics"), dict) else {}
    peaks = list(report.get("peaks") or [])[:3]
    return {
        "status": "ok",
        "source": "cyq_v1",
        "lookback_bars": len(prepared),
        "asof": report.get("asof"),
        "phase": phase.get("phase"),
        "phase_confidence": phase.get("confidence"),
        "primary_peak": peaks[0].get("price") if peaks else None,
        "peaks": peaks,
        "slope_pct": None if mig.get("slope_pct") is None else round(_f(mig.get("slope_pct")), 4),
        "profit_ratio": (
            None if metrics.get("profit_ratio") is None
            else round(_f(metrics.get("profit_ratio")), 4)
        ),
        "shape": morph.get("shape"),
        "avg_cost": metrics.get("avg_cost"),
        "intent_flag": INTENT_FLAG,
        "note": "CYQ 换手衰减概率模型≠真实持仓成本",
    }


def _theme_resonance(
    capital: dict[str, Any],
    theme_ctx: dict[str, Any] | None,
) -> dict[str, Any]:
    ctx = dict(theme_ctx or {})
    theme_name = str(ctx.get("theme_name") or "")
    theme_fund = ctx.get("theme_fund_flow")
    if theme_fund is None:
        theme_fund = ctx.get("fund_score")
    theme_f = _f(theme_fund, default=float("nan")) if theme_fund is not None else float("nan")
    stock_yi = capital.get("latest_main_net_yi")
    stock_f = _f(stock_yi, default=float("nan")) if stock_yi is not None else float("nan")

    if not theme_name and theme_f != theme_f and stock_f != stock_f:
        return {
            "status": "empty",
            "resonance": "unknown",
            "note": "无线索题材资金与个股资金",
            "intent_flag": INTENT_FLAG,
        }

    resonance = "unknown"
    if theme_f == theme_f and stock_f == stock_f:
        if stock_f > 0 and theme_f > 0:
            resonance = "aligned_in"
        elif stock_f < 0 and theme_f < 0:
            resonance = "aligned_out"
        elif stock_f < 0 and theme_f > 0:
            resonance = "conflict_stock_out_theme_in"
        elif stock_f > 0 and theme_f < 0:
            resonance = "conflict_stock_in_theme_out"
        else:
            resonance = "neutral"
    elif theme_f == theme_f:
        resonance = "theme_only"
    elif stock_f == stock_f:
        resonance = "stock_only"

    zh = {
        "aligned_in": "个股与题材同向流入",
        "aligned_out": "个股与题材同向流出",
        "conflict_stock_out_theme_in": "题材仍流入但个股净流出（冲突）",
        "conflict_stock_in_theme_out": "题材流出但个股净流入（冲突）",
        "neutral": "资金接近中性",
        "theme_only": "仅有题材资金线索",
        "stock_only": "仅有个股资金",
        "unknown": "共振未知",
    }
    status = "ok" if resonance not in ("unknown",) else "partial"
    return {
        "status": status,
        "theme_name": theme_name or None,
        "theme_fund": None if theme_f != theme_f else round(theme_f, 4),
        "stock_main_net_yi": None if stock_f != stock_f else round(stock_f, 4),
        "fund_pos_streak_theme": ctx.get("fund_pos_streak"),
        "lifecycle": ctx.get("lifecycle"),
        "resonance": resonance,
        "resonance_zh": zh.get(resonance, resonance),
        "intent_flag": INTENT_FLAG,
        "note": "题材资金来自批研语境/雷达，口径可能与个股分单不同源",
    }


def _summary_line(
    capital: dict[str, Any],
    chip: dict[str, Any],
    resonance: dict[str, Any],
) -> str:
    parts: list[str] = []
    if capital.get("status") == "ok":
        parts.append(
            f"200日主力净额{capital.get('main_net_sum_yi')}亿"
            f"/近20日{capital.get('recent20_net_yi')}亿"
            f"/连续+{capital.get('main_pos_streak')}日"
        )
        if capital.get("price_fund_div_latest") not in (None, "none"):
            parts.append(str(capital.get("price_fund_div_latest")))
    if chip.get("status") == "ok":
        phase = chip.get("phase") or "unknown"
        if phase in (None, "", "unknown") and chip.get("shape"):
            parts.append(f"CYQ:{chip.get('shape')}")
        else:
            parts.append(f"CYQ:{phase}")
        if chip.get("slope_pct") is not None:
            parts.append(f"峰移{chip.get('slope_pct')}")
    if resonance.get("resonance_zh"):
        parts.append(str(resonance["resonance_zh"]))
    return "；".join(parts) if parts else "深报字段不足"


def build_dailyboard_stock_report(
    code: str,
    *,
    theme_ctx: dict[str, Any] | None = None,
    day_bars: list[dict[str, Any]] | None = None,
    fund_rows: list[dict[str, Any]] | None = None,
    stockdb_home: str | None = None,
) -> dict[str, Any]:
    """单票深报：可注入 bars/fund；缺省读本地 StockDB。"""
    code6 = "".join(ch for ch in str(code or "") if ch.isdigit())[-6:].zfill(6)
    preflight: dict[str, Any] | None = None
    if day_bars is None or fund_rows is None:
        try:
            from quant.data.providers.stockdb_local import (
                preflight as pf,
                read_moneyflow_days,
                read_stockdb_bars,
            )

            preflight = pf(home=stockdb_home)
            if not preflight.get("ok"):
                return {
                    "ok": False,
                    "status": "empty",
                    "code": code6,
                    "version": VERSION,
                    "intent_flag": INTENT_FLAG,
                    "error": "stockdb_not_ready",
                    "preflight": preflight,
                    "summary": str(preflight.get("hint") or "StockDB 未就绪"),
                }
            if day_bars is None:
                start = (date.today() - timedelta(days=CALENDAR_PAD)).strftime("%Y%m%d")
                day_bars = read_stockdb_bars(
                    code6, frequency="1d", start=start, end="N", fq="qfq",
                    home=stockdb_home,
                )
            if fund_rows is None and day_bars:
                dates = [str(b.get("date") or "") for b in day_bars[-LOOKBACK_TRADING:]]
                fund_rows = read_moneyflow_days(code6, dates, home=stockdb_home)
        except Exception as exc:
            logger.debug("deep report load failed %s", code6, exc_info=True)
            return {
                "ok": False,
                "status": "empty",
                "code": code6,
                "version": VERSION,
                "intent_flag": INTENT_FLAG,
                "error": str(exc),
                "summary": f"数据加载失败：{exc}",
            }

    bars = list(day_bars or [])
    funds = list(fund_rows or [])
    capital = _analyze_capital_200d(funds, bars)
    chip = _analyze_chip_peaks(bars, code=code6)
    resonance = _theme_resonance(capital, theme_ctx)
    summary = _summary_line(capital, chip, resonance)
    ok = capital.get("status") == "ok" or chip.get("status") == "ok"
    return {
        "ok": ok,
        "status": "ok" if ok else "partial",
        "code": code6,
        "version": VERSION,
        "intent_flag": INTENT_FLAG,
        "lookback_target": LOOKBACK_TRADING,
        "asof": (
            (bars[-1].get("date") if bars else None)
            or capital.get("asof")
            or chip.get("asof")
        ),
        "capital_200d": capital,
        "chip_peaks": chip,
        "theme_resonance": resonance,
        "summary": summary,
        "preflight": preflight,
        "disclaimer": (
            "批研深报为研究推断：200日分单资金 + CYQ筹码峰 + 题材共振；"
            "≠真实主力账户/持仓，≠买卖建议"
        ),
    }


def digest_deep_report(report: dict[str, Any] | None) -> dict[str, Any]:
    """评分板行内精简字段（控制 JSON 体积）。"""
    rep = dict(report or {})
    cap = rep.get("capital_200d") if isinstance(rep.get("capital_200d"), dict) else {}
    chip = rep.get("chip_peaks") if isinstance(rep.get("chip_peaks"), dict) else {}
    res = rep.get("theme_resonance") if isinstance(rep.get("theme_resonance"), dict) else {}
    return {
        "ok": bool(rep.get("ok")),
        "status": rep.get("status"),
        "summary": rep.get("summary"),
        "capital_status": cap.get("status"),
        "main_net_sum_yi": cap.get("main_net_sum_yi"),
        "recent20_net_yi": cap.get("recent20_net_yi"),
        "chip_status": chip.get("status"),
        "chip_phase": chip.get("phase"),
        "chip_slope_pct": chip.get("slope_pct"),
        "resonance": res.get("resonance"),
        "resonance_zh": res.get("resonance_zh"),
        "intent_flag": INTENT_FLAG,
        "version": VERSION,
    }


def attach_deep_reports(
    board: dict[str, Any],
    *,
    stockdb_home: str | None = None,
    max_items: int | None = None,
) -> dict[str, Any]:
    """就地为评分板 items 附加 deep_report / deep_digest。"""
    out = dict(board)
    items = list(out.get("items") or [])
    limit = len(items) if max_items is None else min(len(items), int(max_items))
    errors: list[dict[str, str]] = list(out.get("deep_report_errors") or [])
    for i, row in enumerate(items):
        if i >= limit:
            break
        if not isinstance(row, dict):
            continue
        existing = row.get("deep_report")
        if existing and isinstance(existing, dict):
            if not row.get("deep_digest"):
                row["deep_digest"] = digest_deep_report(existing)
            continue
        symbol = str(row.get("symbol") or "")
        try:
            report = build_dailyboard_stock_report(
                symbol,
                theme_ctx=row.get("theme_ctx") if isinstance(row.get("theme_ctx"), dict) else {},
                stockdb_home=stockdb_home,
            )
            row["deep_report"] = report
            row["deep_digest"] = digest_deep_report(report)
        except Exception as exc:
            logger.exception("attach deep report failed %s", symbol)
            errors.append({"symbol": symbol, "error": str(exc)[:200]})
            row["deep_digest"] = {
                "ok": False,
                "status": "empty",
                "summary": "深报失败",
                "intent_flag": INTENT_FLAG,
            }
    out["items"] = items
    out["deep_report_version"] = VERSION
    out["deep_report_attached"] = True
    if errors:
        out["deep_report_errors"] = errors
    return out


__all__ = [
    "INTENT_FLAG",
    "LOOKBACK_TRADING",
    "VERSION",
    "attach_deep_reports",
    "build_dailyboard_stock_report",
    "digest_deep_report",
]
