"""题材指数走势 + 成分股分型评分（供持续度页「连续区间明细」改版）。

指数优先：通达信 880 行业指数日线；否则成分股等权收盘合成。
分型评分：近窗日线顶/底分型启发式 0–100；题材阈值=成分股分型分中位数；
表格取评分 ≥ 阈值 的前 5 只。
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from statistics import median
from typing import Any

logger = logging.getLogger(__name__)

# 东财 hybk 截断名 → 通达信 tdxzs 行业指数名
HYBK_TO_TDX_ZS: dict[str, str] = {
    "汽车零部": "汽车配件",
    "通用设备": "通用机械",
    "专用设备": "专用机械",
    "服装家纺": "服饰",
    "纺织制造": "纺织",
    "化学制品": "化工原料",
    "化学原料": "化工原料",
    "消费电子": "元器件",
    "计算机设": "IT设备",
    "软件开发": "软件服务",
    "通信服务": "通信设备",
    "影视院线": "影视音像",
    "航空装备": "航空",
    "饮料乳品": "乳制品",
    "家电零部": "家用电器",
    "农产品加": "农业综合",
    "农化制品": "农药化肥",
    "自动化设": "电气设备",
    "光学光电": "元器件",
    "元件": "元器件",
    "照明设备": "电器仪表",
    "文娱用品": "文教休闲",
    "游戏Ⅱ": "文教休闲",
    "小家电": "家用电器",
    "一般零售": "商业连锁",
    "工程机械": "工程机械",
    "家居用品": "家居用品",
    "塑料": "塑料",
    "饲料": "饲料",
    "装修装饰": "装修装饰",
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _industry_roots() -> list[Path]:
    return [
        _repo_root() / "home" / "data" / "sectors",
        _repo_root() / "deploy" / "data" / "sectors",
    ]


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return {}


def _f(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _code6(v: Any) -> str:
    digits = "".join(ch for ch in str(v or "") if ch.isdigit())
    return digits[-6:] if len(digits) >= 6 else ""


def load_tdx_zs_map(
    cfg_path: str | None = None,
) -> dict[str, str]:
    """name → 880xxxxx 代码。"""
    path = Path(cfg_path or os.environ.get("TDX_ZSCFG", ""))
    if not path.is_file():
        for cand in (
            Path(r"D:\tdx\T0002\hq_cache") / "tdxzs.cfg",
            _repo_root() / "outputs" / "_tmp_tdxzs.cfg",
        ):
            if cand.is_file():
                path = cand
                break
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    try:
        with path.open("rb") as handle:
            text = handle.read().decode("gbk", errors="replace")
    except Exception:
        logger.exception("read tdxzs.cfg failed")
        return out
    for ln in text.splitlines():
        parts = ln.split("|")
        if len(parts) < 2:
            continue
        name = str(parts[0] or "").strip()
        code = str(parts[1] or "").strip()
        if name and code.isdigit() and code.startswith("880"):
            out[name] = code
    return out


def resolve_zs_code(label: str, zs_map: dict[str, str] | None = None) -> str | None:
    """题材标签 → 通达信 880 指数代码。"""
    lab = str(label or "").strip()
    if not lab:
        return None
    m = zs_map if zs_map is not None else load_tdx_zs_map()
    for key in (lab, HYBK_TO_TDX_ZS.get(lab, ""), lab.rstrip("ⅡI12")):
        key = str(key or "").strip()
        if key and key in m:
            return m[key]
    # 前缀 / 包含模糊
    for name, code in m.items():
        if name.startswith(lab) or lab.startswith(name):
            return code
    mapped = HYBK_TO_TDX_ZS.get(lab)
    if mapped:
        for name, code in m.items():
            if mapped in name or name in mapped:
                return code
    return None


def resolve_bk_meta(label: str) -> dict[str, str]:
    """从 home/deploy industry 快照解析 BK 代码与全名。"""
    lab = str(label or "").strip()
    files: list[Path] = []
    for root in _industry_roots():
        files.extend(sorted(root.glob("industry_*.json")))
    files.sort(reverse=True)

    for path in files[:12]:
        raw = _read_json_object(path)
        for it in raw.get("items") or []:
            name = str(it.get("name") or "").strip()
            code = str(it.get("code") or "").strip()
            if not name:
                continue
            if (
                name == lab
                or name.startswith(lab)
                or lab.startswith(name[: max(2, len(lab))])
            ):
                return {"bk": code, "full_name": name, "snap": path.name}
    return {}


def _tdx_enabled() -> bool:
    """默认关闭 vipdoc；显式设置 VIBE_THEME_INDEX_TDX=1 开启。"""
    return str(os.environ.get("VIBE_THEME_INDEX_TDX", "0")).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _read_bars(code: str, start: str, end: str) -> list[dict[str, Any]]:
    if not _tdx_enabled():
        return []
    try:
        from quant.data.providers.tdx_local import read_day_bars

        return list(read_day_bars(code, start, end) or [])
    except Exception:
        return []


def _snapshot_trade_date(raw: dict[str, Any], path: Path) -> str:
    ymd = str(raw.get("trade_date") or "")[:10]
    if ymd:
        return ymd
    digits = "".join(ch for ch in path.name if ch.isdigit())[:8]
    if len(digits) == 8:
        return f"{digits[:4]}-{digits[4:6]}-{digits[6:8]}"
    return ""


def industry_pct_index(label: str, dates: list[str]) -> list[float | None]:
    """用 home/deploy industry_*.json 日涨跌幅复利成指数（首日=100）。"""
    lab = str(label or "").strip()
    by_date: dict[str, float] = {}
    files: list[Path] = []
    for root in _industry_roots():
        files.extend(root.glob("industry_*.json"))
    for path in files:
        raw = _read_json_object(path)
        ymd = _snapshot_trade_date(raw, path)
        if not ymd:
            continue
        for it in raw.get("items") or []:
            name = str(it.get("name") or "").strip()
            if (
                name == lab
                or name.startswith(lab)
                or lab.startswith(name[: max(2, min(len(name), len(lab)))])
            ):
                if it.get("pct") is None:
                    continue
                by_date[ymd] = _f(it.get("pct"))
                break
    # 复利：首个有快照日=100，其后按日涨跌幅累乘；无快照日沿用前值
    out: list[float | None] = []
    level = 100.0
    started = False
    for d in dates:
        ymd = str(d)[:10]
        if ymd not in by_date:
            out.append(round(level, 3) if started else None)
            continue
        if not started:
            started = True
            level = 100.0
            out.append(100.0)
            level = 100.0 * (1.0 + by_date[ymd] / 100.0)
            continue
        level = level * (1.0 + by_date[ymd] / 100.0)
        out.append(round(level, 3))
    return out


def proxy_fractal_score(stock: dict[str, Any]) -> float:
    """无日线时：用连板/成交额启发式代理分型分（0–100）。"""
    lbts = 0
    try:
        lbts = int(stock.get("lbts") or 0)
    except (TypeError, ValueError):
        lbts = 0
    amt = _f(stock.get("amount_wan") or stock.get("amount"))
    score = (
        40.0 + min(40.0, lbts * 12.0) + min(20.0, (amt / 5000.0) * 20.0 if amt else 0.0)
    )
    return round(max(0.0, min(100.0, score)), 1)


def bars_to_index(
    bars: list[dict[str, Any]],
    dates: list[str],
) -> list[float | None]:
    """收盘价序列 → 以首个有效日=100 的指数，按 dates 对齐。"""
    by: dict[str, float] = {}
    for b in bars:
        ymd = str(b.get("date") or "")[:10]
        c = _f(b.get("close"))
        if ymd and c > 0:
            by[ymd] = c
    base = None
    out: list[float | None] = []
    for d in dates:
        c = by.get(str(d)[:10])
        if c is None or c <= 0:
            out.append(None)
            continue
        if base is None:
            base = c
        out.append(round(100.0 * c / base, 3) if base else None)
    return out


def equal_weight_index(
    codes: list[str],
    dates: list[str],
    *,
    start: str,
    end: str,
    bar_cache: dict[str, list[dict[str, Any]]] | None = None,
) -> list[float | None]:
    """成分股等权收盘指数（首日有效=100）。"""
    cache = bar_cache if bar_cache is not None else {}
    per_code: list[dict[str, float]] = []
    for code in codes:
        c6 = _code6(code)
        if len(c6) != 6:
            continue
        if c6 not in cache:
            cache[c6] = _read_bars(c6, start, end)
        by = {
            str(b.get("date") or "")[:10]: _f(b.get("close"))
            for b in cache[c6]
            if _f(b.get("close")) > 0
        }
        if by:
            per_code.append(by)
    if not per_code:
        return [None] * len(dates)
    # 每日等权相对首日
    first_vals: list[float] = []
    for by in per_code:
        for d in dates:
            v = by.get(str(d)[:10])
            if v:
                first_vals.append(v)
                break
        else:
            first_vals.append(0.0)
    out: list[float | None] = []
    for d in dates:
        ymd = str(d)[:10]
        rels = []
        for by, base in zip(per_code, first_vals, strict=False):
            if base <= 0:
                continue
            v = by.get(ymd)
            if v:
                rels.append(v / base)
        if not rels:
            out.append(None)
        else:
            out.append(round(100.0 * (sum(rels) / len(rels)), 3))
    return out


def _fractal_extrema(
    highs: list[float], lows: list[float]
) -> tuple[list[int], list[int]]:
    tops: list[int] = []
    bots: list[int] = []
    for i in range(2, len(highs) - 2):
        if (
            highs[i] >= highs[i - 1]
            and highs[i] >= highs[i - 2]
            and highs[i] >= highs[i + 1]
            and highs[i] >= highs[i + 2]
        ):
            tops.append(i)
        if (
            lows[i] <= lows[i - 1]
            and lows[i] <= lows[i - 2]
            and lows[i] <= lows[i + 1]
            and lows[i] <= lows[i + 2]
        ):
            bots.append(i)
    return tops, bots


def fractal_score(bars: list[dict[str, Any]]) -> float | None:
    """日线分型评分 0–100；样本不足返回 None。"""
    if not bars or len(bars) < 7:
        return None
    highs = [_f(b.get("high")) for b in bars]
    lows = [_f(b.get("low")) for b in bars]
    closes = [_f(b.get("close")) for b in bars]
    n = len(bars)
    tops, bots = _fractal_extrema(highs, lows)
    window = bars[-60:] if len(bars) >= 60 else bars
    wh = max((_f(b.get("high")) for b in window), default=0)
    wl = min((_f(b.get("low")) for b in window if _f(b.get("low")) > 0), default=0)
    last = closes[-1] if closes else 0
    if wh <= wl or last <= 0:
        return None
    pos = (last - wl) / (wh - wl)  # 0..1
    score = 25.0 + 35.0 * pos
    # 近 10 日底分型加分；顶分型减分
    last_bot = bots[-1] if bots else -999
    last_top = tops[-1] if tops else -999
    if n - 1 - last_bot <= 10:
        score += 25.0
    if n - 1 - last_top <= 10:
        score -= 12.0
    if last_bot > last_top:
        score += 15.0
    # 近 5 日收涨倾斜
    if len(closes) >= 5 and closes[-1] > closes[-5]:
        score += 8.0
    return round(max(0.0, min(100.0, score)), 1)


def theme_members_from_board(
    label: str,
    board: dict[str, Any] | None,
) -> list[dict[str, str]]:
    """从行业日榜 items 取该题材成分。"""
    lab = str(label or "").strip()
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for it in (board or {}).get("items") or []:
        name = str(it.get("label") or it.get("name") or "").strip()
        if name != lab and not (name.startswith(lab) or lab.startswith(name)):
            continue
        for s in it.get("stocks") or []:
            c = _code6(s.get("code"))
            if len(c) != 6 or c in seen:
                continue
            seen.add(c)
            out.append({"code": c, "name": str(s.get("name") or "")})
    return out


def _raw_stock_map(label: str, board: dict[str, Any] | None) -> dict[str, dict]:
    raw_by_code: dict[str, dict[str, Any]] = {}
    lab = str(label or "").strip()
    for item in (board or {}).get("items") or []:
        name = str(item.get("label") or item.get("name") or "").strip()
        if name != lab and not (name.startswith(lab) or lab.startswith(name)):
            continue
        for stock in item.get("stocks") or []:
            code = _code6(stock.get("code"))
            if len(code) == 6:
                raw_by_code[code] = stock if isinstance(stock, dict) else {}
    return raw_by_code


def _score_theme_members(
    members: list[dict[str, str]],
    raw_by_code: dict[str, dict],
    cache: dict[str, list[dict[str, Any]]],
    start_ext: str,
    end: str,
) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    for member in members:
        code = member["code"]
        score = None
        if _tdx_enabled():
            if code not in cache:
                cache[code] = _read_bars(code, start_ext, end)
            score = fractal_score(cache[code])
        if score is None:
            score = proxy_fractal_score(raw_by_code.get(code) or member)
        scored.append(
            {
                "code": code,
                "name": member.get("name") or "",
                "fractal_score": score,
            }
        )
    return scored


def build_theme_panel(
    label: str,
    *,
    dates: list[str],
    board: dict[str, Any] | None,
    zs_map: dict[str, str] | None = None,
    bar_cache: dict[str, list[dict[str, Any]]] | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """单题材：指数序列 + 分型评分表。"""
    ds = [str(d)[:10] for d in dates]
    start = ds[0] if ds else ""
    end = ds[-1] if ds else ""
    # 多取一段历史算分型
    start_ext = start
    try:
        from datetime import datetime, timedelta

        start_ext = (
            datetime.strptime(start.replace("-", ""), "%Y%m%d") - timedelta(days=90)
        ).strftime("%Y-%m-%d")
    except Exception:
        pass

    zs = resolve_zs_code(label, zs_map)
    bk_meta = resolve_bk_meta(label)
    cache = bar_cache if bar_cache is not None else {}
    index_src = "missing"
    index: list[float | None] = [None] * len(ds)

    # 1) 行业日涨跌快照复利（不依赖 vipdoc）
    snap_idx = industry_pct_index(label, ds)
    if any(v is not None for v in snap_idx):
        index = snap_idx
        index_src = "industry_pct_snap"

    # 2) 可选：TDX 880 指数日线覆盖
    if zs and _tdx_enabled():
        key = f"sh{zs}"
        if key not in cache:
            cache[key] = _read_bars(f"sh{zs}", start, end)
        if cache[key]:
            index = bars_to_index(cache[key], ds)
            index_src = f"tdx_zs:{zs}"

    members = theme_members_from_board(label, board)
    if index_src == "missing" and members and _tdx_enabled():
        codes = [m["code"] for m in members]
        index = equal_weight_index(codes, ds, start=start, end=end, bar_cache=cache)
        if any(v is not None for v in index):
            index_src = "equal_weight_members"

    # 分型评分：优先日线分型；否则涨停榜字段代理
    raw_by_code = _raw_stock_map(label, board)
    scored = _score_theme_members(members, raw_by_code, cache, start_ext, end)
    scored.sort(key=lambda x: (-float(x["fractal_score"]), x["code"]))
    theme_stock_score = (
        round(float(median([float(x["fractal_score"]) for x in scored])), 1)
        if scored
        else None
    )
    qualified = [
        x
        for x in scored
        if theme_stock_score is None
        or float(x["fractal_score"]) >= float(theme_stock_score)
    ]
    top = qualified[: max(1, int(top_k))]

    last_idx = next((v for v in reversed(index) if v is not None), None)
    first_idx = next((v for v in index if v is not None), None)
    chg = None
    if last_idx is not None and first_idx is not None and first_idx:
        chg = round(last_idx - first_idx, 2)

    return {
        "label": label,
        "bk": bk_meta.get("bk"),
        "full_name": bk_meta.get("full_name") or label,
        "zs_code": zs,
        "index_source": index_src,
        "index": index,
        "index_chg": chg,
        "theme_stock_score": theme_stock_score,
        "member_n": len(members),
        "scored_n": len(scored),
        "top_stocks": top,
    }


def build_theme_panels(
    labels: list[str],
    *,
    dates: list[str],
    board: dict[str, Any] | None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    zs_map = load_tdx_zs_map()
    cache: dict[str, list[dict[str, Any]]] = {}
    panels = []
    for lab in labels:
        try:
            panels.append(
                build_theme_panel(
                    lab,
                    dates=dates,
                    board=board,
                    zs_map=zs_map,
                    bar_cache=cache,
                    top_k=top_k,
                )
            )
        except Exception:
            logger.exception("theme panel failed %s", lab)
            panels.append(
                {
                    "label": lab,
                    "index_source": "error",
                    "index": [None] * len(dates),
                    "theme_stock_score": None,
                    "top_stocks": [],
                    "member_n": 0,
                    "scored_n": 0,
                }
            )
    return panels
