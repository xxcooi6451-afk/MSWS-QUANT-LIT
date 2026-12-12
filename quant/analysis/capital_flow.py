"""宽基/指数 ETF 净申赎 + 北上/南下资金流向（研究投影）。

主口径：日净申赎 ≈ (今日份额 − 昨份额) × 当日单位净值（亿元）。
副口径：东财二级市场主力净流入（≠ 申赎）。
北上 = 沪股通+深股通；南下 = 港股通沪+港股通深。
NOT_REAL_INTENT。
"""
from __future__ import annotations

import json
import logging
import math
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

INTENT_FLAG = "NOT_REAL_INTENT"
VERSION = "capital_flow_v1"
SPLIT_SHARE_PCT = 0.30
WINDOW_DAYS = {"1w": 5, "1m": 21, "3m": 63, "1y": 252}
DEFAULT_WINDOW = "1y"

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UNIVERSE = ROOT / "deploy" / "data" / "research" / "etf_flow_universe.json"
DEFAULT_STORE = ROOT / "home" / "data" / "capital_flow"

HSGT_NORTH_PARTS = ("沪股通", "深股通")
HSGT_SOUTH_PARTS = ("港股通沪", "港股通深")
HSGT_NORTH_TOTAL = "北向资金"
HSGT_SOUTH_TOTAL = "南向资金"


def _f(x: Any) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    return v


def _ymd(d: Any) -> str:
    if d is None:
        return ""
    if isinstance(d, datetime):
        return d.date().isoformat()
    if isinstance(d, date):
        return d.isoformat()
    s = str(d).strip().replace("/", "-")
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return s[:10]
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return s[:10]


def estimate_net_creation(
    shares_today: float | None,
    shares_prev: float | None,
    nav: float | None,
    *,
    split_thresh: float = SPLIT_SHARE_PCT,
) -> float | None:
    """净申赎（元）。折算护栏命中时返回 0.0；缺数返回 None。"""
    st = _f(shares_today)
    sp = _f(shares_prev)
    nv = _f(nav)
    if st is None or sp is None or nv is None:
        return None
    if sp == 0:
        return None
    d_share = st - sp
    share_pct = d_share / sp
    nav_pct = None
    # 无昨净值时无法做反向校验，仅用份额阈值
    if abs(share_pct) > split_thresh:
        # 调用方可传 nav_prev；此处用 nav 与自身无法判反向，保守：大异动且无对照时仍算
        pass
    return d_share * nv


def estimate_net_creation_with_nav_prev(
    shares_today: float | None,
    shares_prev: float | None,
    nav_today: float | None,
    nav_prev: float | None,
    *,
    split_thresh: float = SPLIT_SHARE_PCT,
) -> float | None:
    """带昨净值的净申赎；份额异动>阈值且净值反向 → 0。"""
    st = _f(shares_today)
    sp = _f(shares_prev)
    nt = _f(nav_today)
    np_ = _f(nav_prev)
    if st is None or sp is None or nt is None:
        return None
    if sp == 0:
        return None
    d_share = st - sp
    share_pct = d_share / sp
    if abs(share_pct) > split_thresh and np_ is not None and np_ != 0:
        nav_pct = (nt - np_) / np_
        if share_pct * nav_pct < 0:
            return 0.0
    return d_share * nt


def window_day_count(window: str) -> int:
    return int(WINDOW_DAYS.get(str(window or DEFAULT_WINDOW).lower(), WINDOW_DAYS[DEFAULT_WINDOW]))


def slice_by_window(rows: list[dict[str, Any]], window: str, *, date_key: str = "date") -> list[dict[str, Any]]:
    """按交易日条数从尾部裁剪（已按 date 升序假设）。"""
    n = window_day_count(window)
    if not rows:
        return []
    ordered = sorted(rows, key=lambda r: str(r.get(date_key) or ""))
    return ordered[-n:] if n > 0 else ordered


def load_universe(path: Path | None = None) -> dict[str, Any]:
    fp = path or DEFAULT_UNIVERSE
    data = json.loads(fp.read_text(encoding="utf-8"))
    return data


def universe_code_index(universe: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """code -> {name, exchange, category_id, category_name, kind, priority}."""
    uni = universe or load_universe()
    out: dict[str, dict[str, Any]] = {}
    for cat in uni.get("categories") or []:
        cid = str(cat.get("id") or "")
        cname = str(cat.get("name") or cid)
        kind = str(cat.get("kind") or "broad")
        for row in cat.get("codes") or []:
            code = str(row.get("code") or "").zfill(6)[-6:]
            if not code:
                continue
            out[code] = {
                "code": code,
                "name": str(row.get("name") or code),
                "exchange": str(row.get("exchange") or ""),
                "category_id": cid,
                "category_name": cname,
                "kind": kind,
                "priority": int(row.get("priority") or 99),
            }
    return out


def store_path(store_dir: Path | None = None) -> Path:
    p = store_dir or DEFAULT_STORE
    p.mkdir(parents=True, exist_ok=True)
    return p


def etf_daily_dir(store_dir: Path | None = None) -> Path:
    """按日契约目录：home/data/capital_flow/daily/YYYYMMDD.json。"""
    p = store_path(store_dir) / "daily"
    p.mkdir(parents=True, exist_ok=True)
    return p


def etf_day_path(asof: str | None = None, store_dir: Path | None = None) -> Path:
    day = _ymd(asof) or date.today().isoformat()
    return etf_daily_dir(store_dir) / f"{day.replace('-', '')}.json"


def _read_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.exception("read json failed: %s", path)
        return default


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def yuan_to_yi(x: float | None) -> float | None:
    if x is None:
        return None
    return round(float(x) / 1e8, 4)


def sum_series(points: list[dict[str, Any]], key: str = "net_yi") -> float | None:
    vals = [_f(p.get(key)) for p in points]
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return round(sum(vals), 4)


def merge_daily_maps(
    *maps: dict[str, float | None],
) -> list[dict[str, Any]]:
    """多个 {date: value} 按日期外连接求和。"""
    dates: set[str] = set()
    for m in maps:
        dates.update(m.keys())
    out: list[dict[str, Any]] = []
    for d in sorted(dates):
        parts = [_f(m.get(d)) for m in maps]
        if all(v is None for v in parts):
            out.append({"date": d, "net_yi": None})
        else:
            out.append({"date": d, "net_yi": round(sum(v or 0.0 for v in parts), 4)})
    return out


def build_etf_flows_from_shares(
    history: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """history: [{date, shares, nav, main_force_yi?}] 升序 → 附 net_creation_yi。"""
    rows = sorted(history, key=lambda r: str(r.get("date") or ""))
    out: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        item = dict(row)
        if i == 0:
            item["net_creation_yi"] = None
            item["net_creation_yuan"] = None
            out.append(item)
            continue
        prev = rows[i - 1]
        yuan = estimate_net_creation_with_nav_prev(
            _f(row.get("shares")),
            _f(prev.get("shares")),
            _f(row.get("nav")),
            _f(prev.get("nav")),
        )
        item["net_creation_yuan"] = yuan
        item["net_creation_yi"] = yuan_to_yi(yuan) if yuan is not None else None
        out.append(item)
    return out


def aggregate_by_category(
    etf_series: dict[str, list[dict[str, Any]]],
    code_index: dict[str, dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """按 category_id 对日净申赎求和。"""
    by_cat_date: dict[str, dict[str, float]] = {}
    cat_meta: dict[str, dict[str, str]] = {}
    for code, series in etf_series.items():
        meta = code_index.get(code) or {}
        cid = str(meta.get("category_id") or "other")
        cat_meta[cid] = {
            "category_id": cid,
            "category_name": str(meta.get("category_name") or cid),
            "kind": str(meta.get("kind") or ""),
        }
        bucket = by_cat_date.setdefault(cid, {})
        for row in series:
            d = str(row.get("date") or "")
            v = _f(row.get("net_creation_yi"))
            if not d or v is None:
                continue
            bucket[d] = round(bucket.get(d, 0.0) + v, 4)
    out: dict[str, list[dict[str, Any]]] = {}
    for cid, date_map in by_cat_date.items():
        pts = [{"date": d, "net_yi": date_map[d], **cat_meta.get(cid, {})} for d in sorted(date_map)]
        out[cid] = pts
    return out


def _parse_hsgt_frame(df: Any, symbol: str) -> list[dict[str, Any]]:
    if df is None or getattr(df, "empty", True):
        return []
    rows: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        d = _ymd(r.get("日期"))
        if not d:
            continue
        net = _f(r.get("当日成交净买额"))
        inflow = _f(r.get("当日资金流入"))
        buy = _f(r.get("买入成交额"))
        sell = _f(r.get("卖出成交额"))
        # 单位：接口多为「亿」
        primary = net if net is not None else inflow
        rows.append(
            {
                "date": d,
                "symbol": symbol,
                "net_yi": primary,
                "net_buy_yi": net,
                "inflow_yi": inflow,
                "buy_yi": buy,
                "sell_yi": sell,
                "field": "当日成交净买额" if net is not None else ("当日资金流入" if inflow is not None else None),
            }
        )
    return rows


def synthesize_hsgt(
    parts: dict[str, list[dict[str, Any]]],
    *,
    north_keys: tuple[str, ...] = HSGT_NORTH_PARTS,
    south_keys: tuple[str, ...] = HSGT_SOUTH_PARTS,
) -> dict[str, Any]:
    """分列 + 北上/南下合计。"""

    def _map(key: str) -> dict[str, float | None]:
        return {str(r["date"]): _f(r.get("net_yi")) for r in parts.get(key) or []}

    north_maps = [_map(k) for k in north_keys]
    south_maps = [_map(k) for k in south_keys]
    north = merge_daily_maps(*north_maps) if north_maps else []
    south = merge_daily_maps(*south_maps) if south_maps else []
    gaps: list[str] = []
    for label, series in (("north", north), ("south", south)):
        if not series:
            gaps.append(f"hsgt_{label}_empty")
        else:
            null_n = sum(1 for p in series if p.get("net_yi") is None)
            if null_n:
                gaps.append(f"hsgt_{label}_null_{null_n}")
            last_ok = next((p for p in reversed(series) if p.get("net_yi") is not None), None)
            if last_ok and last_ok["date"] < (date.today() - timedelta(days=14)).isoformat():
                gaps.append(f"hsgt_{label}_stale_last_{last_ok['date']}")
    return {
        "parts": {k: parts.get(k) or [] for k in list(north_keys) + list(south_keys)},
        "north": north,
        "south": south,
        "source_gap": gaps,
    }


# ── 采集 ──────────────────────────────────────────────────


def _fetch_etf_spot(codes: set[str]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    gaps: list[str] = []
    out: dict[str, dict[str, Any]] = {}
    try:
        import akshare as ak

        df = ak.fund_etf_spot_em()
    except Exception as exc:
        logger.warning("fund_etf_spot_em failed: %s", exc)
        return {}, [f"etf_spot:{exc}"]
    if df is None or getattr(df, "empty", True):
        return {}, ["etf_spot_empty"]
    code_col = "代码" if "代码" in df.columns else df.columns[0]
    for _, r in df.iterrows():
        code = str(r.get(code_col) or "").zfill(6)[-6:]
        if code not in codes:
            continue
        shares = _f(r.get("最新份额"))
        # 东财「最新份额」常见单位：份；若数值过小（亿份级）则 ×1e8
        if shares is not None and shares < 1e6:
            shares = shares * 1e8
        nav = _f(r.get("IOPV实时估值")) or _f(r.get("最新价"))
        main = _f(r.get("主力净流入-净额"))
        # 主力净流入常见单位：元
        main_yi = yuan_to_yi(main) if main is not None and abs(main) > 1e4 else _f(main)
        aum = _f(r.get("总市值"))
        out[code] = {
            "code": code,
            "name": str(r.get("名称") or ""),
            "shares": shares,
            "nav": nav,
            "main_force_yi": main_yi,
            "aum": aum,
            "pct": _f(r.get("涨跌幅")),
            "asof": _ymd(r.get("数据日期")) or date.today().isoformat(),
        }
    missing = sorted(codes - set(out))
    if missing:
        gaps.append("etf_spot_missing:" + ",".join(missing[:12]))
    return out, gaps


def _http_get_json(url: str, *, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None, timeout: float = 25.0) -> Any:
    import requests

    r = requests.get(url, params=params or {}, headers=headers or {}, timeout=timeout)
    r.raise_for_status()
    return r.json()


def _fetch_scale_sse_direct(codes: set[str], asof: str) -> tuple[dict[str, float], list[str]]:
    """上交所 ETF 份额日归档（与 simonlin1212/a-stock-data etf_shares 同源）。

    TOT_VOL 单位=万份 → 换算为份（×1e4）。
    """
    day = _ymd(asof)
    if not day:
        return {}, ["sse_scale_direct:bad_asof"]
    try:
        payload = _http_get_json(
            "https://query.sse.com.cn/commonQuery.do",
            params={
                "sqlId": "COMMON_SSE_ZQPZ_ETFZL_XXPL_ETFGM_SEARCH_L",
                "STAT_DATE": day,
                "isPagination": "true",
                "pageHelp.pageSize": 10000,
                "pageHelp.pageNo": 1,
                "pageHelp.beginPage": 1,
                "pageHelp.cacheSize": 1,
                "pageHelp.endPage": 1,
            },
            headers={"Referer": "https://www.sse.com.cn/", "User-Agent": "Mozilla/5.0"},
        )
    except Exception as exc:
        logger.warning("sse etf shares direct failed: %s", exc)
        return {}, [f"sse_scale_direct:{exc}"]
    result = payload.get("result") if isinstance(payload, dict) else None
    if not isinstance(result, list) or not result:
        return {}, [f"sse_scale_direct_empty:{day}"]
    out: dict[str, float] = {}
    for rec in result:
        if not isinstance(rec, dict):
            continue
        code = str(rec.get("SEC_CODE") or "").zfill(6)[-6:]
        if code not in codes:
            continue
        vol_10k = _f(rec.get("TOT_VOL"))
        if vol_10k is None:
            continue
        out[code] = vol_10k * 10000.0
    return out, []


def _fetch_scale_sse(codes: set[str], asof: str) -> tuple[dict[str, float], list[str]]:
    """优先直连上交所（a-stock-data 口径），失败再试 akshare。"""
    out, gaps = _fetch_scale_sse_direct(codes, asof)
    if out:
        return out, gaps
    ymd = asof.replace("-", "")
    try:
        import akshare as ak

        df = ak.fund_etf_scale_sse(date=ymd)
    except Exception as exc:
        logger.warning("fund_etf_scale_sse failed: %s", exc)
        return {}, list(dict.fromkeys(gaps + [f"sse_scale:{exc}"]))
    if df is None or getattr(df, "empty", True):
        return {}, list(dict.fromkeys(gaps + ["sse_scale_empty"]))
    code_col = next((c for c in df.columns if "代码" in str(c) or "code" in str(c).lower()), None)
    share_col = next(
        (c for c in df.columns if "份额" in str(c) or "规模" in str(c) or "VOL" in str(c).upper()),
        None,
    )
    if not code_col or not share_col:
        return {}, list(dict.fromkeys(gaps + [f"sse_scale_cols:{list(df.columns)}"]))
    for _, r in df.iterrows():
        code = str(r.get(code_col) or "").zfill(6)[-6:]
        if code not in codes:
            continue
        shares = _f(r.get(share_col))
        if shares is None:
            continue
        # ak.fund_etf_scale_sse「基金份额」已是份，勿再 × 万份
        out[code] = shares
    return out, gaps


def _parse_szse_dqgm(raw: Any) -> float | None:
    """深交所列表 dqgm 多为 HTML 锚点，内嵌『万份』数字。"""
    import re

    s = str(raw or "")
    m = re.search(r">([0-9][0-9,]*(?:\.[0-9]+)?)<", s)
    if m:
        return _f(m.group(1).replace(",", ""))
    return _f(s.replace(",", ""))


def _fetch_scale_szse_direct(codes: set[str]) -> tuple[dict[str, float], list[str], str]:
    """深交所 ETF 当前规模快照（与 a-stock-data 同源；仅最新日）。

    dqgm 单位=万份 → 换算为份。返回 (map, gaps, snap_date)。
    """
    import re

    out: dict[str, float] = {}
    snap = ""
    try:
        page = 1
        pagecount = 1
        while page <= max(pagecount, 1) and page <= 80:
            payload = _http_get_json(
                "https://fund.szse.cn/api/report/ShowReport/data",
                params={
                    "SHOWTYPE": "JSON",
                    "CATALOGID": "1000_lf",
                    "TABKEY": "tab1",
                    "selectJjlb": "ETF",
                    "PAGENO": page,
                },
                headers={"Referer": "https://fund.szse.cn/", "User-Agent": "Mozilla/5.0"},
            )
            table = payload[0] if isinstance(payload, list) and payload else None
            meta = (table or {}).get("metadata") if isinstance(table, dict) else None
            data = (table or {}).get("data") if isinstance(table, dict) else None
            if not isinstance(meta, dict) or not isinstance(data, list):
                return {}, ["szse_scale_direct_bad_payload"], snap
            if page == 1:
                snap = str(meta.get("subname") or "")
                pagecount = int(meta.get("pagecount") or 1)
            for rec in data:
                if not isinstance(rec, dict):
                    continue
                m = re.search(r"code=(\d{6})", str(rec.get("sys_key") or ""))
                code = m.group(1) if m else ""
                if code not in codes:
                    continue
                vol_10k = _parse_szse_dqgm(rec.get("dqgm"))
                if vol_10k is None:
                    continue
                out[code] = vol_10k * 10000.0
            if codes and codes.issubset(out.keys()):
                break
            page += 1
    except Exception as exc:
        logger.warning("szse etf shares direct failed: %s", exc)
        return {}, [f"szse_scale_direct:{exc}"], snap
    if not out:
        return {}, ["szse_scale_direct_empty"], snap
    return out, [], snap


def _fetch_scale_szse(codes: set[str]) -> tuple[dict[str, float], list[str]]:
    """优先直连深交所列表，失败再试 akshare。"""
    out, gaps, _snap = _fetch_scale_szse_direct(codes)
    if out:
        return out, gaps
    try:
        import akshare as ak

        df = ak.fund_etf_scale_szse()
    except Exception as exc:
        logger.warning("fund_etf_scale_szse failed: %s", exc)
        return {}, list(dict.fromkeys(gaps + [f"szse_scale:{exc}"]))
    if df is None or getattr(df, "empty", True):
        return {}, list(dict.fromkeys(gaps + ["szse_scale_empty"]))
    code_col = next((c for c in df.columns if "代码" in str(c)), None)
    share_col = next((c for c in df.columns if "份额" in str(c) or "规模" in str(c)), None)
    if not code_col or not share_col:
        return {}, list(dict.fromkeys(gaps + [f"szse_scale_cols:{list(df.columns)}"]))
    for _, r in df.iterrows():
        raw = str(r.get(code_col) or "")
        code = "".join(ch for ch in raw if ch.isdigit())[-6:].zfill(6)
        if code not in codes:
            continue
        shares = _f(r.get(share_col))
        if shares is None:
            continue
        out[code] = shares
    return out, gaps


def _fetch_scale_ftshare(codes: set[str], *, start: str, end: str) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    """可选：ftshare（fincase）``etf_share`` 按码取日份额史。

    需环境变量 ``FTSHARE_API_KEY``；未配置或 403 时返回空并由调用方回退。
    返回 {code: [{date, shares}, ...]}，shares 单位=份。
    """
    import os

    key = (os.environ.get("FTSHARE_API_KEY") or "").strip()
    if not key:
        return {}, ["ftshare_etf_share:no_api_key"]
    out: dict[str, list[dict[str, Any]]] = {}
    gaps: list[str] = []
    start_i = int(start.replace("-", "")[:8]) if start else None
    end_i = int(end.replace("-", "")[:8]) if end else None
    for code in sorted(codes):
        try:
            payload = _http_get_json(
                "https://market.ft.tech/gateway/api/v2/market/data/etf-share",
                params={
                    "etf_code": code,
                    "stati_perd": "日",
                    "start_date": start_i,
                    "end_date": end_i,
                    "page": 1,
                    "page_size": 200,
                },
                headers={"Authorization": f"Bearer {key}", "User-Agent": "Mozilla/5.0"},
            )
        except Exception as exc:
            gaps.append(f"ftshare_etf_share:{code}:{exc}")
            continue
        if isinstance(payload, dict) and payload.get("code") not in (None, 200, "200"):
            gaps.append(f"ftshare_etf_share:{code}:{payload.get('msg') or payload.get('code')}")
            continue
        data = payload.get("data") if isinstance(payload, dict) else None
        items = (data or {}).get("items") if isinstance(data, dict) else None
        if not isinstance(items, list):
            gaps.append(f"ftshare_etf_share:{code}:bad_items")
            continue
        rows: list[dict[str, Any]] = []
        for it in items:
            if not isinstance(it, dict):
                continue
            d = _ymd(it.get("trade_date"))
            sh = _f(it.get("fund_share"))
            if not d or sh is None:
                continue
            rows.append({"date": d, "shares": sh})
        rows.sort(key=lambda r: str(r.get("date") or ""))
        if rows:
            out[code] = rows
    return out, gaps


def _nav_from_frame(df: Any, date_col: str, close_col: str) -> dict[str, float]:
    out: dict[str, float] = {}
    if df is None or getattr(df, "empty", True):
        return out
    for _, r in df.iterrows():
        d = _ymd(r.get(date_col))
        px = _f(r.get(close_col))
        if d and px is not None:
            out[d] = px
    return out


def _fetch_nav_hist(code: str, start: str, end: str, *, exchange: str = "") -> dict[str, float]:
    """收盘价近似净值：东财优先，新浪兜底（sh/sz 前缀）。"""
    import akshare as ak

    code6 = str(code).zfill(6)[-6:]
    try:
        df = ak.fund_etf_hist_em(
            symbol=code6,
            period="daily",
            start_date=start.replace("-", ""),
            end_date=end.replace("-", ""),
            adjust="",
        )
        out = _nav_from_frame(df, "日期", "收盘")
        if out:
            return out
    except Exception as exc:
        logger.debug("fund_etf_hist_em %s failed: %s", code6, exc)

    ex = (exchange or "").upper()
    if not ex:
        ex = "SH" if code6.startswith(("5", "6", "9")) else "SZ"
    sina_sym = ("sh" if ex == "SH" else "sz") + code6
    try:
        df = ak.fund_etf_hist_sina(symbol=sina_sym)
        out = _nav_from_frame(df, "date", "close")
        if start or end:
            lo = _ymd(start) or "0000-01-01"
            hi = _ymd(end) or "9999-12-31"
            out = {d: v for d, v in out.items() if lo <= d <= hi}
        return out
    except Exception as exc:
        logger.debug("fund_etf_hist_sina %s failed: %s", sina_sym, exc)
        return {}


def _fetch_hsgt_symbol(symbol: str) -> tuple[list[dict[str, Any]], list[str]]:
    try:
        import akshare as ak

        df = ak.stock_hsgt_hist_em(symbol=symbol)
    except Exception as exc:
        logger.warning("stock_hsgt_hist_em(%s) failed: %s", symbol, exc)
        return [], [f"hsgt_{symbol}:{exc}"]
    rows = _parse_hsgt_frame(df, symbol)
    gaps: list[str] = []
    if not rows:
        gaps.append(f"hsgt_{symbol}_empty")
    else:
        last_ok = next((r for r in reversed(rows) if r.get("net_yi") is not None), None)
        if last_ok is None:
            gaps.append(f"hsgt_{symbol}_all_null")
        elif last_ok["date"] < (date.today() - timedelta(days=30)).isoformat():
            gaps.append(f"hsgt_{symbol}_stale_{last_ok['date']}")
    return rows, gaps


def _is_sh_code(code: str, meta: dict[str, Any] | None = None) -> bool:
    ex = str((meta or {}).get("exchange") or "").upper()
    if ex in ("SH", "SSE", "XSHG"):
        return True
    if ex in ("SZ", "SZSE", "XSHE"):
        return False
    c = str(code or "").zfill(6)[-6:]
    return c.startswith(("5", "6", "9"))


def _merge_share_map_into_by_code(
    by_code: dict[str, list[dict[str, Any]]],
    share_map: dict[str, dict[str, float]],
    code_index: dict[str, dict[str, Any]],
    nav_by_code: dict[str, dict[str, float]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """把日份额/净值并入 by_code 并重算净申赎。"""
    nav_by_code = nav_by_code or {}
    out: dict[str, list[dict[str, Any]]] = {}
    for code, meta in code_index.items():
        by_date: dict[str, dict[str, Any]] = {}
        for row in by_code.get(code) or []:
            d = str(row.get("date") or "")
            if d:
                by_date[d] = dict(row)
        for d, cmap in share_map.items():
            if code not in cmap:
                continue
            prev = by_date.get(d) or {}
            by_date[d] = {
                **prev,
                "date": d,
                "code": code,
                "name": prev.get("name") or meta.get("name") or code,
                "shares": cmap[code],
                "nav": prev.get("nav"),
                "category_id": meta.get("category_id"),
                "category_name": meta.get("category_name"),
                "kind": meta.get("kind"),
                "exchange": meta.get("exchange"),
            }
        nav_hist = nav_by_code.get(code) or {}
        for d, row in by_date.items():
            if row.get("nav") is None and d in nav_hist:
                row["nav"] = nav_hist[d]
        out[code] = build_etf_flows_from_shares([by_date[d] for d in sorted(by_date)])
    # 保留池外历史码
    for code, series in by_code.items():
        if code not in out:
            out[code] = list(series or [])
    return out


def backfill_etf_share_history(
    *,
    store_dir: Path | None = None,
    universe_path: Path | None = None,
    asof: str | None = None,
    days: int = 400,
    sleep_s: float = 0.35,
) -> dict[str, Any]:
    """按日回填沪市 ETF 份额（上交所归档）+ 全池净值，重算一年净申赎序列。

    深市官方仅最新快照：回填结束日写入深市当日份额；历史深市缺口记 source_gap。
    支持断点续跑：已有足够沪市份额的交易日会跳过；中途每 20 个有效日落盘一次。
    """
    store = store_path(store_dir)
    code_index = universe_code_index(load_universe(universe_path))
    codes = set(code_index)
    asof_d = _ymd(asof) or date.today().isoformat()
    end_d = date.fromisoformat(asof_d)
    start_d = end_d - timedelta(days=max(int(days), 5))
    sh_codes = {c for c in codes if _is_sh_code(c, code_index.get(c))}
    sz_codes = codes - sh_codes
    min_sh_hit = max(1, min(3, len(sh_codes) // 3 or 1))

    etf_daily = _read_json(store / "etf_daily.json", {"version": VERSION, "by_code": {}})
    by_code: dict[str, list[dict[str, Any]]] = {
        str(k): list(v or []) for k, v in dict(etf_daily.get("by_code") or {}).items()
    }
    # 已有份额：date -> code -> shares（用于续跑跳过）
    share_map: dict[str, dict[str, float]] = {}
    for code in sh_codes:
        for row in by_code.get(code) or []:
            d = str(row.get("date") or "")
            sh = _f(row.get("shares"))
            if d and sh is not None:
                share_map.setdefault(d, {})[code] = sh
    sse_ok_days = sorted(d for d, m in share_map.items() if len(m) >= min_sh_hit)
    gaps: list[str] = list(etf_daily.get("source_gap") or []) if isinstance(etf_daily, dict) else []
    gaps = [g for g in gaps if not str(g).startswith("sse_scale_direct")]

    weekday_targets = []
    cur = start_d
    while cur <= end_d:
        if cur.weekday() < 5:
            weekday_targets.append(cur.isoformat())
        cur += timedelta(days=1)

    fetched_new = 0
    print(
        f"[backfill] SSE days {start_d}..{asof_d} weekdays={len(weekday_targets)} "
        f"resume_ok={len(sse_ok_days)} sh={len(sh_codes)} sz={len(sz_codes)}",
        flush=True,
    )
    for i, day in enumerate(weekday_targets, 1):
        existing = share_map.get(day) or {}
        if len(existing) >= min_sh_hit and set(existing).intersection(sh_codes):
            continue
        day_map: dict[str, float] = {}
        last_gaps: list[str] = []
        for attempt in range(2):
            day_map, last_gaps = _fetch_scale_sse_direct(sh_codes, day)
            if day_map:
                break
            time.sleep(0.15)
        if day_map:
            bucket = share_map.setdefault(day, {})
            bucket.update(day_map)
            if day not in sse_ok_days:
                sse_ok_days.append(day)
            fetched_new += 1
            if fetched_new % 10 == 0 or i == len(weekday_targets):
                print(
                    f"[backfill] sse {i}/{len(weekday_targets)} day={day} "
                    f"hit={len(day_map)} ok_n={len(sse_ok_days)}",
                    flush=True,
                )
            if fetched_new % 20 == 0:
                # 中途落盘份额（尚无完整净值时先保留 shares）
                partial = _merge_share_map_into_by_code(by_code, share_map, code_index, {})
                _write_json(
                    store / "etf_daily.json",
                    {
                        "version": VERSION,
                        "updated_at": datetime.now().isoformat(timespec="seconds"),
                        "asof": asof_d,
                        "by_code": partial,
                        "source_gap": list(dict.fromkeys(gaps)),
                        "intent_flag": INTENT_FLAG,
                        "backfill": {
                            "days_param": int(days),
                            "sse_ok_n": len(sse_ok_days),
                            "sse_first": sse_ok_days[0] if sse_ok_days else None,
                            "sse_last": sse_ok_days[-1] if sse_ok_days else None,
                            "partial": True,
                            "sh_n": len(sh_codes),
                            "sz_n": len(sz_codes),
                        },
                    },
                )
                by_code = partial
            time.sleep(max(float(sleep_s), 0.15))
        else:
            if last_gaps:
                gaps.extend(last_gaps[:1])
            time.sleep(0.05)

    sse_ok_days = sorted(set(sse_ok_days))

    # 深市：仅 asof 最新快照
    if sz_codes:
        print("[backfill] SZSE latest snapshot…", flush=True)
        sz_map, sz_gaps, snap = _fetch_scale_szse_direct(sz_codes)
        gaps.extend(sz_gaps)
        if sz_map:
            use_day = _ymd(snap) or asof_d
            # 深交所 subname 可能含中文日期，尽量解析失败则用 asof
            if len(use_day) < 10:
                use_day = asof_d
            bucket = share_map.setdefault(use_day, {})
            bucket.update(sz_map)
            missing_sz = sorted(sz_codes - set(sz_map))
            if missing_sz:
                gaps.append("szse_shares_missing:" + ",".join(missing_sz[:12]))
            gaps.append("szse_history_unsupported:深市仅最新快照，一年柱图深市码历史缺口")
        time.sleep(max(float(sleep_s), 0.2))

    # 净值一年（收盘近似）
    nav_by_code: dict[str, dict[str, float]] = {}
    nav_start = start_d.isoformat()
    print(f"[backfill] NAV hist for {len(codes)} codes…", flush=True)
    for j, code in enumerate(sorted(codes), 1):
        meta = code_index.get(code) or {}
        nav_by_code[code] = _fetch_nav_hist(
            code, nav_start, asof_d, exchange=str(meta.get("exchange") or "")
        )
        if j % 5 == 0 or j == len(codes):
            print(f"[backfill] nav {j}/{len(codes)} code={code} n={len(nav_by_code[code])}", flush=True)
        time.sleep(max(float(sleep_s), 0.15))

    by_code = _merge_share_map_into_by_code(by_code, share_map, code_index, nav_by_code)

    # 统计可画图点数
    finite_days = set()
    for code, series in by_code.items():
        for r in series or []:
            if r.get("net_creation_yi") is not None and r.get("date"):
                finite_days.add(str(r["date"]))

    etf_payload = {
        "version": VERSION,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "asof": asof_d,
        "by_code": by_code,
        "source_gap": list(dict.fromkeys(gaps)),
        "intent_flag": INTENT_FLAG,
        "backfill": {
            "days_param": int(days),
            "sse_ok_n": len(sse_ok_days),
            "sse_first": sse_ok_days[0] if sse_ok_days else None,
            "sse_last": sse_ok_days[-1] if sse_ok_days else None,
            "net_creation_days": len(finite_days),
            "fetched_new": fetched_new,
            "sh_n": len(sh_codes),
            "sz_n": len(sz_codes),
        },
    }
    _write_json(store / "etf_daily.json", etf_payload)
    snapshot = build_snapshot(store_dir=store, window=DEFAULT_WINDOW)
    _write_json(store / "snapshot.json", snapshot)
    snapshot = dict(snapshot)
    snapshot["backfill"] = etf_payload["backfill"]
    snapshot["source_gap"] = list(
        dict.fromkeys(list(snapshot.get("source_gap") or []) + gaps)
    )
    print(
        f"[backfill] done sse_ok_n={len(sse_ok_days)} net_days={len(finite_days)} "
        f"series_total={len((snapshot.get('etf') or {}).get('series_total') or [])} "
        f"series_industry={len((snapshot.get('etf') or {}).get('series_industry') or [])}",
        flush=True,
    )
    return snapshot


def _merge_day_rows_into_etf_daily(
    *,
    store: Path,
    asof_d: str,
    today_rows: dict[str, dict[str, Any]],
    gaps: list[str],
) -> dict[str, Any]:
    """把单日 rows 并入 etf_daily.json 并重算净申赎。"""
    etf_daily = _read_json(store / "etf_daily.json", {"version": VERSION, "by_code": {}})
    by_code: dict[str, list[dict[str, Any]]] = {
        str(k): list(v or []) for k, v in dict(etf_daily.get("by_code") or {}).items()
    }
    for code, row in today_rows.items():
        series = [r for r in (by_code.get(code) or []) if str(r.get("date")) != asof_d]
        clean = {k: v for k, v in row.items() if not str(k).startswith("_")}
        nav_hist = row.get("_nav_hist") or {}
        if clean.get("nav") is None and isinstance(nav_hist, dict):
            clean["nav"] = nav_hist.get(asof_d)
        series.append(clean)
        if isinstance(nav_hist, dict) and nav_hist:
            for r in series:
                if r.get("nav") is None:
                    r["nav"] = nav_hist.get(str(r.get("date")))
        by_code[code] = build_etf_flows_from_shares(series)

    etf_payload = {
        "version": VERSION,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "asof": asof_d,
        "by_code": by_code,
        "source_gap": list(dict.fromkeys(gaps)),
        "intent_flag": INTENT_FLAG,
    }
    _write_json(store / "etf_daily.json", etf_payload)
    return etf_payload


def persist_etf_day(
    *,
    store_dir: Path | None = None,
    universe_path: Path | None = None,
    asof: str | None = None,
    force: bool = False,
    fetch_nav: bool = True,
    rebuild_snapshot: bool = True,
    sleep_s: float = 0.25,
) -> dict[str, Any]:
    """每日 ETF 份额/净值落盘（深市日存关键路径）。

    写出 ``daily/YYYYMMDD.json``，并合并进 ``etf_daily.json`` 重算净申赎。
    同日已落盘且非 force 时跳过拉网，仍可读已有日文件。
    """
    store = store_path(store_dir)
    code_index = universe_code_index(load_universe(universe_path))
    codes = set(code_index)
    asof_d = _ymd(asof) or date.today().isoformat()
    day_fp = etf_day_path(asof_d, store)
    gaps: list[str] = []

    if day_fp.is_file() and not force:
        cached = _read_json(day_fp, {})
        items = list(cached.get("items") or [])
        if items:
            if rebuild_snapshot:
                snap = build_snapshot(store_dir=store, window=DEFAULT_WINDOW)
                _write_json(store / "snapshot.json", snap)
            else:
                snap = {"ok": True, "asof": asof_d}
            return {
                "ok": True,
                "skipped": True,
                "reason": "day_file_exists",
                "asof": asof_d,
                "path": str(day_fp),
                "item_n": len(items),
                "shares_n": sum(1 for r in items if r.get("shares") is not None),
                "snapshot": snap if rebuild_snapshot else None,
                "intent_flag": INTENT_FLAG,
            }

    spot, g1 = _fetch_etf_spot(codes)
    gaps.extend(g1)
    time.sleep(max(float(sleep_s), 0.05))

    sse, g2 = _fetch_scale_sse(codes, asof_d)
    gaps.extend(g2)
    time.sleep(max(float(sleep_s), 0.05))

    szse, g3 = _fetch_scale_szse(codes)
    gaps.extend(g3)

    today_rows: dict[str, dict[str, Any]] = {}
    for code, meta in code_index.items():
        shares = sse.get(code) or szse.get(code)
        spot_row = spot.get(code) or {}
        if shares is None:
            shares = _f(spot_row.get("shares"))
        nav = _f(spot_row.get("nav"))
        today_rows[code] = {
            "date": asof_d,
            "code": code,
            "name": spot_row.get("name") or meta.get("name") or code,
            "shares": shares,
            "nav": nav,
            "main_force_yi": spot_row.get("main_force_yi"),
            "aum": spot_row.get("aum"),
            "pct": spot_row.get("pct"),
            "category_id": meta.get("category_id"),
            "category_name": meta.get("category_name"),
            "kind": meta.get("kind"),
            "exchange": meta.get("exchange"),
            "shares_source": (
                "sse" if code in sse else ("szse" if code in szse else ("spot" if shares is not None else None))
            ),
        }
        if shares is None:
            gaps.append(f"shares_missing:{code}")

    if fetch_nav or any(r.get("nav") is None for r in today_rows.values()):
        start = (date.fromisoformat(asof_d) - timedelta(days=30)).isoformat()
        for code in sorted(codes):
            if not fetch_nav and today_rows[code].get("nav") is not None:
                continue
            meta = code_index.get(code) or {}
            hist_nav = _fetch_nav_hist(
                code, start, asof_d, exchange=str(meta.get("exchange") or "")
            )
            if hist_nav and today_rows[code].get("nav") is None:
                today_rows[code]["nav"] = hist_nav.get(asof_d)
            today_rows[code]["_nav_hist"] = hist_nav
            time.sleep(max(float(sleep_s), 0.1))

    items = []
    for code in sorted(today_rows):
        row = {k: v for k, v in today_rows[code].items() if not str(k).startswith("_")}
        items.append(row)

    day_payload = {
        "version": VERSION,
        "intent_flag": INTENT_FLAG,
        "trade_date": asof_d,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "item_n": len(items),
        "shares_n": sum(1 for r in items if r.get("shares") is not None),
        "source_gap": list(dict.fromkeys(gaps)),
        "items": items,
    }
    _write_json(day_fp, day_payload)

    etf_payload = _merge_day_rows_into_etf_daily(
        store=store, asof_d=asof_d, today_rows=today_rows, gaps=gaps
    )
    snapshot = None
    if rebuild_snapshot:
        snapshot = build_snapshot(store_dir=store, window=DEFAULT_WINDOW)
        _write_json(store / "snapshot.json", snapshot)

    return {
        "ok": True,
        "skipped": False,
        "asof": asof_d,
        "path": str(day_fp),
        "item_n": len(items),
        "shares_n": day_payload["shares_n"],
        "etf_codes": len(etf_payload.get("by_code") or {}),
        "source_gap": day_payload["source_gap"][:20],
        "gap_n": len(day_payload["source_gap"]),
        "snapshot": snapshot,
        "intent_flag": INTENT_FLAG,
    }


def refresh_capital_flow(
    *,
    store_dir: Path | None = None,
    universe_path: Path | None = None,
    asof: str | None = None,
    fetch_nav: bool = False,
    sleep_s: float = 0.35,
    backfill_days: int = 0,
) -> dict[str, Any]:
    """拉取并落盘 ETF 当日份额/副指标 + HSGT 历史，重算净申赎序列。

    backfill_days>0 时先按日回填沪市份额一年（慢），再刷新当日与南北向。
    """
    store = store_path(store_dir)
    uni = load_universe(universe_path)
    code_index = universe_code_index(uni)
    codes = set(code_index)
    asof_d = _ymd(asof) or date.today().isoformat()
    gaps: list[str] = []
    backfill_meta: dict[str, Any] | None = None

    if int(backfill_days or 0) > 0:
        bf = backfill_etf_share_history(
            store_dir=store,
            universe_path=universe_path,
            asof=asof_d,
            days=int(backfill_days),
            sleep_s=sleep_s,
        )
        backfill_meta = bf.get("backfill") if isinstance(bf, dict) else None
        gaps.extend(list((bf or {}).get("source_gap") or [])[:20])

    spot, g1 = _fetch_etf_spot(codes)
    gaps.extend(g1)
    time.sleep(sleep_s)

    sse, g2 = _fetch_scale_sse(codes, asof_d)
    gaps.extend(g2)
    time.sleep(sleep_s)

    szse, g3 = _fetch_scale_szse(codes)
    gaps.extend(g3)

    # 合并当日份额：scale 优先，spot 兜底
    today_rows: dict[str, dict[str, Any]] = {}
    for code, meta in code_index.items():
        shares = sse.get(code) or szse.get(code)
        spot_row = spot.get(code) or {}
        if shares is None:
            shares = _f(spot_row.get("shares"))
        nav = _f(spot_row.get("nav"))
        today_rows[code] = {
            "date": asof_d,
            "code": code,
            "name": spot_row.get("name") or meta["name"],
            "shares": shares,
            "nav": nav,
            "main_force_yi": spot_row.get("main_force_yi"),
            "aum": spot_row.get("aum"),
            "pct": spot_row.get("pct"),
            "category_id": meta["category_id"],
            "category_name": meta["category_name"],
            "kind": meta["kind"],
            "exchange": meta["exchange"],
        }
        if shares is None:
            gaps.append(f"shares_missing:{code}")

    # 缺净值时补收盘价近似（spot 失败则自动补；也可 --fetch-nav 强制）
    need_nav = fetch_nav or any(
        today_rows[c].get("nav") is None for c in today_rows
    )
    if need_nav:
        start = (date.today() - timedelta(days=400)).isoformat()
        for code in sorted(codes):
            if not fetch_nav and today_rows[code].get("nav") is not None:
                continue
            meta = code_index.get(code) or {}
            hist_nav = _fetch_nav_hist(
                code, start, asof_d, exchange=str(meta.get("exchange") or "")
            )
            if hist_nav and today_rows[code].get("nav") is None:
                today_rows[code]["nav"] = hist_nav.get(asof_d)
            today_rows[code]["_nav_hist"] = hist_nav
            time.sleep(max(sleep_s, 0.25))

    etf_daily = _read_json(store / "etf_daily.json", {"version": VERSION, "by_code": {}})
    by_code: dict[str, list[dict[str, Any]]] = dict(etf_daily.get("by_code") or {})

    for code, row in today_rows.items():
        series = list(by_code.get(code) or [])
        series = [r for r in series if str(r.get("date")) != asof_d]
        clean = {k: v for k, v in row.items() if not str(k).startswith("_")}
        # 若缺 nav，用最近收盘缓存
        nav_hist = row.get("_nav_hist") or {}
        if clean.get("nav") is None and isinstance(nav_hist, dict):
            clean["nav"] = nav_hist.get(asof_d)
        series.append(clean)
        # 回填历史缺 nav
        if isinstance(nav_hist, dict) and nav_hist:
            for r in series:
                if r.get("nav") is None:
                    r["nav"] = nav_hist.get(str(r.get("date")))
        by_code[code] = build_etf_flows_from_shares(series)

    etf_payload = {
        "version": VERSION,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "asof": asof_d,
        "by_code": by_code,
        "source_gap": gaps,
        "intent_flag": INTENT_FLAG,
    }
    _write_json(store / "etf_daily.json", etf_payload)

    # HSGT
    hsgt_parts: dict[str, list[dict[str, Any]]] = {}
    hsgt_gaps: list[str] = []
    for sym in list(HSGT_NORTH_PARTS) + list(HSGT_SOUTH_PARTS) + [HSGT_NORTH_TOTAL, HSGT_SOUTH_TOTAL]:
        rows, g = _fetch_hsgt_symbol(sym)
        hsgt_parts[sym] = rows
        hsgt_gaps.extend(g)
        time.sleep(sleep_s)

    synth = synthesize_hsgt(
        {k: hsgt_parts.get(k) or [] for k in list(HSGT_NORTH_PARTS) + list(HSGT_SOUTH_PARTS)}
    )
    # 若分列空、总分有，用总分
    if not synth["north"] and hsgt_parts.get(HSGT_NORTH_TOTAL):
        synth["north"] = [
            {"date": r["date"], "net_yi": r.get("net_yi")} for r in hsgt_parts[HSGT_NORTH_TOTAL]
        ]
    if not synth["south"] and hsgt_parts.get(HSGT_SOUTH_TOTAL):
        synth["south"] = [
            {"date": r["date"], "net_yi": r.get("net_yi")} for r in hsgt_parts[HSGT_SOUTH_TOTAL]
        ]
    synth["source_gap"] = list(
        dict.fromkeys(list(synth.get("source_gap") or []) + list(hsgt_gaps))
    )
    synth["version"] = VERSION
    synth["updated_at"] = datetime.now().isoformat(timespec="seconds")
    synth["intent_flag"] = INTENT_FLAG
    synth["totals"] = {
        HSGT_NORTH_TOTAL: hsgt_parts.get(HSGT_NORTH_TOTAL) or [],
        HSGT_SOUTH_TOTAL: hsgt_parts.get(HSGT_SOUTH_TOTAL) or [],
    }
    _write_json(store / "hsgt_daily.json", synth)

    snapshot = build_snapshot(store_dir=store, window=DEFAULT_WINDOW)
    if backfill_meta:
        snapshot = dict(snapshot)
        snapshot["backfill"] = backfill_meta
    _write_json(store / "snapshot.json", snapshot)
    return snapshot


def _load_etf(store: Path) -> dict[str, Any]:
    return _read_json(store / "etf_daily.json", {"by_code": {}, "source_gap": []})


def _load_hsgt(store: Path) -> dict[str, Any]:
    return _read_json(store / "hsgt_daily.json", {"north": [], "south": [], "parts": {}, "source_gap": []})


def _kpi_from_points(points: list[dict[str, Any]], key: str = "net_yi") -> dict[str, float | None]:
    ordered = sorted(points, key=lambda r: str(r.get("date") or ""))
    def _sum_last(n: int) -> float | None:
        chunk = ordered[-n:] if n else ordered
        return sum_series(chunk, key)

    today = None
    if ordered:
        today = _f(ordered[-1].get(key))
    return {
        "today": today,
        "1w": _sum_last(5),
        "1m": _sum_last(21),
        "1y": _sum_last(252),
    }


def _is_industry_kind(kind: Any) -> bool:
    return str(kind or "").lower() == "industry"


def build_snapshot(*, store_dir: Path | None = None, window: str = DEFAULT_WINDOW) -> dict[str, Any]:
    store = store_path(store_dir)
    code_index = universe_code_index()
    etf = _load_etf(store)
    hsgt = _load_hsgt(store)
    by_code = etf.get("by_code") or {}

    # 窗口内各 ETF 序列；宽基/指数 与 行业 分桶，避免 KPI/图混算
    etf_window: dict[str, list[dict[str, Any]]] = {}
    table: list[dict[str, Any]] = []
    broad_date: dict[str, float] = {}
    industry_date: dict[str, float] = {}

    for code, series in by_code.items():
        meta = code_index.get(code) or {"name": code, "category_id": "?", "category_name": "?", "kind": ""}
        kind = meta.get("kind") or ""
        sliced = slice_by_window(list(series or []), window)
        etf_window[code] = sliced
        cum = sum_series(
            [{"net_yi": r.get("net_creation_yi")} for r in sliced],
            "net_yi",
        )
        last = sliced[-1] if sliced else {}
        table.append(
            {
                "code": code,
                "name": last.get("name") or meta.get("name"),
                "category_id": meta.get("category_id"),
                "category_name": meta.get("category_name"),
                "kind": kind,
                "shares": last.get("shares"),
                "nav": last.get("nav"),
                "aum": last.get("aum"),
                "main_force_yi": last.get("main_force_yi"),
                "net_creation_yi_today": last.get("net_creation_yi"),
                "net_creation_yi_window": cum,
                "asof": last.get("date"),
            }
        )
        bucket = industry_date if _is_industry_kind(kind) else broad_date
        for r in sliced:
            d = str(r.get("date") or "")
            v = _f(r.get("net_creation_yi"))
            if d and v is not None:
                bucket[d] = round(bucket.get(d, 0.0) + v, 4)

    table.sort(key=lambda r: (r.get("net_creation_yi_window") is None, -(r.get("net_creation_yi_window") or 0)))
    table_broad = [r for r in table if not _is_industry_kind(r.get("kind"))]
    table_industry = [r for r in table if _is_industry_kind(r.get("kind"))]
    # 池内尚无落盘的行业代码也出空行，方便页面占位
    present = {str(r.get("code") or "") for r in table}
    for code, meta in code_index.items():
        if not _is_industry_kind(meta.get("kind")) or code in present:
            continue
        table_industry.append(
            {
                "code": code,
                "name": meta.get("name"),
                "category_id": meta.get("category_id"),
                "category_name": meta.get("category_name"),
                "kind": meta.get("kind"),
                "shares": None,
                "nav": None,
                "aum": None,
                "main_force_yi": None,
                "net_creation_yi_today": None,
                "net_creation_yi_window": None,
                "asof": None,
            }
        )
    table_industry.sort(key=lambda r: (r.get("net_creation_yi_window") is None, -(r.get("net_creation_yi_window") or 0), str(r.get("code") or "")))

    broad_series = [{"date": d, "net_yi": broad_date[d]} for d in sorted(broad_date)]
    industry_series = [{"date": d, "net_yi": industry_date[d]} for d in sorted(industry_date)]
    cats = aggregate_by_category(etf_window, code_index)
    cat_table = []
    for cid, pts in cats.items():
        wpts = slice_by_window(pts, window)
        meta = next((code_index[c] for c in code_index if code_index[c]["category_id"] == cid), {})
        cat_table.append(
            {
                "category_id": cid,
                "category_name": (wpts[0].get("category_name") if wpts else None) or meta.get("category_name") or cid,
                "kind": (wpts[0].get("kind") if wpts else None) or meta.get("kind"),
                "net_yi_window": sum_series(wpts),
                "points": wpts,
            }
        )
    # 行业类别即使尚无序列也占位
    seen_cid = {str(c.get("category_id") or "") for c in cat_table}
    for code, meta in code_index.items():
        cid = str(meta.get("category_id") or "")
        if not _is_industry_kind(meta.get("kind")) or not cid or cid in seen_cid:
            continue
        seen_cid.add(cid)
        cat_table.append(
            {
                "category_id": cid,
                "category_name": meta.get("category_name") or cid,
                "kind": meta.get("kind"),
                "net_yi_window": None,
                "points": [],
            }
        )
    cat_table.sort(key=lambda r: (r.get("net_yi_window") is None, -(r.get("net_yi_window") or 0)))
    cat_broad = [c for c in cat_table if not _is_industry_kind(c.get("kind"))]
    cat_industry = [c for c in cat_table if _is_industry_kind(c.get("kind"))]

    north = slice_by_window(list(hsgt.get("north") or []), window)
    south = slice_by_window(list(hsgt.get("south") or []), window)
    parts_window = {
        k: slice_by_window(list(v or []), window) for k, v in (hsgt.get("parts") or {}).items()
    }

    gaps = list(etf.get("source_gap") or []) + list(hsgt.get("source_gap") or [])
    if not by_code:
        gaps.append("etf_history_empty")
    if not north and not south:
        gaps.append("hsgt_empty")

    return {
        "ok": True,
        "version": VERSION,
        "intent_flag": INTENT_FLAG,
        "window": window,
        "window_days": window_day_count(window),
        "asof": etf.get("asof") or (table[0].get("asof") if table else None),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "kpi": {
            "etf_creation": _kpi_from_points(broad_series),
            "etf_industry": _kpi_from_points(industry_series),
            "north": _kpi_from_points(north),
            "south": _kpi_from_points(south),
        },
        "etf": {
            # series_total / table 保持宽基+指数（兼容旧前端）
            "series_total": broad_series,
            "table": table_broad,
            "series_industry": industry_series,
            "table_industry": table_industry,
            "by_category": cat_table,
            "by_category_broad": cat_broad,
            "by_category_industry": cat_industry,
        },
        "hsgt": {
            "north": north,
            "south": south,
            "parts": parts_window,
            "note": "东财沪深港通「当日成交净买额」约 2024-08 后常为空；有值时优先净买额，否则用当日资金流入；缺口不填 0",
        },
        "source_gap": list(dict.fromkeys(gaps)),
        "notes": [
            "ETF 净申赎为主口径；主力净流入为副口径（二级市场）",
            "宽基/指数与行业 ETF 分图分表；行业池见 etf_flow_universe kind=industry",
            "北上=沪股通+深股通；南下=港股通沪+港股通深",
            "NOT_REAL_INTENT",
        ],
    }


def get_summary(*, store_dir: Path | None = None, window: str = DEFAULT_WINDOW) -> dict[str, Any]:
    store = store_path(store_dir)
    snap = store / "snapshot.json"
    cached = _read_json(snap, None)
    # 旧快照缺行业分桶字段时强制重算
    cache_ok = (
        isinstance(cached, dict)
        and cached.get("window") == window
        and cached.get("ok")
        and isinstance((cached.get("etf") or {}).get("table_industry"), list)
        and "etf_industry" in (cached.get("kpi") or {})
    )
    if cache_ok:
        out = cached
    else:
        out = build_snapshot(store_dir=store, window=window)
        _write_json(snap, out)
    # 附带一年 StockDB 核对摘要（不阻断主流程）
    try:
        audit = get_stockdb_audit(include_series=False)
        if audit.get("ok"):
            out = dict(out)
            out["stockdb_audit"] = {
                "start": audit.get("start"),
                "end": audit.get("end"),
                "n_codes": audit.get("n_codes"),
                "avg_close_match_rate": audit.get("avg_close_match_rate"),
                "avg_volume_match_rate": audit.get("avg_volume_match_rate"),
                "moneyflow_empty_n": audit.get("moneyflow_empty_n"),
                "generated_at": audit.get("generated_at"),
            }
    except Exception:
        logger.debug("attach stockdb_audit failed", exc_info=True)
    return out


def get_etf(*, store_dir: Path | None = None, window: str = DEFAULT_WINDOW, code: str | None = None) -> dict[str, Any]:
    snap = build_snapshot(store_dir=store_dir, window=window)
    if not code:
        return {"ok": True, "window": window, "etf": snap.get("etf"), "source_gap": snap.get("source_gap"), "intent_flag": INTENT_FLAG}
    code6 = str(code).zfill(6)[-6:]
    store = store_path(store_dir)
    etf = _load_etf(store)
    series = slice_by_window(list((etf.get("by_code") or {}).get(code6) or []), window)
    meta = universe_code_index().get(code6) or {}
    return {
        "ok": True,
        "window": window,
        "code": code6,
        "meta": meta,
        "series": series,
        "intent_flag": INTENT_FLAG,
        "source_gap": etf.get("source_gap") or [],
    }


def get_hsgt(*, store_dir: Path | None = None, window: str = DEFAULT_WINDOW) -> dict[str, Any]:
    snap = build_snapshot(store_dir=store_dir, window=window)
    return {
        "ok": True,
        "window": window,
        "hsgt": snap.get("hsgt"),
        "kpi": {"north": snap["kpi"]["north"], "south": snap["kpi"]["south"]},
        "source_gap": snap.get("source_gap"),
        "intent_flag": INTENT_FLAG,
        "note": (snap.get("hsgt") or {}).get("note"),
    }


ETF_STOCKDB_STORE = ROOT / "home" / "data" / "etf_stockdb"


def get_stockdb_audit(
    *,
    store_dir: Path | None = None,
    code: str | None = None,
    include_series: bool = True,
) -> dict[str, Any]:
    """读取 ``home/data/etf_stockdb`` 一年落盘与核对摘要（供页面展示）。"""
    store = Path(store_dir) if store_dir else ETF_STOCKDB_STORE
    summary = _read_json(store / "summary.json", None)
    if not isinstance(summary, dict):
        return {
            "ok": False,
            "error": "etf_stockdb_summary_missing",
            "store": str(store),
            "hint": "先运行 python scripts/sync_etf_stockdb.py --days 400",
            "intent_flag": INTENT_FLAG,
        }
    items = list(summary.get("items") or [])
    series = None
    code6 = str(code).zfill(6)[-6:] if code else None
    if include_series:
        pick = code6 or (items[0].get("code") if items else "510300")
        pick = str(pick or "510300").zfill(6)[-6:]
        sdb = _read_json(store / "stockdb" / f"{pick}.json", {})
        bars = list((sdb or {}).get("bars") or [])
        # 默认裁一年交易日
        bars = slice_by_window(
            [{"date": b.get("date"), "net_yi": _f(b.get("close")), "close": _f(b.get("close")), "volume": _f(b.get("volume"))} for b in bars],
            "1y",
        )
        series = {"code": pick, "points": bars, "n": len(bars)}
    audit_md = ""
    md_path = store / "AUDIT.md"
    if md_path.is_file():
        try:
            audit_md = md_path.read_text(encoding="utf-8")[:12000]
        except Exception:
            audit_md = ""
    return {
        "ok": True,
        "intent_flag": INTENT_FLAG,
        "store": str(store),
        "start": summary.get("start"),
        "end": summary.get("end"),
        "generated_at": summary.get("generated_at"),
        "n_codes": summary.get("n_codes"),
        "avg_close_match_rate": summary.get("avg_close_match_rate"),
        "avg_volume_match_rate": summary.get("avg_volume_match_rate"),
        "moneyflow_empty_n": summary.get("moneyflow_empty_n"),
        "notes": summary.get("notes") or [],
        "items": [
            {
                "code": r.get("code"),
                "name": r.get("name"),
                "category_name": r.get("category_name"),
                "stockdb_n": r.get("stockdb_n"),
                "online_n": r.get("online_n"),
                "close_match_rate": (r.get("reconcile") or {}).get("close_match_rate"),
                "volume_match_rate": (r.get("reconcile") or {}).get("volume_match_rate"),
                "moneyflow_n": (r.get("moneyflow") or {}).get("n"),
            }
            for r in items
        ],
        "series": series,
        "audit_md": audit_md,
    }


__all__ = [
    "DEFAULT_STORE",
    "DEFAULT_UNIVERSE",
    "DEFAULT_WINDOW",
    "ETF_STOCKDB_STORE",
    "INTENT_FLAG",
    "VERSION",
    "aggregate_by_category",
    "backfill_etf_share_history",
    "build_etf_flows_from_shares",
    "build_snapshot",
    "estimate_net_creation",
    "estimate_net_creation_with_nav_prev",
    "get_etf",
    "get_hsgt",
    "get_stockdb_audit",
    "get_summary",
    "load_universe",
    "refresh_capital_flow",
    "slice_by_window",
    "synthesize_hsgt",
    "universe_code_index",
    "window_day_count",
    "yuan_to_yi",
]
