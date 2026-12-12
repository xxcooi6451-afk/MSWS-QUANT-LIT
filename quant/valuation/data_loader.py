"""估值输入：通达信股本/行情 + 多期财务指标（本地缓存，按代码 + 截止日 PIT）。"""
from __future__ import annotations

import json
import logging
import os
import statistics
import threading
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[2]
_CACHE_DIR = Path(
    os.environ.get("VIBE_VALUATION_FUND_CACHE")
    or (_ROOT / "home" / "data" / "valuation" / "fundamentals")
)
_CACHE_TTL_SEC = int(os.environ.get("VIBE_VALUATION_FUND_TTL", "86400") or 86400)
_CYCLE_YEARS = int(os.environ.get("VIBE_VALUATION_CYCLE_YEARS", "5") or 5)

_SHARES_LOCK = threading.Lock()
_SHARES_CACHE: dict[str, Any] = {"ts": 0.0, "float_map": {}, "total_map": {}}

_EPS_KEYS = (
    "加权每股收益(元)",
    "摊薄每股收益(元)",
    "每股收益_调整后(元)",
    "扣除非经常性损益后的每股收益(元)",
    "基本每股收益",
)
_BPS_KEYS = (
    "每股净资产_调整后(元)",
    "调整后的每股净资产(元)",
    "每股净资产_调整前(元)",
    "每股净资产",
)
_NP_ADJ_KEYS = ("扣除非经常性损益后的净利润(元)", "扣非净利润")
_NP_PARENT_KEYS = (
    "归属于母公司所有者的净利润(元)",
    "归母净利润",
    "净利润(元)",
    "净利润",
)


def _norm_code6(symbol: str) -> str:
    digits = "".join(ch for ch in str(symbol or "") if ch.isdigit())[-6:]
    return digits if len(digits) == 6 else ""


def _tdx_root() -> str:
    return (
        os.environ.get("TDX_PATH", "").strip()
        or os.environ.get("VIBE_TDX_PATH", "").strip()
        or r"D:\tdx"
    )


def _opt_float(raw: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for k in keys:
        if k not in raw:
            continue
        try:
            v = float(raw[k])
        except (TypeError, ValueError):
            continue
        if v == v:  # not NaN
            return v
    return None


def _report_date(raw: dict[str, Any]) -> str:
    return str(raw.get("日期") or raw.get("报告期") or raw.get("report_date") or "")[:10]


_PUBLISH_KEYS = (
    "公告日期",
    "披露日期",
    "发布日期",
    "公告日",
    "publish_date",
    "notice_date",
)


def _publish_date(raw: dict[str, Any]) -> str:
    for key in _PUBLISH_KEYS:
        val = raw.get(key)
        if val not in (None, ""):
            return str(val)[:10]
    return ""


_PUBLISH_OVERLAY_CACHE: dict[str, Any] | None = None


def _publish_overlay_path() -> Path:
    raw = os.environ.get("VIBE_VALUATION_PUBLISH_OVERLAY", "").strip()
    return Path(raw) if raw else (
        _ROOT / "deploy" / "data" / "valuation" / "publish_dates_overlay.yaml"
    )


def _publish_period_cache_dir() -> Path:
    raw = os.environ.get("VIBE_VALUATION_PUBLISH_CACHE", "").strip()
    return Path(raw) if raw else (
        _ROOT / "home" / "data" / "valuation" / "publish_dates"
    )


def _load_publish_overlay() -> dict[str, dict[str, str]]:
    """加载代码级报告期→披露日 overlay。"""
    global _PUBLISH_OVERLAY_CACHE
    if _PUBLISH_OVERLAY_CACHE is not None:
        return _PUBLISH_OVERLAY_CACHE
    path = _publish_overlay_path()
    out: dict[str, dict[str, str]] = {}
    if path.is_file():
        try:
            import yaml

            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            symbols = raw.get("symbols") if isinstance(raw, dict) else {}
            if isinstance(symbols, dict):
                for code, mapping in symbols.items():
                    if not isinstance(mapping, dict):
                        continue
                    out[str(code).zfill(6)[-6:]] = {
                        str(k)[:10]: str(v)[:10]
                        for k, v in mapping.items()
                        if k and v
                    }
        except Exception as e:
            logger.warning("publish overlay load failed: %s", e)
    _PUBLISH_OVERLAY_CACHE = out
    return out


def _period_publish_cache_path(report_period: str) -> Path:
    key = str(report_period).replace("-", "")[:8]
    return _publish_period_cache_dir() / f"yjbb_{key}.json"


def _load_period_publish_map(report_period: str) -> dict[str, str]:
    """读取 yjbb 预热缓存：{code6: publish_date}。"""
    path = _period_publish_cache_path(report_period)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k).zfill(6)[-6:]: str(v)[:10] for k, v in data.items() if v}
    except Exception:
        return {}
    return {}


def write_period_publish_map(
    report_period: str,
    mapping: dict[str, str],
    *,
    merge: bool = True,
) -> Path:
    """写入/合并 yjbb 周期披露日缓存（供批处理预热；热路径只读）。"""
    path = _period_publish_cache_path(report_period)
    path.parent.mkdir(parents=True, exist_ok=True)
    current = _load_period_publish_map(report_period) if merge else {}
    for k, v in (mapping or {}).items():
        code = str(k).zfill(6)[-6:]
        pub = str(v or "")[:10]
        if code.isdigit() and len(code) == 6 and len(pub) >= 8:
            current[code] = pub
    path.write_text(
        json.dumps(current, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return path


def _symbol_publish_cache_path(code6: str) -> Path:
    code = str(code6).zfill(6)[-6:]
    return _publish_period_cache_dir() / f"symbol_{code}.json"


def _load_symbol_publish_map(code6: str) -> dict[str, str]:
    """读取单票披露日缓存：{report_period: publish_date}（通常来自 cninfo 落盘）。"""
    path = _symbol_publish_cache_path(code6)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            # 兼容 {"periods": {...}} 与扁平 {period: date}
            periods = data.get("periods") if "periods" in data else data
            if isinstance(periods, dict):
                return {
                    str(k)[:10]: str(v)[:10]
                    for k, v in periods.items()
                    if k and v and str(k)[:10]
                }
    except Exception:
        return {}
    return {}


def write_symbol_publish_map(
    code6: str,
    mapping: dict[str, str],
    *,
    merge: bool = True,
    source: str = "cninfo",
) -> Path:
    """写入/合并单票披露日缓存；不发明日期，仅持久化已知映射。"""
    code = str(code6).zfill(6)[-6:]
    path = _symbol_publish_cache_path(code)
    path.parent.mkdir(parents=True, exist_ok=True)
    current = _load_symbol_publish_map(code) if merge else {}
    for k, v in (mapping or {}).items():
        period = str(k)[:10]
        pub = str(v or "")[:10]
        if len(period) >= 8 and len(pub) >= 8:
            # 同一报告期保留更早公告日（首次披露）
            prev = current.get(period)
            if prev is None or pub < prev:
                current[period] = pub
    payload = {
        "code": code,
        "source": source,
        "periods": dict(sorted(current.items())),
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def clear_publish_overlay_cache() -> None:
    global _PUBLISH_OVERLAY_CACHE
    _PUBLISH_OVERLAY_CACHE = None


def _enrich_publish_row(
    raw: dict[str, Any],
    stats: dict[str, Any],
    resolve_pub: Callable[..., tuple[str, str]],
) -> dict[str, Any]:
    row = dict(raw)
    if _publish_date(row):
        stats["had_publish"] += 1
        return row
    rd = (_report_date(row) or "")[:10]
    pub, src = resolve_pub(rd, allow_remote=True)
    if not pub:
        stats["still_missing"] += 1
        return row
    row["公告日期"] = pub
    row["publish_date"] = pub
    row["_publish_source"] = src
    if src == "overlay":
        stats["filled_overlay"] += 1
    elif src == "yjbb_cache":
        stats["filled_period_cache"] += 1
    elif src == "symbol_cache":
        stats["filled_symbol_cache"] += 1
    elif src == "cninfo":
        stats["filled_remote"] += 1
    if src and src not in stats["sources"]:
        stats["sources"].append(src)
    return row


def enrich_rows_with_publish_dates(
    code6: str,
    rows: list[dict[str, Any]],
    *,
    fetch_remote: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """C1-3：为缺披露日的行填入真 publish_date（不发明法定截止日）。

    优先级：行内已有 → 代码 overlay → 报告期 yjbb 本地缓存
    → 单票 symbol 缓存 → 可选 cninfo 远程（成功则落盘 symbol 缓存）。
    """
    code = str(code6).zfill(6)[-6:]
    overlay = (_load_publish_overlay().get(code) or {}).copy()
    symbol_map = _load_symbol_publish_map(code)
    stats = {
        "code": code,
        "rows_in": len(rows),
        "had_publish": 0,
        "filled_overlay": 0,
        "filled_period_cache": 0,
        "filled_symbol_cache": 0,
        "filled_remote": 0,
        "still_missing": 0,
        "sources": [],
    }
    if not rows:
        return rows, stats

    # 预取本票涉及报告期的 yjbb 缓存
    period_maps: dict[str, dict[str, str]] = {}
    for raw in rows:
        rd = (_report_date(raw) or "")[:10]
        if rd and rd not in period_maps:
            period_maps[rd] = _load_period_publish_map(rd)

    def _resolve_pub(rd: str, *, allow_remote: bool) -> tuple[str, str]:
        if not rd:
            return "", ""
        if overlay.get(rd):
            return overlay[rd], "overlay"
        if (period_maps.get(rd) or {}).get(code):
            return period_maps[rd][code], "yjbb_cache"
        # 本轮刚拉到的远程优先记为 cninfo（同时已落盘 symbol 缓存）
        if allow_remote and remote_map.get(rd):
            return remote_map[rd], "cninfo"
        if symbol_map.get(rd):
            return symbol_map[rd], "symbol_cache"
        return "", ""

    remote_map: dict[str, str] = {}
    need_remote = fetch_remote and any(
        not _publish_date(r)
        and not _resolve_pub((_report_date(r) or "")[:10], allow_remote=False)[0]
        for r in rows
    )
    if need_remote:
        try:
            from .providers import fetch_publish_date_map_cninfo

            remote_map = fetch_publish_date_map_cninfo(code) or {}
            if remote_map:
                stats["sources"].append("cninfo")
                write_symbol_publish_map(code, remote_map, merge=True, source="cninfo")
                symbol_map = _load_symbol_publish_map(code)
        except Exception as e:
            logger.info("remote publish enrich skipped for %s: %s", code, e)

    out = [_enrich_publish_row(raw, stats, _resolve_pub) for raw in rows]
    return out, stats


def _read_base_dbf_shares() -> tuple[dict[str, float], dict[str, float]]:
    """通达信 base.dbf → (流通股本万股 LTAG, 总股本万股 ZGB)。"""
    import contextlib
    import struct

    path = Path(_tdx_root()) / "T0002" / "hq_cache" / "base.dbf"
    float_m: dict[str, float] = {}
    total_m: dict[str, float] = {}
    if not path.is_file():
        return float_m, total_m
    raw = path.read_bytes()
    hlen = struct.unpack("<H", raw[8:10])[0]
    rlen = struct.unpack("<H", raw[10:12])[0]
    nrec = struct.unpack("<I", raw[4:8])[0]
    fields: list[tuple[str, int, int]] = []
    foff = 1
    off = 32
    while raw[off] != 0x0D:
        fname = raw[off : off + 11].split(b"\x00")[0].decode("gbk", "ignore")
        flen = raw[off + 16]
        fields.append((fname, foff, flen))
        foff += flen
        off += 32
    lt = next((f for f in fields if f[0] == "LTAG"), None)
    zg = next((f for f in fields if f[0] == "ZGB"), None)
    codef = next((f for f in fields if f[0] == "GPDM"), None)
    if not codef:
        return float_m, total_m
    for i in range(nrec):
        rec = raw[hlen + i * rlen : hlen + (i + 1) * rlen]
        if len(rec) < rlen or rec[:1] == b"*":
            continue
        code = rec[codef[1] : codef[1] + codef[2]].decode("gbk", "ignore").strip()
        code6 = str(code).zfill(6)[-6:]
        if lt:
            val = rec[lt[1] : lt[1] + lt[2]].decode("gbk", "ignore").strip()
            with contextlib.suppress(ValueError):
                float_m[code6] = float(val)
        if zg:
            val = rec[zg[1] : zg[1] + zg[2]].decode("gbk", "ignore").strip()
            with contextlib.suppress(ValueError):
                total_m[code6] = float(val)
    return float_m, total_m


def load_float_shares_wan() -> dict[str, float]:
    """通达信流通股本（万股），兼容旧调用。"""
    return load_shares_maps()[0]


def load_shares_maps() -> tuple[dict[str, float], dict[str, float]]:
    """返回 (流通股本万股, 总股本万股)，进程内缓存。"""
    with _SHARES_LOCK:
        if _SHARES_CACHE["float_map"] and (time.time() - float(_SHARES_CACHE["ts"])) < 3600:
            return (
                _SHARES_CACHE["float_map"],
                _SHARES_CACHE["total_map"],
            )
    try:
        float_m, total_m = _read_base_dbf_shares()
    except Exception:
        logger.exception("read TDX shares failed")
        float_m, total_m = {}, {}
    with _SHARES_LOCK:
        _SHARES_CACHE["ts"] = time.time()
        _SHARES_CACHE["float_map"] = float_m
        _SHARES_CACHE["total_map"] = total_m
    return float_m, total_m


def load_close_and_name(code6: str, *, as_of: str | None = None) -> dict[str, Any]:
    """加载收盘价、成交量、均量及股票名称。"""
    market_data = _load_market_data(code6, as_of)
    name = _load_stock_name(code6)
    return {**market_data, "name": name}


def _load_market_data(code6: str, as_of: str | None) -> dict[str, Any]:
    """加载行情数据（收盘价、成交量、均量等）。"""
    out: dict[str, Any] = {
        "close": None,
        "trade_date": "",
        "amount": None,
        "volume": None,
        "amount_avg_20": None,
        "volume_avg_20": None,
    }
    try:
        from quant.data.providers.tdx_local import read_day_bars

        end = date.fromisoformat(as_of[:10]) if as_of and len(as_of) >= 10 else date.today()
        start = end - timedelta(days=40)
        bars = read_day_bars(code6, start.isoformat(), end.isoformat()) or []
        if bars:
            last = bars[-1]
            out["close"] = float(last.get("close") or 0) or None
            out["trade_date"] = str(last.get("date") or "")[:10]
            out["amount"] = float(last.get("amount") or 0) or None
            out["volume"] = float(last.get("volume") or 0) or None
            out["amount_avg_20"] = _compute_bar_avg(bars, "amount")
            out["volume_avg_20"] = _compute_bar_avg(bars, "volume")
    except Exception:
        logger.debug("tdx bars failed for %s", code6, exc_info=True)
    return out


def _compute_bar_avg(bars: list[dict[str, Any]], key: str) -> float | None:
    """计算最近20日某字段均值。"""
    vals = [float(b.get(key) or 0) for b in bars[-20:] if b.get(key)]
    return sum(vals) / len(vals) if vals else None


def _compute_amount_avg_20(bars: list[dict[str, Any]]) -> float | None:
    """兼容旧调用：最近20日平均成交额。"""
    return _compute_bar_avg(bars, "amount")


def _load_stock_name(code6: str) -> str:
    """从 SQLite 加载股票名称。"""
    try:
        import sqlite3

        for cand in (
            _ROOT / "data" / "tdx_concept.db",
            _ROOT / "home" / "data" / "tdx_concept.db",
        ):
            if not cand.is_file():
                continue
            con = sqlite3.connect(str(cand))
            try:
                row = con.execute(
                    "SELECT name FROM stock WHERE code LIKE ? LIMIT 1",
                    (f"%{code6}",),
                ).fetchone()
                if row:
                    return str(row[0] or "")
            finally:
                con.close()
            break
    except Exception:
        logger.debug("name lookup failed for %s", code6, exc_info=True)
    return ""


def _cache_path(code6: str) -> Path:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return _CACHE_DIR / f"{code6}.json"


def _read_cache(code6: str, *, force: bool = False) -> dict[str, Any] | None:
    path = _cache_path(code6)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    if force:
        return payload
    ts = float(payload.get("cached_at") or 0)
    if ts and (time.time() - ts) > _CACHE_TTL_SEC:
        return None
    return payload


def _write_cache(code6: str, payload: dict[str, Any]) -> None:
    path = _cache_path(code6)
    try:
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
    except Exception:
        logger.exception("write fund cache failed for %s", code6)


def fetch_fundamental_rows(code6: str) -> list[dict[str, Any]]:
    """获取原始财务数据行（通过 provider 层，避免直接网络调用）。"""
    from quant.valuation.providers import fetch_fundamental_rows as _fetch

    return _fetch(code6)


def _sort_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from quant.data.research.base import parse_observed_date

    return sorted(
        rows,
        key=lambda r: (parse_observed_date(_report_date(r)) or date.min, _report_date(r)),
    )


def _filter_rows_pit(
    rows: list[dict[str, Any]], cutoff: str | None
) -> tuple[list[dict[str, Any]], str]:
    """PIT：优先 publish_date ≤ cutoff；无披露日则用 report_date 代理并标 PIT_INCOMPLETE。

    披露日晚于截止日的记录一律剔除（即使报告期更早）。
    """
    if not cutoff:
        has_pub = any(_publish_date(r) for r in rows)
        return list(rows), ("PIT_OK" if has_pub and rows else "PIT_INCOMPLETE")
    cut = str(cutoff)[:10]
    out: list[dict[str, Any]] = []
    used_proxy = False
    for raw in rows:
        pub = _publish_date(raw)
        rd = (_report_date(raw) or "")[:10]
        if pub:
            if pub <= cut:
                out.append(raw)
            continue
        used_proxy = True
        if rd and rd <= cut:
            out.append(raw)
    if not out:
        return [], "PIT_INCOMPLETE" if used_proxy or rows else "PIT_EMPTY"
    return out, ("PIT_INCOMPLETE" if used_proxy else "PIT_OK")


def _pick_latest_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = _sort_rows(rows)
    return ordered[-1] if ordered else {}


def _extract_from_raw(raw: dict[str, Any], *, close: float | None) -> dict[str, Any]:
    eps = _opt_float(raw, _EPS_KEYS)
    bps = _opt_float(raw, _BPS_KEYS)
    np_adj = _opt_float(raw, _NP_ADJ_KEYS)
    np_parent = _opt_float(raw, _NP_PARENT_KEYS)
    roe = _opt_float(raw, ("加权净资产收益率(%)", "净资产收益率(%)"))
    rev_g = _opt_float(raw, ("主营业务收入增长率(%)", "营收同比增长率(%)"))
    # C7-2：资产负债率与产权比率分键；分类规则只用资产负债率
    debt_to_asset = _opt_float(raw, ("资产负债率(%)",))
    equity_ratio = _opt_float(raw, ("产权比率(%)",))
    equity_to_asset_pct = _opt_float(raw, ("股东权益比率(%)",))
    total_assets = _opt_float(raw, ("总资产(元)",))
    # 财务质量字段（第六章）
    gross_margin_pct = _opt_float(raw, ("销售毛利率(%)", "主营业务利润率(%)"))
    net_margin_pct = _opt_float(raw, ("销售净利率(%)", "营业利润率(%)"))
    cfo_to_np_pct = _opt_float(raw, ("经营现金净流量与净利润的比率(%)",))
    cfo_to_sales_pct = _opt_float(raw, ("经营现金净流量对销售收入比率(%)",))
    ar_days = _opt_float(raw, ("应收账款周转天数(天)",))
    inventory_days = _opt_float(raw, ("存货周转天数(天)",))
    interest_cover = _opt_float(raw, ("利息支付倍数",))
    current_ratio = _opt_float(raw, ("流动比率",))
    expense_ratio_pct = _opt_float(raw, ("三项费用比重",))
    fixed_asset_pct = _opt_float(raw, ("固定资产比重(%)",))
    ops_cf_ps = _opt_float(raw, ("每股经营性现金流(元)",))

    pe = None
    pb = None
    if close and eps is not None and eps > 0:
        pe = close / eps
    if close and bps is not None and bps > 0:
        pb = close / bps

    return {
        "report_date": _report_date(raw),
        "eps": eps,
        "bps": bps,
        "np_parent": np_parent,
        "np_adj": np_adj,
        "roe": roe,
        "revenue_growth": rev_g,
        "debt_to_asset": debt_to_asset,
        "equity_ratio": equity_ratio,
        "equity_to_asset_pct": equity_to_asset_pct,
        # 兼容旧键：仅映射资产负债率，禁止用产权比率冒充
        "debt_to_equity": debt_to_asset,
        "total_assets": total_assets,
        "gross_margin_pct": gross_margin_pct,
        "net_margin_pct": net_margin_pct,
        "cfo_to_np_pct": cfo_to_np_pct,
        "cfo_to_sales_pct": cfo_to_sales_pct,
        "ar_days": ar_days,
        "inventory_days": inventory_days,
        "interest_cover": interest_cover,
        "current_ratio": current_ratio,
        "expense_ratio_pct": expense_ratio_pct,
        "fixed_asset_pct": fixed_asset_pct,
        "ops_cf_ps": ops_cf_ps,
        "pe_ratio": pe,
        "pb_ratio": pb,
    }


def _annual_profit_series(
    rows: list[dict[str, Any]],
    *,
    shares: float | None,
    years: int = _CYCLE_YEARS,
) -> list[dict[str, Any]]:
    """取年报（12-31）利润序列，用于周期中枢。"""
    annual: list[dict[str, Any]] = []
    for raw in _sort_rows(rows):
        rd = _report_date(raw)
        if not rd.endswith("-12-31"):
            continue
        ex = _extract_from_raw(raw, close=None)
        np_v = ex.get("np_adj")
        if np_v is None:
            np_v = ex.get("np_parent")
        if np_v is None and ex.get("eps") is not None and shares:
            np_v = float(ex["eps"]) * float(shares)
        if np_v is None:
            continue
        annual.append({
            "report_date": rd,
            "np_adj": np_v,
            "eps": ex.get("eps"),
            "roe": ex.get("roe"),
        })
    return annual[-max(1, years):]


def _cycle_mid_from_annual(annual: list[dict[str, Any]]) -> float | None:
    vals = [float(x["np_adj"]) for x in annual if x.get("np_adj") is not None]
    if len(vals) < 2:
        return vals[0] if vals else None
    return float(statistics.median(vals))


def _finalize_rows_with_publish(
    code6: str,
    rows: list[dict[str, Any]],
    source: str,
    warnings: list[str],
    *,
    fetch_remote: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    """财务行返回前做披露日 enrichment（overlay / 本地周期缓存 / 可选远程）。"""
    if not rows:
        return rows, source
    enriched, stats = enrich_rows_with_publish_dates(
        code6, rows, fetch_remote=fetch_remote
    )
    filled = (
        int(stats.get("filled_overlay") or 0)
        + int(stats.get("filled_period_cache") or 0)
        + int(stats.get("filled_symbol_cache") or 0)
        + int(stats.get("filled_remote") or 0)
    )
    if filled:
        msg = (
            f"PUBLISH_ENRICH：补披露日 {filled} 行"
            f"（sources={','.join(stats.get('sources') or []) or '—'}）"
        )
        if msg not in warnings:
            warnings.append(msg)
    return enriched, source


def _load_rows(code6: str, *, force_refresh: bool, warnings: list[str]) -> tuple[list[dict[str, Any]], str]:
    # 远程 cninfo：仅 force_refresh 或显式开关，避免热路径拖慢
    fetch_remote = force_refresh or (
        str(os.environ.get("VIBE_VALUATION_FETCH_PUBLISH", "")).strip().lower()
        in ("1", "true", "yes", "on")
    )
    cached = _read_cache(code6, force=False) if not force_refresh else None
    if cached:
        rows = cached.get("rows")
        # 旧缓存只有单条 raw → 视为不完整，强制重拉多期
        if isinstance(rows, list) and len(rows) >= 2:
            return _finalize_rows_with_publish(
                code6, rows, "cache", warnings, fetch_remote=fetch_remote
            )

    source = "akshare"
    fetch_failed = False
    try:
        rows = fetch_fundamental_rows(code6)
        if rows:
            rows, source = _finalize_rows_with_publish(
                code6, rows, source, warnings, fetch_remote=fetch_remote
            )
            latest = _pick_latest_row(rows)
            _write_cache(
                code6,
                {
                    "code": code6,
                    "cached_at": time.time(),
                    "cached_at_iso": datetime.now().isoformat(timespec="seconds"),
                    "rows": rows,
                    "raw": latest,  # 兼容旧缓存读者
                    "row_count": len(rows),
                },
            )
            return rows, source
        warnings.append("财务指标为空")
        fetch_failed = True
    except Exception as e:
        fetch_failed = True
        logger.warning("akshare fund fetch failed for %s: %s", code6, e)
        warnings.append(f"财务拉取失败：{e}")

    stale = _read_cache(code6, force=True)
    if stale:
        rows = stale.get("rows")
        age_sec = time.time() - float(stale.get("cached_at") or 0)
        expired = age_sec > _CACHE_TTL_SEC or fetch_failed
        if isinstance(rows, list) and rows:
            src = "cache_stale" if expired else "cache"
            if expired:
                warnings.append(
                    f"CACHE_STALE：使用过期本地财务缓存（多期，age={int(age_sec)}s）"
                )
            return _finalize_rows_with_publish(
                code6, rows, src, warnings, fetch_remote=fetch_remote
            )
        if isinstance(stale.get("raw"), dict) and stale["raw"]:
            warnings.append("CACHE_STALE：使用过期本地财务缓存（单期）")
            return _finalize_rows_with_publish(
                code6, [stale["raw"]], "cache_stale", warnings, fetch_remote=fetch_remote
            )
    if fetch_failed:
        warnings.append("SOURCE_DOWN：财务源中断且无可用缓存")
        return [], "source_down"
    return [], source


def _load_valuation_core(
    code6: str,
    *,
    force_refresh: bool,
    cutoff: str,
    warnings: list[str],
) -> dict[str, Any]:
    """核心估值加载逻辑（不含衍生计算）。"""
    all_rows, source = _load_rows(code6, force_refresh=force_refresh, warnings=warnings)
    pit_rows, pit_status = _filter_rows_pit(all_rows, cutoff)
    raw = _pick_latest_row(pit_rows)
    if pit_status == "PIT_INCOMPLETE":
        if "PIT_INCOMPLETE" not in "；".join(warnings):
            warnings.append("PIT_INCOMPLETE：部分或全部记录缺 publish_date，以 report_date 代理")
    elif pit_status == "PIT_OK" and all_rows:
        # 清除入口处的笼统 PIT_INCOMPLETE（若仅有代理提示）
        pass
    return {
        "raw": raw,
        "pit_rows": pit_rows,
        "all_rows": all_rows,
        "source": source,
        "pit_status": pit_status,
    }


def _profit_amounts(
    extracted: dict[str, Any], shares: float | None
) -> tuple[float | None, float | None]:
    np_parent = extracted.get("np_parent")
    if np_parent is None and extracted.get("eps") is not None and shares:
        np_parent = float(extracted["eps"]) * float(shares)
    return np_parent, extracted.get("np_adj")


def _market_cap(close: float | None, shares: float | None) -> float | None:
    return float(close) * float(shares) if close and shares else None


def _market_caps(
    close: float | None,
    total_shares: float | None,
    float_shares: float | None,
) -> tuple[float | None, float | None]:
    return _market_cap(close, total_shares), _market_cap(close, float_shares)


def _compute_valuation_output(
    code6: str,
    raw: dict[str, Any],
    pit_rows: list[dict[str, Any]],
    all_rows: list[dict[str, Any]],
    source: str,
    close: float | None,
    total_shares: float | None,
    total_shares_wan: float | None,
    float_shares: float | None,
    float_shares_wan: float | None,
    market: dict[str, Any],
    cutoff: str,
    cycle_years: int,
    warnings: list[str],
    pit_status: str = "PIT_INCOMPLETE",
) -> dict[str, Any]:
    """计算衍生估值指标。总市值用总股本；P2 不由 P1 伪装。"""
    extracted = _extract_from_raw(raw, close=None if not isinstance(close, (int, float)) else close)

    # 估值主口径：总股本（PE / EPS 反推 / 总市值）
    shares = total_shares

    np_parent, np_adj = _profit_amounts(extracted, shares)
    # P2 缺失保持 None，禁止用 P1 填充
    if np_adj is None and np_parent is not None:
        warnings.append("DATA_MISSING:P2 扣非归母缺失（未用 P1 伪装）")

    annual = _annual_profit_series(pit_rows, shares=shares, years=cycle_years)
    cycle_mid = _cycle_mid_from_annual(annual)

    market_cap_total, market_cap_float = _market_caps(
        close, total_shares, float_shares
    )

    status, hard_stops = _determine_valuation_status(
        source, raw, extracted, np_parent, warnings
    )

    return _build_valuation_output(
        code6=code6, extracted=extracted, raw=raw, market=market,
        cutoff=cutoff, pit_status=pit_status, annual=annual,
        cycle_mid=cycle_mid, pit_rows=pit_rows, all_rows=all_rows,
        source=source, shares=shares, shares_wan=total_shares_wan,
        total_shares=total_shares, total_shares_wan=total_shares_wan,
        float_shares=float_shares, float_shares_wan=float_shares_wan,
        market_cap=market_cap_total, market_cap_total=market_cap_total,
        market_cap_float=market_cap_float, close=close,
        np_parent=np_parent, np_adj=np_adj, status=status,
        hard_stops=hard_stops, warnings=warnings,
    )


def _determine_valuation_status(
    source: str,
    raw: dict[str, Any],
    extracted: dict[str, Any],
    np_parent: float | None,
    warnings: list[str],
) -> tuple[str, list[str]]:
    """确定估值状态和硬性阻断项。"""
    status = "PASS"
    hard_stops: list[str] = []
    if source == "cache_stale":
        status = "HOLD"
        hard_stops.append("CACHE_STALE")
        warnings.append("数据准入 HOLD：过期缓存不可出正式结论")
    if source == "source_down":
        status = "HOLD"
        hard_stops.append("SOURCE_DOWN")
        warnings.append("数据准入 HOLD：财务源中断且无可用缓存，不可出正式结论")
    if not raw:
        status = "HOLD"
        hard_stops.append("NO_FUNDAMENTAL_ROW")
    elif extracted.get("eps") is None and np_parent is None and extracted.get("bps") is None:
        status = "HOLD"
        hard_stops.append("KEY_FIELDS_MISSING")
        warnings.append("关键财务字段（EPS/净利润/BPS）均缺失")
    return status, hard_stops


def _build_valuation_output(
    *,
    code6: str,
    extracted: dict[str, Any],
    raw: dict[str, Any],
    market: dict[str, Any],
    cutoff: str,
    pit_status: str,
    annual: list[dict[str, Any]],
    cycle_mid: float | None,
    pit_rows: list[dict[str, Any]],
    all_rows: list[dict[str, Any]],
    source: str,
    shares: float | None,
    shares_wan: float | None,
    total_shares: float | None,
    total_shares_wan: float | None,
    float_shares: float | None,
    float_shares_wan: float | None,
    market_cap: float | None,
    market_cap_total: float | None,
    market_cap_float: float | None,
    close: float | None,
    np_parent: float | None,
    np_adj: float | None,
    status: str,
    hard_stops: list[str],
    warnings: list[str],
) -> dict[str, Any]:
    """构建估值输出字典。"""
    return _build_base_output_core(
        code6=code6,
        extracted=extracted,
        raw=raw,
        market=market,
        cutoff=cutoff,
        pit_status=pit_status,
        annual=annual,
        cycle_mid=cycle_mid,
        pit_rows=pit_rows,
        all_rows=all_rows,
        source=source,
        shares=shares,
        shares_wan=shares_wan,
        total_shares=total_shares,
        total_shares_wan=total_shares_wan,
        float_shares=float_shares,
        float_shares_wan=float_shares_wan,
        market_cap=market_cap,
        market_cap_total=market_cap_total,
        market_cap_float=market_cap_float,
        close=close,
        np_parent=np_parent,
        np_adj=np_adj,
        status=status,
        hard_stops=hard_stops,
        warnings=warnings,
    )


def _build_base_output_core(
    *,
    code6: str,
    extracted: dict[str, Any],
    raw: dict[str, Any],
    market: dict[str, Any],
    cutoff: str,
    pit_status: str,
    annual: list[dict[str, Any]],
    cycle_mid: float | None,
    pit_rows: list[dict[str, Any]],
    all_rows: list[dict[str, Any]],
    source: str,
    shares: float | None,
    shares_wan: float | None,
    total_shares: float | None,
    total_shares_wan: float | None,
    float_shares: float | None,
    float_shares_wan: float | None,
    market_cap: float | None,
    market_cap_total: float | None,
    market_cap_float: float | None,
    close: float | None,
    np_parent: float | None,
    np_adj: float | None,
    status: str,
    hard_stops: list[str],
    warnings: list[str],
) -> dict[str, Any]:
    """构建核心基础估值输出字典。"""
    market_data = _build_market_data(market, shares, shares_wan, total_shares, total_shares_wan,
                                     float_shares, float_shares_wan, market_cap, market_cap_total,
                                     market_cap_float, close)
    financial_data = _build_financial_data(extracted, np_parent, np_adj)
    metadata = _build_metadata(
        code6, source, cutoff, pit_status, raw, extracted, annual, cycle_mid,
        pit_rows, all_rows, warnings,
    )
    metadata["status"] = status
    metadata["hard_stops"] = list(hard_stops)
    metadata["ok"] = status == "PASS"
    return {**market_data, **financial_data, **metadata}


def _build_market_data(
    market: dict[str, Any],
    shares: float | None,
    shares_wan: float | None,
    total_shares: float | None,
    total_shares_wan: float | None,
    float_shares: float | None,
    float_shares_wan: float | None,
    market_cap: float | None,
    market_cap_total: float | None,
    market_cap_float: float | None,
    close: float | None,
) -> dict[str, Any]:
    """构建市场数据部分。"""
    return {
        "name": market.get("name") or "",
        "close": close,
        "trade_date": market.get("trade_date") or "",
        "amount": market.get("amount"),
        "volume": market.get("volume"),
        "amount_avg_20": market.get("amount_avg_20"),
        "volume_avg_20": market.get("volume_avg_20"),
        "shares": shares,
        "shares_wan": shares_wan,
        "total_shares": total_shares,
        "total_shares_wan": total_shares_wan,
        "float_shares": float_shares,
        "float_shares_wan": float_shares_wan,
        "market_cap": market_cap,
        "market_cap_total": market_cap_total,
        "market_cap_float": market_cap_float,
        "shares_basis": "total",
        # C3-1：加权/摊薄股本首期无独立源，显式留空（禁止用流通冒充）
        "weighted_avg_shares": None,
        "diluted_shares": None,
        "valuation_trade_date": market.get("trade_date") or "",
    }


def _build_financial_data(
    extracted: dict[str, Any],
    np_parent: float | None,
    np_adj: float | None,
) -> dict[str, Any]:
    """构建财务数据部分。"""
    return {
        "eps": extracted.get("eps"),
        "bps": extracted.get("bps"),
        "np_parent": np_parent,
        "np_adj": np_adj,
        "pe_ratio": extracted.get("pe_ratio"),
        "pb_ratio": extracted.get("pb_ratio"),
        "roe": extracted.get("roe"),
        "revenue_growth": extracted.get("revenue_growth"),
        "debt_to_asset": extracted.get("debt_to_asset"),
        "equity_ratio": extracted.get("equity_ratio"),
        "equity_to_asset_pct": extracted.get("equity_to_asset_pct"),
        "debt_to_equity": extracted.get("debt_to_equity"),
        "total_assets": extracted.get("total_assets"),
        "gross_margin_pct": extracted.get("gross_margin_pct"),
        "net_margin_pct": extracted.get("net_margin_pct"),
        "cfo_to_np_pct": extracted.get("cfo_to_np_pct"),
        "cfo_to_sales_pct": extracted.get("cfo_to_sales_pct"),
        "ar_days": extracted.get("ar_days"),
        "inventory_days": extracted.get("inventory_days"),
        "interest_cover": extracted.get("interest_cover"),
        "current_ratio": extracted.get("current_ratio"),
        "expense_ratio_pct": extracted.get("expense_ratio_pct"),
        "fixed_asset_pct": extracted.get("fixed_asset_pct"),
        "ops_cf_ps": extracted.get("ops_cf_ps"),
    }


def _build_metadata(
    code6: str,
    source: str,
    cutoff: str,
    pit_status: str,
    raw: dict[str, Any],
    extracted: dict[str, Any],
    annual: list[dict[str, Any]],
    cycle_mid: float | None,
    pit_rows: list[dict[str, Any]],
    all_rows: list[dict[str, Any]],
    warnings: list[str],
) -> dict[str, Any]:
    """构建元数据部分。"""
    return {
        "ok": True,  # 由调用方根据 status 覆盖
        "status": "PASS",  # 由调用方覆盖
        "hard_stops": [],  # 由调用方覆盖
        "code": code6,
        "source": source,
        "data_cutoff_date": cutoff,
        "pit_status": pit_status,
        "publish_date": _publish_date(raw) if raw else "",
        "report_date": extracted.get("report_date"),
        "annual_history": annual,
        "cycle_mid_profit": cycle_mid,
        "history_n": len(pit_rows),
        "history_total_n": len(all_rows),
        "warnings": warnings,
        "cache_path": str(_cache_path(code6)),
    }


def load_valuation_inputs(
    symbol: str,
    *,
    force_refresh: bool = False,
    data_cutoff_date: str | None = None,
    valuation_date: str | None = None,
    cycle_years: int = _CYCLE_YEARS,
) -> dict[str, Any]:
    """按代码加载估值输入。

    valuation_date → 行情收盘时点；data_cutoff_date → 基本面 PIT（报告期≤截止）。
    二者禁止混用。
    """
    code6 = _norm_code6(symbol)
    if not code6:
        return {"ok": False, "error": "bad_symbol", "warnings": ["代码非法"]}

    warnings: list[str] = []
    cutoff = (data_cutoff_date or date.today().isoformat())[:10]
    price_asof = (valuation_date or cutoff)[:10]
    if valuation_date and data_cutoff_date and price_asof != cutoff:
        warnings.append(
            f"日期分离：行情 asof={price_asof}；基本面 cutoff={cutoff}"
        )

    market = load_close_and_name(code6, as_of=price_asof)
    close = market.get("close")

    float_map, total_map = load_shares_maps()
    float_wan = float_map.get(code6)
    total_wan = total_map.get(code6)
    if total_wan is None and float_wan is not None:
        total_wan = float_wan
        warnings.append("通达信总股本(ZGB)缺失，暂用流通股本(LTAG)近似")
    if float_wan is None:
        warnings.append("通达信流通股本(LTAG)缺失")
    if total_wan is None:
        warnings.append("通达信总股本(ZGB)缺失")

    total_shares = float(total_wan) * 10000.0 if total_wan and total_wan > 0 else None
    float_shares = float(float_wan) * 10000.0 if float_wan and float_wan > 0 else None

    core = _load_valuation_core(
        code6,
        force_refresh=force_refresh,
        cutoff=cutoff,
        warnings=warnings,
    )

    out = _compute_valuation_output(
        code6=code6,
        raw=core["raw"],
        pit_rows=core["pit_rows"],
        all_rows=core["all_rows"],
        source=core["source"],
        close=close,
        total_shares=total_shares,
        total_shares_wan=total_wan,
        float_shares=float_shares,
        float_shares_wan=float_wan,
        market=market,
        cutoff=cutoff,
        cycle_years=cycle_years,
        warnings=warnings,
        pit_status=str(core.get("pit_status") or "PIT_INCOMPLETE"),
    )
    return _enrich_from_core_db(out, code6, cutoff=cutoff)


def _fill_core_fields(
    data: dict[str, Any], snap: dict[str, Any]
) -> list[str]:
    fill_keys = (
        "np_parent",
        "np_adj",
        "report_date",
        "publish_date",
        "total_assets",
        "name",
        "capex",
        "delta_nwc",
        "da",
        "cfo",
        "cash",
        "total_debt",
    )
    filled = []
    for key in fill_keys:
        if data.get(key) is None and snap.get(key) is not None:
            data[key] = snap[key]
            filled.append(key)
    if not data.get("annual_history") and snap.get("annual_history"):
        data["annual_history"] = snap["annual_history"]
        filled.append("annual_history")
    if snap.get("balance_latest") and not data.get("balance_latest"):
        data["balance_latest"] = snap.get("balance_latest")
    if snap.get("balance_prior") and not data.get("balance_prior"):
        data["balance_prior"] = snap.get("balance_prior")
    return filled


def _core_snapshot_for_dcf(snap: dict[str, Any]) -> dict[str, Any]:
    return {
        "capex": snap.get("capex"),
        "delta_nwc": snap.get("delta_nwc"),
        "da": snap.get("da"),
        "cfo": snap.get("cfo"),
        "cash": snap.get("cash"),
        "total_debt": snap.get("total_debt"),
        "balance_latest": snap.get("balance_latest") or {},
        "balance_prior": snap.get("balance_prior") or {},
        "report_date": snap.get("report_date"),
    }


def _apply_core_pit(data: dict[str, Any], snap: dict[str, Any]) -> None:
    if (
        data.get("pit_status") != "PIT_OK"
        and snap.get("pit_status") == "PIT_OK"
        and (data.get("publish_date") or snap.get("publish_date"))
    ):
        data["pit_status"] = "PIT_OK"
        data["publish_date"] = data.get("publish_date") or snap.get("publish_date")


def _enrich_from_core_db(
    out: dict[str, Any],
    code6: str,
    *,
    cutoff: str,
) -> dict[str, Any]:
    """C3-4：若 CORE SQLite 有该公司，仅填空合并（不覆盖已有非空值）。"""
    try:
        from .core_db import try_load_core_snapshot
    except Exception:
        return out
    snap = try_load_core_snapshot(code6, cutoff=cutoff)
    if not snap:
        return out

    data = dict(out)
    warnings = list(data.get("warnings") or [])
    filled = _fill_core_fields(data, snap)

    # 供 dcf_inputs 二次解析（含两期资产负债表）
    data["core_db_snapshot"] = _core_snapshot_for_dcf(snap)

    data["core_db"] = {
        "company_id": snap.get("company_id"),
        "periods": snap.get("core_periods") or [],
        "filled_fields": filled,
        "source": "core_db",
    }
    if filled:
        msg = f"CORE事实层填空：{','.join(filled)}"
        if msg not in warnings:
            warnings.append(msg)
    _apply_core_pit(data, snap)
    data["warnings"] = warnings
    return data
