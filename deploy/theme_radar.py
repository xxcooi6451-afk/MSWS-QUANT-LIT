"""题材雷达 API：通达信连板天梯 + 概念重合 + 本地板块资金快照。

提供：
  GET  /api/theme/radar       → 题材热度榜（天梯梯度 × 概念重合 × 资金）
  GET  /api/theme/lianban     → 个股/板块连板天梯
  GET  /api/theme/pipeline_v2 → 连板 V2：四标签 + 一进二/二进三精选
  GET  /api/theme/event_tree  → 涨停原因题材事件树
  GET  /api/theme/event_tree/verify → 事件树次日开盘→收盘验证
  GET  /api/theme/rotation    → 近 N 日题材轮动标签
  GET  /api/theme/persistence → TopN 连续上榜持续度主线（mainline/lifecycle/structure）
  GET  /api/theme/stock       → 个股 TDX 题材基座
  GET  /api/theme/verify/stats→ 明日验证统计（可 track=persist|heat|path）
  GET  /api/theme/verify/list → 验证假设列表
  GET  /api/theme/path_vote   → 涨停×题材 K 线路径相似投票
  POST /api/theme/mine        → TDX 基座 + 外部 AI 研判挖题材
  POST /api/theme/verify      → 写入明日验证假设
  POST /api/theme/mainline/verify → 主线卡一键验证（龙头+中军）
  POST /api/theme/verify/run  → 次日对账
  POST /api/theme/verify/export → 导出命中池
  POST /api/theme/event_tree/verify → 事件树次日开→收验证（可强制刷新）
  POST /api/theme/lianban/refresh → 跑 scripts/tdx_lianban.py 更新天梯 CSV
  POST /api/theme/fund/refresh    → 跑 home/update_sectors.py 更新概念资金（涨幅/净流入）
  POST /api/theme/refresh         → 全量强制：天梯+题材标签+资金+行业日榜
"""
from __future__ import annotations

import contextlib
import csv
import json
import logging
import os
import re
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_DEPLOY_DIR = str(Path(__file__).resolve().parent)
_HOME_DIR = str(Path(_DEPLOY_DIR).parent)

LIANBAN_DIR = os.environ.get(
    "VIBE_LIANBAN_DIR",
    str(Path(_HOME_DIR) / "outputs" / "lianban"),
)
CONCEPT_DB = os.environ.get(
    "VIBE_TDX_CONCEPT_DB",
    str(Path(_HOME_DIR) / "data" / "tdx_concept.db"),
)
SECTORS_DIR = os.environ.get(
    "VIBE_SECTORS_DIR",
    str(Path(_DEPLOY_DIR) / "data" / "sectors"),
)
# 兼容旧快照目录
_ALT_SECTORS = str(Path(_HOME_DIR) / "home" / "data" / "sectors")
# off | file | db | file+db（默认 file+db：旁路 CSV + SQLite）
ZT_REASON_SOURCE = (os.environ.get("VIBE_ZT_REASON_SOURCE") or "file+db").strip().lower()
# 5d | legacy（默认 5d）
THEME_SCORE_MODE = (os.environ.get("VIBE_THEME_SCORE") or "5d").strip().lower()
THEME_WEIGHTS_PATH = os.environ.get(
    "VIBE_THEME_WEIGHTS",
    str(Path(_DEPLOY_DIR) / "data" / "theme_score_weights.json"),
)
THEME_VERIFY_DIR = os.environ.get(
    "VIBE_THEME_VERIFY_DIR",
    str(Path(_HOME_DIR) / "outputs" / "theme_verify"),
)
THEME_PATH_VOTE_CFG = os.environ.get(
    "VIBE_THEME_PATH_VOTE_CFG",
    str(Path(_DEPLOY_DIR) / "data" / "theme_path_vote.json"),
)
THEME_PATH_SIM_ENABLED = (
    os.environ.get("VIBE_THEME_PATH_SIM", "1").strip().lower()
    not in ("0", "off", "false", "no")
)

_CACHE_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {"ts": 0.0, "radar": None, "membership_mode": None}
_CACHE_TTL = int(os.environ.get("VIBE_THEME_CACHE_TTL", "45") or 45)
_WEIGHTS_CACHE: dict[str, Any] = {"path": "", "mtime": 0.0, "weights": None}
_LIANBAN_REFRESH_LOCK = threading.Lock()
_LIANBAN_REFRESH_STATE: dict[str, Any] = {"ts": 0.0, "last": None, "day": ""}
_LIANBAN_REFRESH_TIMEOUT = int(
    os.environ.get("VIBE_LIANBAN_REFRESH_TIMEOUT", "180") or 180
)
_LIANBAN_REFRESH_STAMP = ".lianban_refresh_day"
_FUND_REFRESH_LOCK = threading.Lock()
_FUND_REFRESH_STATE: dict[str, Any] = {"ts": 0.0, "last": None, "day": ""}
_FUND_REFRESH_TIMEOUT = int(
    os.environ.get("VIBE_THEME_FUND_REFRESH_TIMEOUT", "180") or 180
)

_CODE_RE = re.compile(r"^\d{6}$")


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _to_int(v, default=0) -> int:
    try:
        if v in (None, ""):
            return default
        return int(float(v))
    except (TypeError, ValueError):
        return default


def _to_float(v, default=0.0) -> float:
    try:
        if v in (None, ""):
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _norm_code(code: str) -> str:
    digits = "".join(ch for ch in str(code or "") if ch.isdigit())
    return digits[-6:] if len(digits) >= 6 else digits


def _read_csv(path: str) -> list[dict[str, str]]:
    if not path or not Path(path).is_file():
        return []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


def _latest_file(pattern: str) -> str:
    pattern_path = Path(pattern)
    files = sorted(str(path) for path in pattern_path.parent.glob(pattern_path.name))
    return files[-1] if files else ""


def _resolve_ladder_date(date: str | None = None) -> str:
    if date:
        return str(date).replace("-", "")[:8]
    # 优先取目录内最新非空 dated 天梯（避免 latest.csv 内容滞后）
    dated = list_ladder_dates(limit=5)
    if dated:
        return dated[-1]
    latest = str(Path(LIANBAN_DIR) / "lianban_ladder_latest.csv")
    if Path(latest).is_file():
        rows = _read_csv(latest)
        if rows and rows[0].get("date"):
            return str(rows[0]["date"]).replace("-", "")[:8]
    path = _latest_file(str(Path(LIANBAN_DIR) / "lianban_ladder_2*.csv"))
    if path:
        base = Path(path).name
        m = re.search(r"(\d{8})", base)
        if m:
            return m.group(1)
    return datetime.now().strftime("%Y%m%d")


def _ymd(date8: str) -> str:
    d = str(date8).replace("-", "")
    if len(d) == 8:
        return f"{d[:4]}-{d[4:6]}-{d[6:8]}"
    return str(date8)[:10]


def _ladder_csv_nonempty(path: str) -> bool:
    """天梯 CSV 是否含至少一行有效个股（跳过空壳文件污染 asof）。"""
    try:
        if not Path(path).is_file() or Path(path).stat().st_size < 32:
            return False
        for r in _read_csv(path):
            if _CODE_RE.match(_norm_code(r.get("code", ""))):
                return True
    except Exception:
        return False
    return False


def list_ladder_dates(limit: int = 90) -> list[str]:
    """已有个股天梯的交易日（YYYYMMDD），旧→新。跳过空壳 CSV。

    默认 90：覆盖约一季（9月→今 ~70 交易日），避免截断历史窗。
    """
    dates: list[str] = []
    for p in Path(LIANBAN_DIR).glob("lianban_ladder_2*.csv"):
        base = p.name
        if "latest" in base or "range" in base or "daily" in base:
            continue
        m = re.search(r"(\d{8})", base)
        if not m:
            continue
        if not _ladder_csv_nonempty(p):
            continue
        dates.append(m.group(1))
    dates = sorted(set(dates))
    if limit and len(dates) > limit:
        dates = dates[-limit:]
    return dates


def ladder_file_exists(date8: str) -> bool:
    d8 = str(date8).replace("-", "")[:8]
    return (Path(LIANBAN_DIR) / f"lianban_ladder_{d8}.csv").is_file()


_FLOAT_MV_CACHE: dict[str, float] | None = None
_TDX_FLOAT_SHARES_CACHE: dict[str, float] | None = None
_FLOAT_MV_LOCK = threading.Lock()


def _tdx_root() -> str:
    return (
        os.environ.get("TDX_PATH", "").strip()
        or os.environ.get("VIBE_TDX_PATH", "").strip()
        or r"D:\tdx"
    )


def _load_tdx_float_shares(*, force: bool = False) -> dict[str, float]:
    """通达信 base.dbf → {code: 流通股本万股}（本地库，零网络）。"""
    global _TDX_FLOAT_SHARES_CACHE
    with _FLOAT_MV_LOCK:
        if _TDX_FLOAT_SHARES_CACHE is not None and not force:
            return _TDX_FLOAT_SHARES_CACHE
        out: dict[str, float] = {}
        path = str(Path(_tdx_root()) / "T0002" / "hq_cache" / "base.dbf")
        if not Path(path).is_file():
            _TDX_FLOAT_SHARES_CACHE = out
            return out
        try:
            import struct as _struct

            with Path(path).open("rb") as f:
                raw = f.read()
            hlen = _struct.unpack("<H", raw[8:10])[0]
            rlen = _struct.unpack("<H", raw[10:12])[0]
            nrec = _struct.unpack("<I", raw[4:8])[0]
            fields: list[tuple[str, int, int]] = []
            foff = 1
            off = 32
            while off < len(raw) and raw[off] != 0x0D:
                fname = raw[off:off + 11].split(b"\x00")[0].decode("gbk", "ignore")
                flen = raw[off + 16]
                fields.append((fname, foff, flen))
                foff += flen
                off += 32
            lt = next((f for f in fields if f[0] == "LTAG"), None)
            codef = next((f for f in fields if f[0] == "GPDM"), None)
            if lt and codef:
                for i in range(nrec):
                    rec = raw[hlen + i * rlen: hlen + (i + 1) * rlen]
                    if len(rec) < rlen or rec[:1] == b"*":
                        continue
                    code = rec[codef[1]:codef[1] + codef[2]].decode("gbk", "ignore").strip()
                    code = "".join(ch for ch in code if ch.isdigit())[-6:]
                    if len(code) != 6:
                        continue
                    val = rec[lt[1]:lt[1] + lt[2]].decode("gbk", "ignore").strip()
                    try:
                        shares = float(val)
                    except ValueError:
                        continue
                    if shares > 0:
                        out[code] = shares
        except Exception:
            logger.exception("tdx base.dbf float shares read failed")
        _TDX_FLOAT_SHARES_CACHE = out
        return out


def _load_local_float_mv_map(*, force: bool = False) -> dict[str, float]:
    """本地天梯 CSV（含 range）累积 code→流通市值亿元；较新日覆盖旧值。"""
    global _FLOAT_MV_CACHE
    with _FLOAT_MV_LOCK:
        if _FLOAT_MV_CACHE is not None and not force:
            return _FLOAT_MV_CACHE
        out: dict[str, float] = {}
        paths: list[str] = []
        range_p = str(Path(LIANBAN_DIR) / "lianban_ladder_range.csv")
        if Path(range_p).is_file():
            paths.append(range_p)
        for p in sorted(Path(LIANBAN_DIR).glob("lianban_ladder_2*.csv")):
            base = p.name
            if "latest" in base or "range" in base:
                continue
            paths.append(str(p))
        for p in paths:
            try:
                for r in _read_csv(p):
                    code = _norm_code(r.get("code", ""))
                    if not _CODE_RE.match(code):
                        continue
                    mv = _to_float(r.get("float_mv_yi"), default=None)  # type: ignore[arg-type]
                    if mv is not None and mv > 0:
                        out[code] = float(mv)
            except Exception:
                logger.exception("float_mv cache read failed %s", p)
        _FLOAT_MV_CACHE = out
        return out


def enrich_ladder_turnover_local(
    stocks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """缺换手时用本地数据回填 turnover_pct。

    优先级：落盘换手 → 当日/历史流通市值×成交额 → 通达信 base.dbf 流通股本×收盘价。
    """
    mv_map = _load_local_float_mv_map()
    shares_map = _load_tdx_float_shares()
    out: list[dict[str, Any]] = []
    for s in stocks or []:
        row = dict(s)
        code = "".join(ch for ch in str(row.get("code") or "") if ch.isdigit())[-6:]
        t_raw = row.get("turnover_pct")
        try:
            t_val = float(t_raw) if t_raw not in (None, "") else None
        except (TypeError, ValueError):
            t_val = None
        if t_val is not None and t_val > 0:
            row["turnover_pct"] = t_val
            out.append(row)
            continue
        mv = row.get("float_mv_yi")
        try:
            mv_val = float(mv) if mv not in (None, "") else None
        except (TypeError, ValueError):
            mv_val = None
        mv_src = ""
        if (mv_val is None or mv_val <= 0) and len(code) == 6 and code in mv_map:
            mv_val = float(mv_map[code])
            mv_src = "local_ladder_hist"
        if (mv_val is None or mv_val <= 0) and len(code) == 6 and code in shares_map:
            try:
                close = float(row.get("close") or row.get("limit_price") or 0)
            except (TypeError, ValueError):
                close = 0.0
            # LTAG=万股 → 流通市值亿 = close × 万股 / 10000
            if close > 0:
                mv_val = round(close * float(shares_map[code]) / 10000.0, 4)
                mv_src = "tdx_base_dbf"
        if mv_val is not None and mv_val > 0:
            row["float_mv_yi"] = mv_val
            if mv_src:
                row["float_mv_source"] = mv_src
        try:
            amount_wan = float(row.get("amount_wan") or 0)
        except (TypeError, ValueError):
            amount_wan = 0.0
        if amount_wan > 0 and mv_val and mv_val > 0:
            row["turnover_pct"] = round(amount_wan / (mv_val * 100.0), 4)
            row["turnover_source"] = mv_src or "local_float_mv"
        out.append(row)
    return out


def load_stock_ladder(
    date: str | None = None, *, fallback_latest: bool | None = None
) -> list[dict[str, Any]]:
    """加载个股连板天梯；显式历史日期缺文件时不借用 latest。"""
    if fallback_latest is None:
        fallback_latest = date is None
    d8 = _resolve_ladder_date(date)
    path = str(Path(LIANBAN_DIR) / f"lianban_ladder_{d8}.csv")
    if not Path(path).is_file():
        if not fallback_latest:
            return []
        path = str(Path(LIANBAN_DIR) / "lianban_ladder_latest.csv")
    rows = []
    for r in _read_csv(path):
        code = _norm_code(r.get("code", ""))
        if not _CODE_RE.match(code):
            continue
        amount_wan = _to_float(r.get("amount_wan"))
        # 缺市值保持 None（东财池常空）；勿用 0 误判「市值过小」
        raw_mv = r.get("float_mv_yi")
        float_mv_yi = None
        if raw_mv not in (None, ""):
            float_mv_yi = _to_float(raw_mv, default=None)  # type: ignore[arg-type]
            if float_mv_yi is not None and float_mv_yi <= 0:
                float_mv_yi = None
        # 优先读落盘换手（东财 hs）；否则 成交额万元 / (流通市值亿元 × 100)
        turnover = None
        raw_turn = r.get("turnover_pct")
        if raw_turn not in (None, ""):
            turnover = _to_float(raw_turn, default=None)  # type: ignore[arg-type]
            if turnover is not None and turnover <= 0:
                turnover = None
        if turnover is None and amount_wan > 0 and float_mv_yi and float_mv_yi > 0:
            turnover = round(amount_wan / (float_mv_yi * 100.0), 4)
        rows.append({
            "date": r.get("date") or _ymd(d8),
            "code": code,
            "name": r.get("name") or "",
            "market": r.get("market") or "",
            "lbts": _to_int(r.get("lbts")),
            "board": r.get("board") or "",
            "board_type": r.get("board_type") or "",
            "pct_chg": _to_float(r.get("pct_chg")),
            "close": _to_float(r.get("close")) or None,
            "limit_price": _to_float(r.get("limit_price")) or None,
            "amount_wan": amount_wan,
            "float_mv_yi": float_mv_yi,
            "turnover_pct": turnover,
            "theme": (r.get("theme") or "").strip(),
            "source": r.get("source") or "",
            "first_zt_time": r.get("first_zt_time") or "",
            "break_count": _to_int(r.get("break_count")),
        })
    rows = enrich_ladder_turnover_local(rows)
    rows.sort(key=lambda x: (-x["lbts"], -(x.get("turnover_pct") or 0), -(x.get("amount_wan") or 0), x["code"]))
    return rows


def _parse_concept_ladder_rows(path: str, d8: str) -> list[dict[str, Any]]:
    rows = [
        {
            "date": r.get("date") or _ymd(d8),
            "code": r.get("code") or "",
            "name": (r.get("name") or "").lstrip("*"),
            "seal": _to_int(r.get("seal")),
            "break": _to_int(r.get("break")),
            "prev_board": _to_int(r.get("prev_board")),
            "lbts": _to_int(r.get("lbts")),
            "height": _to_int(r.get("height")),
            "total_height": _to_int(r.get("total_height")),
            "promote_rate": _to_float(r.get("promote_rate")),
        }
        for r in _read_csv(path)
    ]
    rows.sort(key=lambda x: (-x["total_height"], -x["seal"], -x["height"]))
    return rows


def _ladder_theme_fill_stats(d8: str) -> dict[str, int]:
    """个股天梯 theme/reason 覆盖率（日切交接/板块天梯依赖标签）。"""
    d8 = str(d8).replace("-", "")[:8]
    stocks = load_stock_ladder(d8, fallback_latest=False)
    total = len(stocks or [])
    filled = 0
    for s in stocks or []:
        if str(s.get("theme") or s.get("reason") or "").strip():
            filled += 1
    return {"total": total, "filled": filled}


def _lead_stock_theme_map(date: str | None = None) -> dict[str, list[str]]:
    """东财概念快照 lead_stock → 概念名列表（残留涨停股题材兜底）。"""
    ymd = _ymd(date) if date else ""
    fund_date, by_name = _load_concept_fund_snapshot(ymd or None)
    if not by_name:
        fund_date, by_name = _load_concept_fund_snapshot(None)
    out: dict[str, list[str]] = {}
    for cname, snap in (by_name or {}).items():
        lead = str((snap or {}).get("lead_stock") or "").strip()
        if not lead or not cname:
            continue
        bucket = out.setdefault(lead, [])
        if cname not in bucket:
            bucket.append(str(cname))
    # 附带快照日，便于诊断
    out["__fund_date__"] = [str(fund_date or "")]  # type: ignore[assignment]
    return out


def _em_theme_maps(pool):
    by_code: dict[str, str] = {}
    by_name: dict[str, str] = {}
    for item in pool or []:
        code = str(item.get("c") or "").zfill(6)[-6:]
        name = str(item.get("n") or "").strip()
        theme = str(item.get("hybk") or "").strip()
        if not theme:
            continue
        if len(code) == 6 and code.isdigit():
            by_code[code] = theme
        if name:
            by_name[name] = theme
    return by_code, by_name


def _em_missing_name_map(rows, by_code, by_name):
    name_map: dict[str, list[str]] = {}
    for row in rows:
        if str(row.get("theme") or "").strip():
            continue
        code = _norm_code(row.get("code") or "")
        name = str(row.get("name") or "").strip()
        theme = by_code.get(code) or by_name.get(name) or ""
        if theme and name:
            name_map[name] = [theme]
    return name_map


def _patch_ladder_themes_from_em_zt(d8: str) -> dict[str, Any]:
    """残留空标签：直接抽东财涨停池 hybk（行业/题材）回填。"""
    d8 = str(d8).replace("-", "")[:8]
    try:
        from scripts.em_zt_ladder import fetch_zt_pool
    except Exception as e:
        return {"ok": False, "patched": 0, "error": str(e)}
    try:
        pool = fetch_zt_pool(d8)
    except Exception as e:
        logger.exception("fetch em zt pool for residual themes failed")
        return {"ok": False, "patched": 0, "error": str(e)}
    by_code, by_name = _em_theme_maps(pool)
    if not by_code and not by_name:
        return {"ok": True, "patched": 0, "pool_n": len(pool or [])}

    path = str(Path(LIANBAN_DIR) / f"lianban_ladder_{d8}.csv")
    if not Path(path).is_file():
        return {"ok": False, "patched": 0, "error": "ladder_missing"}
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
        fields = list(rows[0].keys()) if rows else []
    if "theme" not in fields:
        fields.append("theme")

    name_map = _em_missing_name_map(rows, by_code, by_name)
    if not name_map:
        return {"ok": True, "patched": 0, "pool_n": len(pool or [])}
    out = _patch_ladder_themes_by_name(d8, name_map, source="em_zt_hybk")
    out["pool_n"] = len(pool or [])
    return out


def _write_ladder_theme_rows(path, rows, fields, d8):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    latest = str(Path(LIANBAN_DIR) / "lianban_ladder_latest.csv")
    try:
        if Path(latest).is_file():
            with Path(latest).open(encoding="utf-8-sig", newline="") as f:
                latest_rows = list(csv.DictReader(f))
            if latest_rows and str(latest_rows[0].get("date") or "").replace(
                "-", ""
            )[:8] == d8:
                import shutil

                shutil.copy2(path, latest)
    except Exception:
        logger.exception("sync latest ladder after residual theme patch failed")


def _append_reason_rows(reason_path, reason_extra):
    existing: list[dict[str, Any]] = []
    if Path(reason_path).is_file():
        try:
            with Path(reason_path).open(encoding="utf-8-sig", newline="") as f:
                existing = list(csv.DictReader(f))
        except Exception:
            existing = []
    have = {
        _norm_code(row.get("code") or "")
        for row in existing
        if _norm_code(row.get("code") or "")
    }
    for row in reason_extra:
        code = _norm_code(row.get("code") or "")
        if code and code not in have:
            existing.append(row)
            have.add(code)
    with Path(reason_path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["date", "code", "reason", "theme", "source"],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(existing)


def _patch_ladder_themes_by_name(
    d8: str,
    name_to_themes: dict[str, list[str]],
    *,
    source: str = "fund_lead",
) -> dict[str, Any]:
    """按股票名称把仍空的 theme 补上，并追加 zt_reason 行。"""
    d8 = str(d8).replace("-", "")[:8]
    ymd = _ymd(d8)
    path = str(Path(LIANBAN_DIR) / f"lianban_ladder_{d8}.csv")
    if not Path(path).is_file():
        return {"ok": False, "patched": 0, "error": "ladder_missing"}
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
        fields = list(rows[0].keys()) if rows else []
    if "theme" not in fields:
        fields.append("theme")

    patched = 0
    reason_extra: list[dict[str, Any]] = []
    for r in rows:
        if str(r.get("theme") or "").strip():
            continue
        name = str(r.get("name") or "").strip()
        labels = [x for x in (name_to_themes.get(name) or []) if x and x != "__fund_date__"]
        if not labels:
            continue
        theme = "+".join(labels[:2])
        r["theme"] = theme
        patched += 1
        code = _norm_code(r.get("code") or "")
        if code:
            reason_extra.append(
                {
                    "date": ymd,
                    "code": code,
                    "reason": theme,
                    "theme": labels[0],
                    "source": source,
                }
            )

    if patched:
        _write_ladder_theme_rows(path, rows, fields, d8)

    if reason_extra:
        reason_path = str(Path(LIANBAN_DIR) / f"zt_reason_{d8}.csv")
        _append_reason_rows(reason_path, reason_extra)

    return {"ok": True, "patched": patched, "reason_extra": len(reason_extra)}


def _run_tdx_backfill(d8: str) -> dict[str, Any]:
    try:
        from quant.data.tdx_concept_store import TdxConceptStore
        from scripts.theme_reason_from_tdx import backfill_date
    except Exception as e:
        logger.exception("import theme_reason_from_tdx failed")
        return {"ok": False, "error": "import_failed", "message": str(e)}

    store = None
    try:
        store = TdxConceptStore(CONCEPT_DB)
        return backfill_date(
            store=store,
            lianban_dir=LIANBAN_DIR,
            date8=d8,
            top=2,
            max_members=400,
            patch_ladder=True,
            source="tdx_gn",
        )
    except Exception as e:
        logger.exception("ensure_ladder_theme_labels backfill failed")
        return {"ok": False, "error": "backfill_failed", "message": str(e)}
    finally:
        if store is not None:
            with contextlib.suppress(Exception):
                store.close()


def _residual_theme_fill(d8: str, ymd: str) -> tuple[int, int]:
    lead_patched = 0
    em_patched = 0
    mid = _ladder_theme_fill_stats(d8)
    if int(mid.get("filled") or 0) < int(mid.get("total") or 0):
        try:
            lead_map = _lead_stock_theme_map(ymd)
            lead_map.pop("__fund_date__", None)
            lead_out = _patch_ladder_themes_by_name(d8, lead_map, source="fund_lead")
            lead_patched = int(lead_out.get("patched") or 0)
        except Exception:
            logger.exception("residual theme fill from fund lead_stock failed")
    mid2 = _ladder_theme_fill_stats(d8)
    if int(mid2.get("filled") or 0) < int(mid2.get("total") or 0):
        try:
            em_out = _patch_ladder_themes_from_em_zt(d8)
            em_patched = int(em_out.get("patched") or 0)
        except Exception:
            logger.exception("residual theme fill from em zt pool failed")
    return lead_patched, em_patched


def _ensure_result(info, after, miss_n, lead_patched, em_patched, concept_built):
    ymd = after["ymd"]
    return {
        "ok": bool(info.get("ok")) and miss_n == 0,
        "skipped": False,
        "trade_date": ymd,
        "ladder_rows": int(after.get("total") or 0),
        "theme_filled": int(after.get("filled") or 0),
        "theme_fill_ratio": round(
            (after["filled"] / after["total"]) if after.get("total") else 0.0,
            3,
        ),
        "miss_n": miss_n,
        "miss_codes": list(info.get("miss_codes") or []) if miss_n else [],
        "reason_rows": int(info.get("reason_rows") or 0),
        "ladder_patched": int(info.get("ladder_patched") or 0),
        "lead_patched": lead_patched,
        "em_patched": em_patched,
        "concept_built": concept_built,
        "zt_reason_csv": info.get("csv"),
        "message": (
            f"题材标签回填 {ymd} · theme {after.get('filled')}/{after.get('total')}"
            f" · lead兜底 {lead_patched}"
            f" · 东财行业 {em_patched}"
            f" · 板块天梯 {concept_built}"
            + (f" · 仍缺 {miss_n}" if miss_n else "")
        ),
    }


def ensure_ladder_theme_labels(
    date: str | None = None,
    *,
    force: bool = False,
    min_fill_ratio: float = 1.0,
) -> dict[str, Any]:
    """题材标签全量回填：缺一补一，并重建板块天梯。

    - 默认要求 fill_ratio>=1.0（未回填个股全部补齐）
    - TDX 窄/宽 GN → 东财概念 lead_stock 兜底
    - force=True：无视现成标签，重跑提取
    """
    d8 = _resolve_ladder_date(date)
    ymd = _ymd(d8)
    stats = _ladder_theme_fill_stats(d8)
    total = int(stats.get("total") or 0)
    filled = int(stats.get("filled") or 0)
    reason_path = str(Path(LIANBAN_DIR) / f"zt_reason_{d8}.csv")
    has_reason = Path(reason_path).is_file() and Path(reason_path).stat().st_size > 32
    ratio = (filled / total) if total else 0.0
    # 有一只未回填就继续；强制刷新时整批重提
    need = (
        force
        or total == 0
        or filled < total
        or ratio < float(min_fill_ratio)
        or not has_reason
    )
    if not need:
        return {
            "ok": True,
            "skipped": True,
            "reason": "theme_labels_ready",
            "trade_date": ymd,
            "ladder_rows": total,
            "theme_filled": filled,
            "theme_fill_ratio": round(ratio, 3),
            "has_zt_reason": has_reason,
        }

    if not Path(CONCEPT_DB).is_file():
        return {
            "ok": False,
            "skipped": False,
            "error": "concept_db_missing",
            "message": f"概念库不存在：{CONCEPT_DB}",
            "trade_date": ymd,
            "ladder_rows": total,
            "theme_filled": filled,
        }

    info = _run_tdx_backfill(d8)
    if info.get("error"):
        info["trade_date"] = ymd
        return info

    lead_patched, em_patched = _residual_theme_fill(d8, ymd)

    concept_built = 0
    try:
        built = build_concept_ladder_from_stocks(d8, write=True)
        concept_built = len(built or [])
    except Exception:
        logger.exception("rebuild concept ladder after theme backfill failed")

    after = _ladder_theme_fill_stats(d8)
    miss_n = max(0, int(after.get("total") or 0) - int(after.get("filled") or 0))
    try:
        invalidate_cache()
    except Exception:
        logger.exception("invalidate after theme label ensure failed")
    after["ymd"] = ymd
    return _ensure_result(
        info, after, miss_n, lead_patched, em_patched, concept_built
    )


def build_concept_ladder_from_stocks(
    date: str | None = None,
    *,
    write: bool = True,
) -> list[dict[str, Any]]:
    """个股天梯 theme 聚合 → 板块天梯（TDX 云端板块文件缺失时的日切兜底）。"""
    from collections import defaultdict

    from quant.analysis.theme_event_tree import split_theme_labels

    d8 = _resolve_ladder_date(date)
    stocks = load_stock_ladder(d8, fallback_latest=False)
    if not stocks:
        return []
    # label → 统计
    seal: dict[str, int] = defaultdict(int)
    brk: dict[str, int] = defaultdict(int)
    height: dict[str, int] = defaultdict(int)
    total_h: dict[str, int] = defaultdict(int)
    prev_board: dict[str, int] = defaultdict(int)
    for s in stocks:
        labels = split_theme_labels(s.get("theme") or s.get("reason") or "")
        if not labels:
            continue
        lb = int(s.get("lbts") or 0)
        is_break = _to_int(s.get("break_count")) > 0
        for lab in labels:
            if not lab:
                continue
            # 涨停天梯行均计封板；炸板次数字段>0 计炸板
            seal[lab] += 1
            if is_break:
                brk[lab] += 1
            height[lab] = max(height[lab], lb)
            total_h[lab] += max(lb, 1)
            if lb >= 2:
                prev_board[lab] += 1
    rows: list[dict[str, Any]] = []
    ymd = _ymd(d8)
    for lab in seal.keys() | height.keys() | total_h.keys():
        s_n = int(seal.get(lab) or 0)
        p_n = int(prev_board.get(lab) or 0)
        # 晋级率近似：有昨日板→今日连板 的占比（无严格昨日样本时用 prev_board/seal）
        promote = round((p_n / s_n) * 100.0, 1) if s_n else 0.0
        h_n = int(height.get(lab) or 0)
        th_n = int(total_h.get(lab) or 0)
        rows.append({
            "date": ymd,
            "code": "",
            "name": lab,
            "seal": s_n,
            "break": int(brk.get(lab) or 0),
            "prev_board": p_n,
            "lbts": h_n,
            "height": h_n,
            "total_height": th_n,
            "avg_lbts": round(th_n / s_n, 2) if s_n else 0.0,
            "mid_board_n": p_n,
            "promote_rate": promote,
            "source": "stock_theme_agg",
        })
    rows.sort(key=lambda x: (-x["total_height"], -x["seal"], -x["height"]))
    if write and rows:
        path = str(Path(LIANBAN_DIR) / f"concept_ladder_{d8}.csv")
        try:
            Path(LIANBAN_DIR).mkdir(parents=True, exist_ok=True)
            fields = [
                "date", "code", "name", "seal", "break", "prev_board",
                "lbts", "height", "total_height", "avg_lbts", "mid_board_n",
                "promote_rate", "source",
            ]
            with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                w.writeheader()
                for r in rows:
                    w.writerow(r)
        except Exception:
            logger.exception("write concept_ladder_%s failed", d8)
    return rows


def load_concept_ladder(
    date: str | None = None, *, fallback_latest: bool | None = None
) -> list[dict[str, Any]]:
    """加载板块天梯。

    优先同日 concept_ladder_YYYYMMDD.csv；
    缺文件时用当日个股 theme 聚合生成（不再误用过期板块文件冒充今日）。
    """
    if fallback_latest is None:
        fallback_latest = date is None
    d8 = _resolve_ladder_date(date)
    path = str(Path(LIANBAN_DIR) / f"concept_ladder_{d8}.csv")
    if Path(path).is_file():
        return _parse_concept_ladder_rows(path, d8)
    # 同日兜底：从个股天梯聚合，避免显示 11-17 旧板块配 11-30 个股
    built = build_concept_ladder_from_stocks(d8, write=True)
    if built:
        return built
    if not fallback_latest:
        return []
    # 最后才借最新板块文件，并标注日期不一致
    alt = _latest_file(str(Path(LIANBAN_DIR) / "concept_ladder_2*.csv"))
    if not alt:
        return []
    rows = _parse_concept_ladder_rows(alt, d8)
    for r in rows:
        r["stale_file"] = True
    return rows


def _fund_aliases(name: str) -> list[str]:
    from quant.analysis.theme_alias import normalize_theme_label

    n = str(name or "").strip()
    if not n:
        return []
    norm = normalize_theme_label(n)
    out = [n, norm]
    for base in (n, norm):
        if not base:
            continue
        if base.endswith("概念"):
            out.append(base[:-2])
        else:
            out.append(base + "概念")
    # 去重保序
    seen: set[str] = set()
    uniq: list[str] = []
    for a in out:
        if a and a not in seen:
            seen.add(a)
            uniq.append(a)
    return uniq


def _extract_fund_fields(snap: dict[str, Any] | None) -> dict[str, Any]:
    """东财概念快照 → 净流入 / 超大单 / 大单（元）。"""
    if not snap:
        return {
            "net_inflow": None,
            "super_inflow": None,
            "big_inflow": None,
            "mid_inflow": None,
            "small_inflow": None,
            "inflow_ratio": None,
            "super_ratio": None,
            "big_ratio": None,
            "large_force_inflow": None,  # 超大+大
        }
    net = _to_float(snap.get("net_inflow"))
    super_i = _to_float(snap.get("super_inflow"))
    big_i = _to_float(snap.get("big_inflow"))
    mid_i = _to_float(snap.get("mid_inflow"))
    small_i = _to_float(snap.get("small_inflow"))
    if super_i is None and big_i is None:
        large_force = None
    else:
        large_force = (super_i or 0.0) + (big_i or 0.0)
    return {
        "net_inflow": net,
        "super_inflow": super_i,
        "big_inflow": big_i,
        "mid_inflow": mid_i,
        "small_inflow": small_i,
        "inflow_ratio": _to_float(snap.get("inflow_ratio")),
        "super_ratio": _to_float(snap.get("super_ratio")),
        "big_ratio": _to_float(snap.get("big_ratio")),
        "large_force_inflow": large_force,
        "pct": _to_float(snap.get("pct")),
        "lead_stock": snap.get("lead_stock") or "",
        "lead_pct": _to_float(snap.get("lead_pct")),
        "turnover_rate": _to_float(snap.get("turnover_rate") or snap.get("turnover")),
    }


def _match_fund_snap(name: str, fund_by_name: dict[str, dict]) -> dict[str, Any] | None:
    from quant.analysis.theme_alias import normalize_theme_label

    canon = normalize_theme_label(name)
    # 1) 别名表精确 / 常见后缀
    for a in _fund_aliases(name) + ([canon] if canon else []):
        if a in fund_by_name:
            return fund_by_name[a]
    # 2) 资金侧名称归一后与题材 canonical 相同（雅下水电概念 → 雅江水电）
    if canon:
        for fn, snap in fund_by_name.items():
            if normalize_theme_label(fn) == canon:
                return snap
    # 3) 模糊：去「概念」后互相包含
    for a in _fund_aliases(name) + ([canon] if canon else []):
        key = str(a or "").replace("概念", "")
        if not key:
            continue
        for fn, snap in fund_by_name.items():
            fkey = str(fn).replace("概念", "")
            if key == fkey or key in fkey or fkey in key:
                return snap
    return None


def _concept_fund_files() -> list[str]:
    files: list[str] = []
    for root in (Path(SECTORS_DIR), Path(_ALT_SECTORS)):
        files.extend(
            str(path) for path in root.glob("concept_2*.json")
            if "concept_top" not in path.name
        )
    return sorted(set(files))


def _industry_fund_files() -> list[str]:
    files: list[str] = []
    for root in (Path(SECTORS_DIR), Path(_ALT_SECTORS)):
        files.extend(str(path) for path in root.glob("industry_2*.json"))
    return sorted(set(files))


def _load_fund_files_by_date(
    files: list[str],
    *,
    name_re: str,
) -> dict[str, dict[str, dict]]:
    """通用：sector 日快照 → ymd → {name → item}。同日保留较新文件。"""
    by_date: dict[str, dict[str, dict]] = {}
    mtime_by: dict[str, float] = {}
    rx = re.compile(name_re)
    for path in files:
        try:
            with Path(path).open(encoding="utf-8") as f:
                payload = json.load(f)
        except Exception:
            logger.exception("theme_radar: failed to read fund hist %s", path)
            continue
        ymd = str(payload.get("trade_date") or "")[:10]
        if len(ymd) < 10:
            base = Path(path).name
            m = rx.search(base)
            if m:
                d8 = m.group(1)
                ymd = f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}"
        if len(ymd) < 10:
            continue
        try:
            mt = Path(path).stat().st_mtime
        except OSError:
            mt = 0.0
        if ymd in by_date and mt < mtime_by.get(ymd, 0.0):
            continue
        by_name: dict[str, dict] = {}
        for it in payload.get("items") or []:
            name = str(it.get("name") or "").strip()
            if name:
                by_name[name] = it
        if by_name:
            by_date[ymd] = by_name
            mtime_by[ymd] = mt
    return by_date


def _merge_fund_by_date(
    *histories: dict[str, dict[str, dict]],
) -> dict[str, dict[str, dict]]:
    """按日合并多源资金表；后传入的源覆盖同名条目。"""
    out: dict[str, dict[str, dict]] = {}
    for hist in histories:
        for ymd, by_name in (hist or {}).items():
            bucket = out.setdefault(str(ymd)[:10], {})
            bucket.update(by_name or {})
    return out


def _load_industry_fund_history() -> dict[str, dict[str, dict]]:
    """行业板块资金日快照：ymd → {name → item}。"""
    return _load_fund_files_by_date(
        _industry_fund_files(),
        name_re=r"industry_(\d{8})",
    )


def _load_sector_fund_history() -> dict[str, dict[str, dict]]:
    """概念 + 行业资金合并表（行业名覆盖同名概念，供 hybk 甘特挂接）。"""
    return _merge_fund_by_date(
        _load_concept_fund_history(),
        _load_industry_fund_history(),
    )


def _payload_fund_by_name(payload: dict[str, Any] | None) -> dict[str, dict]:
    by_name: dict[str, dict] = {}
    for it in (payload or {}).get("items") or []:
        name = str(it.get("name") or "").strip()
        if name:
            by_name[name] = it
    return by_name


def _load_concept_fund_snapshot(date: str | None = None) -> tuple[str, dict[str, dict]]:
    """读概念资金快照；显式历史日期只允许同日数据。

    无显式日期时取「最新非空」概念文件（跳过空壳 stub，避免涨幅/净流入全 0）。
    """
    if date:
        ymd = _ymd(_resolve_ladder_date(date))
        by_name = _load_sector_fund_history().get(ymd)
        return (ymd, by_name) if by_name is not None else ("", {})

    concept_files = _concept_fund_files()
    industry_files = _industry_fund_files()
    # 概念优先，再行业；自新到旧跳过空 items
    for path in reversed(concept_files or industry_files or []):
        try:
            with Path(path).open(encoding="utf-8") as f:
                payload = json.load(f)
        except Exception:
            logger.exception("theme_radar: failed to read concept snapshot %s", path)
            continue
        by_name = _payload_fund_by_name(payload if isinstance(payload, dict) else None)
        if not by_name:
            continue
        trade_date = str((payload or {}).get("trade_date") or "")[:10]
        if len(trade_date) < 10:
            base = Path(path).name
            m = re.search(r"(?:concept|industry)_(\d{8})", base)
            if m:
                d8 = m.group(1)
                trade_date = f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}"
        return trade_date, by_name
    return "", {}


def _fund_ready_for_ymd(ymd: str) -> bool:
    """天梯基准日是否已有非空概念/行业资金快照（热度榜涨幅/净流入依赖）。"""
    day = str(ymd or "")[:10]
    if len(day) < 10:
        day = _ymd(ymd)
    if not day:
        return False
    return bool(_load_sector_fund_history().get(day))


def _load_concept_fund_history() -> dict[str, dict[str, dict]]:
    """按 trade_date 索引全部概念资金快照：ymd → {name → item}。

    同日多文件时保留较新文件。
    """
    return _load_fund_files_by_date(
        _concept_fund_files(),
        name_re=r"concept_(\d{8})",
    )


def _prefer_ladder_asof_with_fund(date: str | None = None) -> str | None:
    """默认 asof：优先「有天梯且有东财概念/行业资金精确日」的最近交易日。

    东财报表近端可按日回补；断档期只能 TDX 代理。
    显式传入 date 时不改写。
    """
    if date:
        return str(date).replace("-", "")[:8]
    ladders = list_ladder_dates(limit=80)
    if not ladders:
        return None
    fund_dates = set(_load_sector_fund_history().keys())
    if fund_dates:
        for d8 in reversed(ladders):
            if _ymd(d8) in fund_dates:
                return d8
    return ladders[-1]


def _fund_window_gap_note(
    dates: list[str],
    fund_by_date: dict[str, dict[str, dict]],
) -> dict[str, Any]:
    """检测窗内东财概念资金断档（不可 API 回补）。

    窗内零精确 → gap=True；仅有边缘精确但中间空洞 ≥5 个交易日 → hole=True。
    """
    dates = [str(d)[:10] for d in (dates or []) if str(d)[:10]]
    avail = sorted(fund_by_date.keys())
    if not dates:
        return {"gap": False, "hole": False, "note": ""}
    hit = [d for d in dates if d in fund_by_date]
    before = [d for d in avail if d < dates[0]]
    after = [d for d in avail if d > dates[-1]]
    left = before[-1] if before else None
    right = after[0] if after else None
    miss_n = sum(1 for d in dates if d not in fund_by_date)

    if not hit:
        parts = ["东财概念资金窗内无精确日"]
        if left and right:
            parts.append(f"断档 {left}→{right}（概念报表近端无历史，不可回补）")
        elif left:
            parts.append(f"最近快照 {left}（早于窗起）")
        elif right:
            parts.append(f"最近快照 {right}（晚于窗止；≤3 日可软填）")
        parts.append("断档日以 TDX 日线代理为主；请每日跑 home/update_sectors.py 防再断")
        return {
            "gap": True,
            "hole": True,
            "exact_in_window": [],
            "window_miss_n": miss_n,
            "nearest_before": left,
            "nearest_after": right,
            "fund_dates_n": len(avail),
            "note": "；".join(parts),
        }

    # 有精确日但仍大面积缺失（边缘有快照、中间空洞）
    hole = miss_n >= 5
    note = ""
    if hole:
        note = (
            f"东财概念精确 {len(hit)}/{len(dates)}，窗内缺 {miss_n} 日"
            f"（概念报表近端无历史，缺日不可回补；TDX 代理补净流入）"
        )
    return {
        "gap": False,
        "hole": hole,
        "exact_in_window": hit,
        "window_miss_n": miss_n,
        "nearest_before": left,
        "nearest_after": right,
        "fund_dates_n": len(avail),
        "note": note,
    }


def _match_fund_snap_near(
    label: str,
    ymd: str,
    fund_by_date: dict[str, dict[str, dict]],
    *,
    soft_days: int = 5,
    allow_forward: bool = True,
) -> tuple[dict[str, Any] | None, str | None, bool]:
    """题材级资金匹配：当日表有板则精确；新板晚于窗起时用近邻日软填。

    返回 (snap, snap_ymd, exact_theme)。
    """
    ymd = str(ymd or "")[:10]
    if not ymd or not fund_by_date:
        return None, None, False
    if ymd in fund_by_date:
        snap = _match_fund_snap(label, fund_by_date[ymd])
        if snap is not None:
            return snap, ymd, True
    try:
        from datetime import datetime as _dt
        from datetime import timedelta as _td
        d0 = _dt.strptime(ymd, "%Y-%m-%d")
    except Exception:
        return None, None, False
    soft = max(1, int(soft_days))
    # 回溯
    for i in range(1, soft + 1):
        prev = (d0 - _td(days=i)).strftime("%Y-%m-%d")
        by = fund_by_date.get(prev)
        if not by:
            continue
        snap = _match_fund_snap(label, by)
        if snap is not None:
            return snap, prev, False
    # 前瞻（新板刚上市：用上市后首日软填上市前几日）
    if allow_forward:
        for i in range(1, soft + 1):
            nxt = (d0 + _td(days=i)).strftime("%Y-%m-%d")
            by = fund_by_date.get(nxt)
            if not by:
                continue
            snap = _match_fund_snap(label, by)
            if snap is not None:
                return snap, nxt, False
    return None, None, False


def _resolve_fund_day(
    ymd: str,
    fund_by_date: dict[str, dict[str, dict]],
    *,
    soft_days: int = 3,
    allow_forward: bool = True,
    carry_prior: bool = True,
) -> tuple[dict[str, dict] | None, str | None, bool]:
    """取某交易日资金表：精确 → ≤soft_days 回溯 → 可选前瞻 → 可选结转更早快照。

    返回 (by_name, snap_date, exact)。
    """
    if not ymd:
        return None, None, False
    if ymd in fund_by_date:
        return fund_by_date[ymd], ymd, True
    try:
        from datetime import datetime as _dt
        from datetime import timedelta as _td
        d0 = _dt.strptime(ymd[:10], "%Y-%m-%d")
    except Exception:
        return None, None, False
    soft = max(1, int(soft_days))
    # 1) 回溯 soft_days
    for i in range(1, soft + 1):
        prev = (d0 - _td(days=i)).strftime("%Y-%m-%d")
        if prev in fund_by_date:
            return fund_by_date[prev], prev, False
    # 2) 前瞻 soft_days（收盘后已有次日快照时常用）
    if allow_forward:
        for i in range(1, soft + 1):
            nxt = (d0 + _td(days=i)).strftime("%Y-%m-%d")
            if nxt in fund_by_date:
                return fund_by_date[nxt], nxt, False
    # 3) 结转：用窗口日前最近一次有快照的交易日（保证「每天有数」展示）
    if carry_prior and fund_by_date:
        priors = [d for d in fund_by_date if d <= ymd]
        if priors:
            prev = max(priors)
            return fund_by_date[prev], prev, False
        # 窗口早于全部快照：用最早一档（仍标 soft）
        earliest = min(fund_by_date.keys())
        return fund_by_date[earliest], earliest, False
    return None, None, False


def build_daily_fund_top_lists(
    dates: list[str],
    *,
    top_n: int = 30,
    fund_by_date: dict[str, dict[str, dict]] | None = None,
    soft_days: int = 3,
) -> list[dict[str, Any]]:
    """按交易日用东财概念「净流入」重排，输出每日前 top_n 列表。

    排名每天独立计算，不是固定题材集合。返回：
    [{date, exact, snap_date, n, items:[{rank,name,code,net_inflow,super_inflow,...}]}]
    """
    top_n = max(5, min(100, int(top_n or 30)))
    hist = fund_by_date if fund_by_date is not None else _load_concept_fund_history()
    out: list[dict[str, Any]] = []
    for raw in dates or []:
        ymd = str(raw or "")[:10]
        if not ymd:
            continue
        by_name, snap_ymd, exact = _resolve_fund_day(
            ymd, hist, soft_days=soft_days, carry_prior=False, allow_forward=True
        )
        ranked: list[dict[str, Any]] = []
        if by_name:
            rows: list[dict[str, Any]] = []
            for name, snap in by_name.items():
                fields = _extract_fund_fields(snap if isinstance(snap, dict) else None)
                net = fields.get("net_inflow")
                if net is None:
                    continue
                rows.append({
                    "name": str((snap or {}).get("name") or name),
                    "code": str((snap or {}).get("code") or ""),
                    "net_inflow": net,
                    "super_inflow": fields.get("super_inflow"),
                    "big_inflow": fields.get("big_inflow"),
                    "mid_inflow": fields.get("mid_inflow"),
                    "small_inflow": fields.get("small_inflow"),
                    "large_force_inflow": fields.get("large_force_inflow"),
                    "pct": fields.get("pct"),
                })
            rows.sort(
                key=lambda r: (
                    float(r["net_inflow"]),
                    float(r["large_force_inflow"] or 0),
                    str(r["name"]),
                ),
                reverse=True,
            )
            for i, row in enumerate(rows[:top_n], start=1):
                ranked.append({"rank": i, **row})
        out.append({
            "date": ymd,
            "exact": bool(exact),
            "snap_date": snap_ymd,
            "n": len(ranked),
            "universe": len(by_name or {}),
            "items": ranked,
        })
    return out


def _attach_fund_hist_to_themes(
    themes: list[dict[str, Any]],
    *,
    dates: list[str],
    fund_by_date: dict[str, dict[str, dict]],
    soft_days: int = 3,
    carry_prior: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """为每个题材挂每日净流入 / 超大·大·中·小单序列（与 dates 对齐）。"""
    dates = [str(d)[:10] for d in (dates or [])]
    # 预解析每日资金表
    day_tables: list[tuple[dict[str, dict] | None, str | None, bool]] = [
        _resolve_fund_day(
            d, fund_by_date, soft_days=soft_days, carry_prior=carry_prior
        )
        for d in dates
    ]
    exact_n = sum(1 for _, _, ex in day_tables if ex)
    soft_n = sum(1 for t, _, ex in day_tables if t is not None and not ex)
    miss_n = sum(1 for t, _, _ in day_tables if t is None)
    carried_n = 0
    if carry_prior:
        for di, (t, snap_ymd, ex) in enumerate(day_tables):
            if t is None or ex or not snap_ymd:
                continue
            # 超出 soft_days 的填充视为结转
            try:
                from datetime import datetime as _dt
                gap = abs(
                    (_dt.strptime(dates[di], "%Y-%m-%d")
                     - _dt.strptime(snap_ymd[:10], "%Y-%m-%d")).days
                )
                if gap > soft_days:
                    carried_n += 1
            except Exception:
                carried_n += 1

    def _sum_mean(series: list[float | None]) -> tuple[float | None, float | None]:
        vals = [float(v) for v in series if v is not None]
        if not vals:
            return None, None
        total = round(sum(vals), 2)
        return total, round(total / len(vals), 2)

    out: list[dict[str, Any]] = []
    theme_hit_days = 0
    for t in themes:
        label = str(t.get("label") or "")
        net_hist: list[float | None] = []
        lf_hist: list[float | None] = []
        super_hist: list[float | None] = []
        big_hist: list[float | None] = []
        mid_hist: list[float | None] = []
        small_hist: list[float | None] = []
        present: list[bool] = []
        exact_flags: list[bool] = []
        snap_dates: list[str | None] = []
        source_hist: list[str | None] = []
        hit_days = 0
        for di, (by_name, snap_ymd, exact) in enumerate(day_tables):
            # 题材级：当日无板（新板晚上市）时近邻软填分单；净流入留给 TDX 代理补当日值
            snap, theme_snap_ymd, theme_exact = _match_fund_snap_near(
                label,
                dates[di],
                fund_by_date,
                soft_days=max(soft_days, 5),
                allow_forward=True,
            )
            if snap is None and by_name is not None:
                snap = _match_fund_snap(label, by_name)
                theme_snap_ymd = snap_ymd
                theme_exact = bool(exact and snap is not None)
            snap_dates.append(theme_snap_ymd or snap_ymd)
            exact_flags.append(bool(theme_exact))
            if snap is None:
                net_hist.append(None)
                lf_hist.append(None)
                super_hist.append(None)
                big_hist.append(None)
                mid_hist.append(None)
                small_hist.append(None)
                present.append(False)
                source_hist.append(None)
                continue
            fields = _extract_fund_fields(snap)
            # 精确日：四分位+净流入全用东财。
            # 整日缺快照的日级软填：净流入也用东财软值。
            # 当日有表但无该新板、题材近邻软填：分单用东财，净流入留空给 TDX 代理。
            day_theme_hit = (
                by_name is not None
                and _match_fund_snap(label, by_name) is not None
            )
            new_board_soft = (not theme_exact) and exact and (not day_theme_hit)
            if theme_exact:
                net_hist.append(fields.get("net_inflow"))
                source = "em_exact"
            elif new_board_soft:
                net_hist.append(None)
                source = "em_soft"
            else:
                net_hist.append(fields.get("net_inflow"))
                source = "em_soft"
            lf_hist.append(fields.get("large_force_inflow"))
            super_hist.append(fields.get("super_inflow"))
            big_hist.append(fields.get("big_inflow"))
            mid_hist.append(fields.get("mid_inflow"))
            small_hist.append(fields.get("small_inflow"))
            ok = (
                fields.get("net_inflow") is not None
                or fields.get("super_inflow") is not None
                or fields.get("mid_inflow") is not None
            )
            present.append(ok)
            if ok:
                hit_days += 1
                source_hist.append(source)
            else:
                source_hist.append(None)
        if hit_days:
            theme_hit_days += 1
        sum_net, mean_net = _sum_mean(net_hist)
        sum_lf, mean_lf = _sum_mean(lf_hist)
        sum_super, mean_super = _sum_mean(super_hist)
        sum_big, mean_big = _sum_mean(big_hist)
        sum_mid, mean_mid = _sum_mean(mid_hist)
        sum_small, mean_small = _sum_mean(small_hist)
        row = dict(t)
        row.update({
            "net_inflow_hist": net_hist,
            "large_force_hist": lf_hist,
            "super_inflow_hist": super_hist,
            "big_inflow_hist": big_hist,
            "mid_inflow_hist": mid_hist,
            "small_inflow_hist": small_hist,
            "fund_present_hist": present,
            "fund_exact_hist": exact_flags,
            "fund_snap_dates": snap_dates,
            "fund_source_hist": source_hist,
            "fund_hit_days": hit_days,
            "sum_net_inflow": sum_net,
            "mean_net_inflow": mean_net,
            "sum_large_force": sum_lf,
            "mean_large_force": mean_lf,
            "sum_super_inflow": sum_super,
            "mean_super_inflow": mean_super,
            "sum_big_inflow": sum_big,
            "mean_big_inflow": mean_big,
            "sum_mid_inflow": sum_mid,
            "mean_mid_inflow": mean_mid,
            "sum_small_inflow": sum_small,
            "mean_small_inflow": mean_small,
        })
        out.append(row)

    meta = {
        "fund_dates_available": sorted(fund_by_date.keys()),
        "fund_dates_n": len(fund_by_date),
        "window_exact_n": exact_n,
        "window_soft_n": soft_n,
        "window_carry_n": carried_n,
        "window_miss_n": miss_n,
        "window_n": len(dates),
        "theme_with_fund_n": theme_hit_days,
        "soft_days": soft_days,
        "carry_prior": bool(carry_prior),
        "note": (
            f"窗内精确 {exact_n}/{len(dates)} · 近邻软填 {max(0, soft_n - carried_n)}"
            f" · 结转 {carried_n} · 缺失 {miss_n}"
            + (f"；本地共 {len(fund_by_date)} 个资金交易日" if fund_by_date else "；无本地资金快照")
        ),
    }
    return out, meta


def _backfill_fund_display_from_hist(
    themes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """离榜/当日未命中资金快照时，用本地资金序列最近非空值补表格展示列。"""
    out: list[dict[str, Any]] = []
    for t in themes or []:
        row = dict(t)
        if row.get("fund_hit") and row.get("net_inflow") is not None:
            out.append(row)
            continue
        net_hist = list(row.get("net_inflow_hist") or [])
        # attach 用 large_force_hist；兼容旧/测试字段 large_force_inflow_hist
        lf_hist = list(
            row.get("large_force_hist")
            or row.get("large_force_inflow_hist")
            or []
        )
        super_hist = list(row.get("super_inflow_hist") or [])
        last_net = next((v for v in reversed(net_hist) if v is not None), None)
        last_lf = next((v for v in reversed(lf_hist) if v is not None), None)
        last_super = next((v for v in reversed(super_hist) if v is not None), None)
        if last_net is None and last_lf is None and last_super is None:
            out.append(row)
            continue
        if row.get("net_inflow") is None and last_net is not None:
            row["net_inflow"] = last_net
        if row.get("large_force_inflow") is None and last_lf is not None:
            row["large_force_inflow"] = last_lf
        if row.get("super_inflow") is None and last_super is not None:
            row["super_inflow"] = last_super
        row["fund_hit"] = True
        row["fund_from_hist"] = True
        out.append(row)
    return out


def _attach_fund_to_persistence(
    themes: list[dict[str, Any]],
    *,
    fund_by_name: dict[str, dict],
    fund_date: str,
    trade_date: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """把板块净流入/超大单/大单挂到持续度题材上。"""
    fund_ymd = str(fund_date or "")[:10]
    trade_ymd = str(trade_date or "")[:10]
    fund_fresh = bool(fund_ymd and trade_ymd and fund_ymd == trade_ymd)
    # 允许差 3 个自然日仍作「软新鲜」（周末）
    soft_fresh = fund_fresh
    if fund_ymd and trade_ymd and not fund_fresh:
        try:
            from datetime import datetime as _dt
            d0 = _dt.strptime(fund_ymd, "%Y-%m-%d")
            d1 = _dt.strptime(trade_ymd, "%Y-%m-%d")
            soft_fresh = abs((d1 - d0).days) <= 3
        except Exception:
            soft_fresh = False

    hit = 0
    out = []
    for t in themes:
        snap = _match_fund_snap(str(t.get("label") or ""), fund_by_name)
        fields = _extract_fund_fields(snap)
        row = dict(t)
        row.update({
            "net_inflow": fields["net_inflow"],
            "super_inflow": fields["super_inflow"],
            "big_inflow": fields["big_inflow"],
            "mid_inflow": fields["mid_inflow"],
            "small_inflow": fields["small_inflow"],
            "large_force_inflow": fields["large_force_inflow"],
            "inflow_ratio": fields["inflow_ratio"],
            "super_ratio": fields["super_ratio"],
            "big_ratio": fields["big_ratio"],
            "fund_hit": snap is not None,
        })
        if snap is not None:
            hit += 1
        out.append(row)

    # 排序：连续主逻辑不变；资金仅在有命中时作并列打散
    # 过期资金降权：不参与排序键（置 0），但仍展示
    def _fund_key(x: dict) -> float:
        if not soft_fresh or not x.get("fund_hit"):
            return 0.0
        # 优先超大+大单，其次主力净流入
        lf = x.get("large_force_inflow")
        if lf is not None:
            return float(lf)
        return float(x.get("net_inflow") or 0)

    out.sort(
        key=lambda x: (
            -int(x.get("max_streak") or 0),
            -int(x.get("days_in_top") or 0),
            -float(x.get("mean_turnover") or 0),
            -_fund_key(x),
            -int(x.get("streak") or 0),
            0 if x.get("active") else 1,
            x["rank"] if x.get("rank") is not None else 999,
            x.get("label") or "",
        )
    )
    meta = {
        "fund_date": fund_ymd,
        "fund_fresh": fund_fresh,
        "fund_soft_fresh": soft_fresh,
        "fund_hit_n": hit,
        "fund_theme_n": len(out),
        "fund_stale": bool(fund_ymd) and not soft_fresh,
        "fund_note": (
            "资金快照与交易日一致"
            if fund_fresh
            else (
                "资金快照接近交易日（≤3日），作软确认"
                if soft_fresh
                else (
                    f"资金快照过期（{fund_ymd or '无'} vs {trade_ymd}），仅展示不参与排序"
                    if fund_ymd
                    else "无概念资金快照；请跑 home/update_sectors.py"
                )
            )
        ),
    }
    return out, meta


def _open_store():
    if not Path(CONCEPT_DB).is_file():
        return None
    from quant.data.tdx_concept_store import TdxConceptStore
    return TdxConceptStore(CONCEPT_DB)


def _load_reason_csv(date8: str) -> list[dict[str, Any]]:
    """读 outputs/lianban/zt_reason_YYYYMMDD.csv（列：date,code,reason,theme,source）。"""
    d8 = str(date8).replace("-", "")[:8]
    path = str(Path(LIANBAN_DIR) / f"zt_reason_{d8}.csv")
    if not Path(path).is_file():
        # 兼容无日期后缀的手工表
        alt = str(Path(LIANBAN_DIR) / "zt_reason.csv")
        path = alt if Path(alt).is_file() else ""
    if not path:
        return []
    out: list[dict[str, Any]] = []
    ymd = _ymd(d8)
    for r in _read_csv(path):
        code = _norm_code(r.get("code", ""))
        if not _CODE_RE.match(code):
            continue
        raw_date = (r.get("date") or "").strip()
        if raw_date:
            date8 = raw_date.replace("-", "")[:8]
            if date8 != d8:
                continue
            date = raw_date[:10] if "-" in raw_date else _ymd(date8)
        else:
            date = ymd
        reason = (r.get("reason") or r.get("theme") or "").strip()
        theme = (r.get("theme") or reason).strip()
        if not reason and not theme:
            continue
        out.append({
            "date": date,
            "code": code,
            "reason": reason,
            "theme": theme,
            "source": (r.get("source") or "file").strip(),
        })
    return out


def load_reasons_for_date(date: str | None = None) -> tuple[str, dict[str, dict[str, Any]], list[str]]:
    """合并文件源 + DB 旁路表的涨停原因。

    Returns
    -------
    ymd, by_code, sources_used
    """
    from quant.analysis.theme_event_tree import reasons_index

    d8 = _resolve_ladder_date(date)
    ymd = _ymd(d8)
    mode = ZT_REASON_SOURCE
    sources_used: list[str] = []
    merged: dict[str, dict[str, Any]] = {}

    use_file = mode in ("file", "file+db", "db+file", "on", "1", "true")
    use_db = mode in ("db", "file+db", "db+file", "on", "1", "true")
    if mode == "off":
        use_file = use_db = False

    if use_file:
        file_rows = _load_reason_csv(d8)
        if file_rows:
            merged.update(reasons_index(file_rows))
            sources_used.append("file")

    if use_db:
        store = _open_store()
        try:
            if store is not None:
                db_rows = store.reasons_on(ymd)
                if db_rows:
                    # 文件优先：已有 code 不覆盖
                    for code, info in reasons_index(db_rows).items():
                        merged.setdefault(code, info)
                    sources_used.append("db")
        finally:
            if store is not None:
                store.close()

    # 天梯 theme 列作为最后兜底（不单独记 source 除非有命中）
    ladder = load_stock_ladder(d8, fallback_latest=(date is None))
    ladder_hit = 0
    for s in ladder:
        theme = (s.get("theme") or "").strip()
        if not theme:
            continue
        code = s["code"]
        if code not in merged:
            merged[code] = {
                "reason": theme,
                "theme": theme,
                "source": s.get("source") or "ladder",
            }
            ladder_hit += 1
    if ladder_hit:
        sources_used.append("ladder_theme")

    return ymd, merged, sources_used


def enrich_ladder_with_reasons(
    stocks: list[dict[str, Any]],
    reasons_by_code: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """把原因回填到天梯行（不改原 CSV）。"""
    out = []
    for s in stocks:
        row = dict(s)
        info = reasons_by_code.get(row.get("code") or "")
        if info:
            if not (row.get("theme") or "").strip():
                row["theme"] = info.get("theme") or info.get("reason") or ""
            row["reason"] = info.get("reason") or row.get("theme") or ""
            row["reason_source"] = info.get("source") or ""
        out.append(row)
    return out


def _score_theme(
    *,
    overlap_count: int,
    zt_total: int,
    seal: int,
    height: int,
    total_height: int,
    pct: float,
    net_inflow: float,
    member_count: int,
) -> int:
    """旧版启发式题材热度分（0-99）；VIBE_THEME_SCORE=legacy 时使用。

    与五维卡同思想：龙头高度优先，厚度/家数边际递减，宽概念惩罚。
    """
    import math

    breadth = (overlap_count / max(zt_total, 1)) * 100
    peak = max(int(height or 0), 0)
    depth = max(int(total_height or 0), 0)
    seal_n = max(int(seal or 0), 0)
    ladder = min(
        42.0,
        (22.0 * math.log1p(peak) / math.log1p(3) if peak else 0.0)
        + min(14.0, 6.0 * math.log1p(depth) / math.log1p(18))
        + min(10.0, 4.0 * math.log1p(seal_n) / math.log1p(12)),
    )
    yi = abs(float(net_inflow or 0.0)) / 1e8
    flow = min(18.0, 10.0 * math.log1p(yi) / math.log1p(8)) * (
        1.0 if float(net_inflow or 0) >= 0 else 0.35
    )
    mom = min(18.0, max(-8.0, float(pct or 0)) * 2.2)
    width_penalty = 0
    if member_count > 600:
        width_penalty = 8
    elif member_count > 350:
        width_penalty = 4
    s = 28 + breadth * 0.35 + ladder + flow + mom - width_penalty
    return int(max(0, min(99, round(s))))


def _theme_weights() -> dict[str, float]:
    from quant.analysis.theme_score import DEFAULT_WEIGHTS, load_weights

    path = THEME_WEIGHTS_PATH
    try:
        mtime = Path(path).stat().st_mtime if path and Path(path).is_file() else 0.0
    except OSError:
        mtime = 0.0
    if (
        _WEIGHTS_CACHE["weights"] is not None
        and _WEIGHTS_CACHE["path"] == path
        and float(_WEIGHTS_CACHE["mtime"]) == mtime
    ):
        return dict(_WEIGHTS_CACHE["weights"])
    weights = load_weights(path) if path else dict(DEFAULT_WEIGHTS)
    _WEIGHTS_CACHE["path"] = path
    _WEIGHTS_CACHE["mtime"] = mtime
    _WEIGHTS_CACHE["weights"] = dict(weights)
    return weights


def _first_zt_score(times: list[str]) -> float:
    """首封时间越早分越高（无数据给中性 50）。"""
    best = None
    for t in times:
        s = str(t or "").strip().replace(":", "")
        if not s or not s.isdigit():
            continue
        # HHMMSS or HHMM
        if len(s) >= 6 or len(s) >= 4:
            minutes = int(s[:2]) * 60 + int(s[2:4])
        else:
            continue
        if best is None or minutes < best:
            best = minutes
    if best is None:
        return 50.0
    # 09:30=570 → 高；14:50=890 → 低
    return max(0.0, min(30.0, (900 - best) / 12.0))


def _ladder_metrics_from_matched(
    matched: list[dict[str, Any]],
) -> dict[str, Any]:
    """涨停成分 → 天梯字段。

    height/lbts：龙头连板高度（max lbts）
    total_height：梯队厚度（各成分 lbts 之和，首板按 1）
    mid_board_n：中军家数（lbts≥2）
    promote_rate：代理晋级率 = 中军 / 封板（无昨日样本时的可复现近似）
    """
    if not matched:
        return {
            "seal": 0,
            "height": 0,
            "total_height": 0,
            "lbts": 0,
            "avg_lbts": 0.0,
            "mid_board_n": 0,
            "promote_rate": 0.0,
            "lead_stock": "",
            "lead_pct": 0.0,
        }
    seal = len(matched)
    lbts_list = [max(int(s.get("lbts") or 0), 0) for s in matched]
    height = max(lbts_list) if lbts_list else 0
    total_height = sum(max(v, 1) for v in lbts_list)
    mid_board_n = sum(1 for v in lbts_list if v >= 2)
    lead = max(
        matched,
        key=lambda s: (int(s.get("lbts") or 0), float(s.get("pct_chg") or 0)),
    )
    return {
        "seal": seal,
        "height": height,
        "total_height": total_height,
        "lbts": height,
        "avg_lbts": round(total_height / seal, 2) if seal else 0.0,
        "mid_board_n": mid_board_n,
        "promote_rate": round((mid_board_n / seal) * 100.0, 1) if seal else 0.0,
        "lead_stock": str(lead.get("name") or ""),
        "lead_pct": float(lead.get("pct_chg") or 0.0),
    }


def _batch_zt_overlap_codes(
    store: Any,
    ymd: str,
    concept_ids: list[str],
    *,
    membership_mode: str,
    zt_codes: list[str],
) -> dict[str, list[str]]:
    """concept_id → 当日涨停成分代码（一次 SQL，避免逐概念 N+1）。"""
    out: dict[str, list[str]] = {}
    ids = [c for c in concept_ids if c]
    codes = [_norm_code(c) for c in zt_codes if _norm_code(c)]
    if not ids or not codes or store is None:
        return out
    try:
        conn = getattr(store, "conn", None)
        if conn is None:
            return out
        id_ph = ",".join("?" for _ in ids)
        code_ph = ",".join("?" for _ in codes)
        if membership_mode == "point_in_time" and hasattr(store, "_snapshot_at"):
            snap = store._snapshot_at(ymd)
            if not snap:
                return out
            rows = conn.execute(
                f"""
                SELECT sc.concept_id, sc.code
                FROM concept_snapshot_member sc
                WHERE sc.snapshot_id = ?
                  AND sc.concept_id IN ({id_ph})
                  AND sc.code IN ({code_ph})
                """,
                [snap["snapshot_id"], *ids, *codes],
            ).fetchall()
        else:
            rows = conn.execute(
                f"""
                SELECT sc.concept_id, sc.code
                FROM stock_concept sc
                WHERE sc.concept_id IN ({id_ph})
                  AND sc.code IN ({code_ph})
                """,
                [*ids, *codes],
            ).fetchall()
        for row in rows:
            cid = str(row["concept_id"] if hasattr(row, "keys") else row[0])
            code = _norm_code(row["code"] if hasattr(row, "keys") else row[1])
            if not cid or not code:
                continue
            out.setdefault(cid, []).append(code)
    except Exception:
        logger.exception("batch zt overlap codes failed")
    return out


def _fill_overlap_seal(entry: dict[str, Any]) -> None:
    overlap = int(entry.get("overlap_count") or 0)
    if overlap > 0 and int(entry.get("seal") or 0) <= 0:
        entry["seal"] = overlap
        entry["total_height"] = max(int(entry.get("total_height") or 0), overlap)


def _merge_ladder_metrics(entry: dict[str, Any], metrics: dict[str, Any]) -> None:
    for field in ("seal", "height", "total_height", "lbts"):
        entry[field] = max(
            int(entry.get(field) or 0), int(metrics[field] or 0)
        )
    if metrics.get("avg_lbts") is not None:
        entry["avg_lbts"] = max(
            float(entry.get("avg_lbts") or 0), float(metrics["avg_lbts"] or 0)
        )
    if metrics.get("mid_board_n") is not None:
        entry["mid_board_n"] = max(
            int(entry.get("mid_board_n") or 0), int(metrics["mid_board_n"] or 0)
        )
    if not float(entry.get("promote_rate") or 0):
        entry["promote_rate"] = metrics["promote_rate"]
    if not str(entry.get("lead_stock") or "").strip() and metrics["lead_stock"]:
        entry["lead_stock"] = metrics["lead_stock"]
        entry["lead_pct"] = metrics["lead_pct"]


def _fallback_ladder_entry(
    entry: dict[str, Any], stock_ladder: list[dict[str, Any]]
) -> None:
    _fill_overlap_seal(entry)
    if int(entry.get("overlap_count") or 0) <= 0 and int(entry.get("seal") or 0) > 0:
        entry["overlap_count"] = int(entry["seal"])
        zt_total = int(entry.get("zt_total") or len(stock_ladder) or 1)
        entry["overlap_ratio"] = entry["overlap_count"] / max(zt_total, 1)
    if not entry.get("stocks"):
        matched = _theme_matched_stocks(
            entry.get("name") or "", stock_ladder, reasons_by_code=None
        )
        if matched:
            entry["stocks"] = matched


def _backfill_theme_ladder_fields(
    merged: dict[str, dict[str, Any]],
    *,
    stock_ladder: list[dict[str, Any]],
    overlap_rows: list[dict[str, Any]],
    codes_by_concept: dict[str, list[str]],
) -> None:
    """给缺封板/高度的题材补天梯字段；给缺重合的题材用封板数回填。"""
    stock_by = {_norm_code(s.get("code") or ""): s for s in stock_ladder}
    stock_by = {k: v for k, v in stock_by.items() if k}
    name_by_cid = {
        str(ov.get("concept_id") or ""): str(ov.get("name") or "")
        for ov in overlap_rows
        if ov.get("concept_id") and ov.get("name")
    }
    for cid, codes in (codes_by_concept or {}).items():
        name = name_by_cid.get(cid) or ""
        entry = merged.get(name)
        if not entry:
            continue
        matched = [stock_by[c] for c in codes if c in stock_by]
        if matched:
            # P2 角色/候选依赖 theme.stocks；把涨停重合成分挂上
            entry["stocks"] = matched
        metrics = _ladder_metrics_from_matched(matched)
        if metrics["seal"] <= 0:
            _fill_overlap_seal(entry)
            continue
        _merge_ladder_metrics(entry, metrics)

    # overlap 行没拉到成分时的兜底
    for entry in merged.values():
        _fallback_ladder_entry(entry, stock_ladder)


def _theme_matched_stocks(
    name: str,
    stock_ladder: list[dict[str, Any]],
    *,
    reasons_by_code: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """按题材名/别名从涨停天梯匹配成分股。"""
    from quant.analysis.theme_event_tree import (
        normalize_theme_label,
        split_theme_labels,
    )

    key = normalize_theme_label(name)
    aliases = {key, name.strip(), key + "概念", name.strip().replace("概念", "")}
    aliases = {a for a in aliases if a}
    reasons = reasons_by_code or {}
    matched: list[dict[str, Any]] = []
    for s in stock_ladder:
        code = s.get("code") or ""
        theme_raw = (s.get("theme") or "")
        reason_raw = ""
        info = reasons.get(code) or {}
        if info:
            theme_raw = theme_raw or info.get("theme") or ""
            reason_raw = info.get("reason") or ""
        labels = set(split_theme_labels(theme_raw)) | set(split_theme_labels(reason_raw))
        labels |= {normalize_theme_label(theme_raw)} if theme_raw else set()
        if labels & aliases or any(
            a in (theme_raw + reason_raw) for a in aliases if len(a) >= 2
        ):
            matched.append(s)
    return matched


def _theme_aux_signals(
    name: str,
    stock_ladder: list[dict[str, Any]],
    reasons_by_code: dict[str, dict[str, Any]],
    concept_row: dict[str, Any] | None,
) -> dict[str, Any]:
    """为五维评分收集辅证信号。"""
    matched = _theme_matched_stocks(
        name, stock_ladder, reasons_by_code=reasons_by_code
    )

    break_vals = [float(s.get("break_count") or 0) for s in matched]
    avg_break = sum(break_vals) / len(break_vals) if break_vals else float(
        (concept_row or {}).get("break") or 0
    )
    first_times = [str(s.get("first_zt_time") or "") for s in matched]
    reason_hit = 0
    for s in matched:
        code = s.get("code") or ""
        if reasons_by_code.get(code) or (s.get("theme") or "").strip():
            reason_hit += 1
    ratio = reason_hit / max(1, len(matched)) if matched else 0.0
    # 简单催化词
    kw = ("政策", "订单", "突破", "重组", "加持", "涨价", "出口", "备案", "获批")
    keyword_hits = 0
    for s in matched:
        info = reasons_by_code.get(s.get("code") or "") or {}
        text = (info.get("reason") or s.get("theme") or "") + (info.get("theme") or "")
        keyword_hits += sum(1 for k in kw if k in text)

    return {
        "theme_zt_count": len(matched),
        "break_count": avg_break,
        "reason_hit_ratio": ratio,
        "keyword_hits": keyword_hits,
        "first_zt_score": _first_zt_score(first_times),
    }


def _rotation_hit(index, raw_name, normalized):
    return (
        index.get(raw_name)
        or index.get(raw_name.replace("概念", ""))
        or index.get(normalized)
        or index.get(normalized + "概念")
        or index.get(raw_name + "概念")
    )


def _mark_new_rotation(theme):
    present = (
        int(theme.get("overlap_count") or 0) > 0
        or int(theme.get("seal") or 0) > 0
        or int(theme.get("total_height") or 0) > 0
    )
    if present:
        theme["rotation_tag"] = "新晋"
        theme["tag"] = "新晋"
        theme["rotation_streak"] = 1
        theme["streak"] = 1
        theme["max_streak"] = 1
        theme["zt_count_hist"] = [
            int(theme.get("overlap_count") or theme.get("seal") or 0)
        ]
        theme["present_hist"] = [True]
        theme["rotation_synthetic"] = True
    else:
        theme["rotation_tag"] = None
        theme["tag"] = None
        theme["rotation_streak"] = 0
        theme["streak"] = 0


def _enrich_rotation_theme(theme, index, top_n):
    from quant.analysis.theme_alias import normalize_theme_label
    from quant.analysis.theme_continuation import (
        apply_continuation_verdict,
        derive_radar_fund_features,
    )

    raw_name = str(theme.get("name") or "")
    normalized = normalize_theme_label(raw_name)
    hit = _rotation_hit(index, raw_name, normalized)
    if hit:
        theme["rotation_tag"] = hit.get("tag")
        theme["tag"] = hit.get("tag")
        theme["rotation_streak"] = hit.get("streak")
        theme["streak"] = hit.get("streak")
        theme["max_streak"] = hit.get("max_streak")
        theme["rank_hist"] = hit.get("rank_hist")
        theme["zt_count_hist"] = hit.get("zt_count_hist")
        theme["present_hist"] = hit.get("present_hist")
    else:
        _mark_new_rotation(theme)
    features = derive_radar_fund_features(
        net_inflow=theme.get("net_inflow"),
        large_force=theme.get("large_force_inflow"),
        super_inflow=theme.get("super_inflow"),
        big_inflow=theme.get("big_inflow"),
        pct=theme.get("pct"),
    )
    theme.update(
        {
            key: features[key]
            for key in (
                "fund_available",
                "fund_cons",
                "fund_struct",
                "fund_fmom",
                "fund_align",
                "fund_pos_streak",
                "fund_score",
                "net_inflow_hist",
                "large_force_hist",
            )
            if key in features
        }
    )
    enriched = apply_continuation_verdict(theme, top_n=top_n)
    theme["continuation_verdict"] = enriched.get("continuation_verdict")
    theme["continuation_score"] = enriched.get("continuation_score")
    theme["continuation_reason"] = enriched.get("continuation_reason")
    theme["continuation_ladder_n"] = enriched.get("continuation_ladder_n")


def _apply_radar_rotation(themes, d8, top_n):
    try:
        rotation = get_theme_rotation(d8, n=5)
        index = rotation_index(rotation)
        for theme in themes:
            _enrich_rotation_theme(theme, index, top_n)
        return {
            "dates": rotation.get("dates"),
            "missing_dates": rotation.get("missing_dates"),
            "degraded": rotation.get("degraded"),
            "tag_summary": rotation.get("tag_summary"),
            "n": rotation.get("n"),
            "rotation_stage": rotation.get("rotation_stage"),
            "handoff": (rotation.get("rotation_stage") or {}).get("handoff"),
        }
    except Exception:
        logger.exception("theme rotation embed failed")
        return None


def get_theme_radar(
    top_n: int = 30,
    date: str | None = None,
    membership_mode: str = "point_in_time",
) -> dict[str, Any]:
    """题材热度雷达：TDX 涨停重合 ∪ 板块天梯 ∪ 资金快照。"""
    if membership_mode not in ("point_in_time", "current"):
        raise ValueError("membership_mode must be 'point_in_time' or 'current'")
    top_n = max(5, min(80, int(top_n or 30)))
    with _CACHE_LOCK:
        now = datetime.now(UTC).timestamp()
        if (
            _CACHE["radar"] is not None
            and date is None
            and _CACHE.get("membership_mode") == membership_mode
            and now - float(_CACHE["ts"]) < _CACHE_TTL
        ):
            cached = dict(_CACHE["radar"])
            cached["cached"] = True
            return cached

    d8 = _resolve_ladder_date(date)
    ymd = _ymd(d8)
    stock_ladder = load_stock_ladder(d8, fallback_latest=(date is None))
    concept_ladder = load_concept_ladder(d8, fallback_latest=(date is None))
    # 热度榜涨幅/净流入对齐天梯基准日；缺精确日再退最新非空快照
    fund_date, fund_by_name = _load_concept_fund_snapshot(ymd)
    fund_aligned = bool(fund_by_name) and str(fund_date or "")[:10] == ymd
    if not fund_by_name:
        fund_date, fund_by_name = _load_concept_fund_snapshot(None)
        fund_aligned = bool(fund_by_name) and str(fund_date or "")[:10] == ymd
    _, reasons_by_code, _ = load_reasons_for_date(d8)
    stock_ladder = enrich_ladder_with_reasons(stock_ladder, reasons_by_code)
    use_5d = THEME_SCORE_MODE not in ("legacy", "old", "1d", "single")
    weights = _theme_weights() if use_5d else {}

    store = _open_store()
    overlap_rows: list[dict] = []
    codes_by_concept: dict[str, list[str]] = {}
    membership_status = "unavailable" if store is None else "empty"
    membership_warning = (
        "" if store is not None else "TDX concept database unavailable"
    )
    try:
        if store is not None:
            from quant.data.tdx_concept_store import ConceptSnapshotNotFound

            try:
                overlap_rows = store.zt_concept_overlap(
                    ymd,
                    kind="GN",
                    min_members=5,
                    max_members=800,
                    membership_mode=membership_mode,
                )
                if overlap_rows:
                    membership_status = "available"
                    # 关库前拉齐概念×涨停成分，供后续补封板/高度
                    zt_codes = [_norm_code(s.get("code") or "") for s in stock_ladder]
                    zt_codes = [c for c in zt_codes if c]
                    codes_by_concept = _batch_zt_overlap_codes(
                        store,
                        ymd,
                        [str(r.get("concept_id") or "") for r in overlap_rows],
                        membership_mode=membership_mode,
                        zt_codes=zt_codes,
                    )
            except ConceptSnapshotNotFound as exc:
                membership_status = "unavailable"
                membership_warning = str(exc)
    finally:
        if store is not None:
            store.close()

    membership_snapshot = None
    if overlap_rows:
        snapshot_ids = {
            str(row.get("snapshot_id") or "")
            for row in overlap_rows
            if row.get("snapshot_id")
        }
        if membership_mode == "current":
            membership_status = "available"
        elif len(snapshot_ids) == 1:
            first = overlap_rows[0]
            membership_snapshot = {
                "snapshot_id": snapshot_ids.pop(),
                "source_snapshot_at": first.get("source_snapshot_at"),
            }
            membership_status = "available"
        else:
            membership_status = "unavailable"
            membership_warning = (
                "TDX concept snapshot metadata is missing or inconsistent"
            )
            overlap_rows = []
            codes_by_concept = {}

    ladder_by_name = {c["name"]: c for c in concept_ladder}
    # 名称归一：DeepSeek概念 ↔ DeepSeek
    def _aliases(name: str) -> list[str]:
        n = name.strip()
        out = [n]
        if n.endswith("概念"):
            out.append(n[:-2])
        else:
            out.append(n + "概念")
        return out

    merged: dict[str, dict[str, Any]] = {}

    for ov in overlap_rows:
        name = ov["name"]
        entry = merged.setdefault(name, {
            "name": name,
            "concept_id": ov.get("concept_id") or f"GN:{name}",
            "kind": "GN",
            "overlap_count": 0,
            "zt_total": ov.get("zt_total") or len(stock_ladder),
            "overlap_ratio": 0.0,
            "member_count": ov.get("member_count") or 0,
            "seal": 0,
            "height": 0,
            "total_height": 0,
            "lbts": 0,
            "promote_rate": 0.0,
            "pct": 0.0,
            "net_inflow": 0.0,
            "super_inflow": None,
            "big_inflow": None,
            "large_force_inflow": None,
            "inflow_ratio": None,
            "lead_stock": "",
            "lead_pct": 0.0,
            "source_bits": [],
        })
        entry["overlap_count"] = int(ov.get("overlap_count") or 0)
        entry["overlap_ratio"] = float(ov.get("overlap_ratio") or 0)
        entry["member_count"] = int(ov.get("member_count") or entry["member_count"])
        entry["source_bits"].append("tdx_overlap")

    for cl in concept_ladder:
        name = cl["name"]
        hit_name = name
        if name not in merged:
            for a in _aliases(name):
                if a in merged:
                    hit_name = a
                    break
        entry = merged.setdefault(hit_name, {
            "name": hit_name,
            "concept_id": f"GN:{hit_name}",
            "kind": "GN",
            "overlap_count": 0,
            "zt_total": len(stock_ladder),
            "overlap_ratio": 0.0,
            "member_count": 0,
            "seal": 0,
            "height": 0,
            "total_height": 0,
            "lbts": 0,
            "promote_rate": 0.0,
            "pct": 0.0,
            "net_inflow": 0.0,
            "super_inflow": None,
            "big_inflow": None,
            "large_force_inflow": None,
            "inflow_ratio": None,
            "lead_stock": "",
            "lead_pct": 0.0,
            "source_bits": [],
        })
        entry["seal"] = max(entry["seal"], cl["seal"])
        entry["height"] = max(entry["height"], cl["height"])
        entry["total_height"] = max(entry["total_height"], cl["total_height"])
        entry["lbts"] = max(entry["lbts"], cl["lbts"])
        entry["promote_rate"] = max(entry["promote_rate"], cl["promote_rate"])
        if "tdx_ladder" not in entry["source_bits"]:
            entry["source_bits"].append("tdx_ladder")

    for name, entry in list(merged.items()):
        snap = None
        for a in _aliases(name):
            if a in fund_by_name:
                snap = fund_by_name[a]
                break
        if not snap:
            continue
        ff = _extract_fund_fields(snap)
        entry["pct"] = ff.get("pct") or 0.0
        entry["net_inflow"] = ff.get("net_inflow") or 0.0
        entry["super_inflow"] = ff.get("super_inflow")
        entry["big_inflow"] = ff.get("big_inflow")
        entry["large_force_inflow"] = ff.get("large_force_inflow")
        entry["inflow_ratio"] = ff.get("inflow_ratio")
        entry["lead_stock"] = ff.get("lead_stock") or ""
        entry["lead_pct"] = ff.get("lead_pct") or 0.0
        if not entry["member_count"]:
            entry["member_count"] = _to_int(snap.get("up_count")) + _to_int(snap.get("down_count"))
        entry["source_bits"].append("fund_snapshot")

    # TDX 概念名 ≠ 个股 theme 标签时补齐封板/高度/重合，避免热度表后排一片 —/0
    _backfill_theme_ladder_fields(
        merged,
        stock_ladder=stock_ladder,
        overlap_rows=overlap_rows,
        codes_by_concept=codes_by_concept,
    )

    themes = []
    for entry in merged.values():
        zt_total = entry["zt_total"] or len(stock_ladder) or 1
        concept_row = None
        for a in _aliases(entry["name"]):
            if a in ladder_by_name:
                concept_row = ladder_by_name[a]
                break
        if use_5d:
            from quant.analysis.theme_score import score_theme_5d

            aux = _theme_aux_signals(
                entry["name"], stock_ladder, reasons_by_code, concept_row
            )
            scored = score_theme_5d(
                overlap_count=entry["overlap_count"],
                zt_total=zt_total,
                seal=entry["seal"],
                height=entry["height"],
                total_height=entry["total_height"],
                pct=entry["pct"],
                net_inflow=entry["net_inflow"],
                member_count=entry["member_count"],
                max_lbts=entry.get("lbts") or entry["height"],
                promote_rate=entry.get("promote_rate") or 0.0,
                break_count=aux["break_count"],
                reason_hit_ratio=aux["reason_hit_ratio"],
                theme_zt_count=aux["theme_zt_count"] or entry["overlap_count"],
                keyword_hits=aux["keyword_hits"],
                first_zt_score=aux["first_zt_score"],
                weights=weights,
            )
            themes.append({
                **entry,
                "score": scored["score"],
                "dims": scored["dims"],
                "dominant": scored["dominant"],
                "dominant_label": scored["dominant_label"],
                "score_mode": "5d",
                "sources": entry.pop("source_bits"),
            })
        else:
            score = _score_theme(
                overlap_count=entry["overlap_count"],
                zt_total=zt_total,
                seal=entry["seal"],
                height=entry["height"],
                total_height=entry["total_height"],
                pct=entry["pct"],
                net_inflow=entry["net_inflow"],
                member_count=entry["member_count"],
            )
            themes.append({
                **entry,
                "score": score,
                "dims": None,
                "dominant": None,
                "dominant_label": None,
                "score_mode": "legacy",
                "sources": entry.pop("source_bits"),
            })

    themes.sort(
        key=lambda x: (
            -x["score"],
            -x["total_height"],
            -x["overlap_count"],
            -x["seal"],
            -x["pct"],
        )
    )
    themes = themes[:top_n]

    # 天梯梯度摘要
    groups: dict[int, list[dict]] = {}
    for s in stock_ladder:
        groups.setdefault(s["lbts"], []).append({
            "code": s["code"], "name": s["name"], "theme": s["theme"],
        })
    ladder_groups = [
        {"lbts": k, "count": len(v), "stocks": v}
        for k, v in sorted(groups.items(), reverse=True)
    ]

    rotation_brief = _apply_radar_rotation(themes, d8, top_n)

    result = {
        "ok": True,
        "as_of": _now_iso(),
        "trade_date": ymd,
        "fund_snapshot_date": fund_date,
        "fund_aligned": fund_aligned,
        "fund_stale": bool(fund_by_name) and not fund_aligned,
        "membership_mode": membership_mode,
        "membership_status": membership_status,
        "membership_warning": membership_warning,
        "membership_snapshot": membership_snapshot,
        "zt_count": len(stock_ladder),
        "max_lbts": ladder_groups[0]["lbts"] if ladder_groups else 0,
        "themes": themes,
        "ladder_groups": ladder_groups,
        "concept_ladder_top": concept_ladder[:12],
        "rotation": rotation_brief,
        "score_mode": "5d" if use_5d else "legacy",
        "score_weights": weights if use_5d else None,
        "cached": False,
    }
    with _CACHE_LOCK:
        if date is None:
            _CACHE["ts"] = datetime.now(UTC).timestamp()
            _CACHE["radar"] = dict(result)
            _CACHE["radar"]["cached"] = False
            _CACHE["membership_mode"] = membership_mode
    return result


def get_lianban_view(date: str | None = None) -> dict[str, Any]:
    d8 = _resolve_ladder_date(date)
    stocks = load_stock_ladder(d8, fallback_latest=(date is None))
    _, reasons, _ = load_reasons_for_date(date)
    stocks = enrich_ladder_with_reasons(stocks, reasons)
    concepts = load_concept_ladder(d8, fallback_latest=(date is None))
    groups: dict[int, list] = {}
    for s in stocks:
        groups.setdefault(s["lbts"], []).append(s)
    return {
        "ok": True,
        "trade_date": _ymd(d8),
        "stocks": stocks,
        "concept_ladder": concepts,
        "groups": [
            {"lbts": k, "count": len(v), "stocks": v}
            for k, v in sorted(groups.items(), reverse=True)
        ],
        "max_lbts": max((s["lbts"] for s in stocks), default=0),
        "zt_count": len(stocks),
        "reason_hit": len(reasons),
    }


def _lianban_refresh_stamp_path() -> str:
    return str(Path(LIANBAN_DIR) / _LIANBAN_REFRESH_STAMP)


def _today_local_ymd() -> str:
    """本机日历日 YYYY-MM-DD（天梯日切按本地交易日历，不用 UTC）。"""
    return datetime.now().strftime("%Y-%m-%d")


def _read_lianban_refresh_day() -> str:
    """已成功刷新的日历日；内存优先，其次 stamp 文件（扛进程重启）。"""
    mem = str(_LIANBAN_REFRESH_STATE.get("day") or "").strip()
    if mem:
        return mem[:10]
    path = _lianban_refresh_stamp_path()
    try:
        if Path(path).is_file():
            with Path(path).open(encoding="utf-8") as handle:
                raw = handle.read().strip()
            # 支持 YYYY-MM-DD 或 YYYYMMDD
            digits = "".join(ch for ch in raw if ch.isdigit())
            if len(digits) >= 8:
                return f"{digits[:4]}-{digits[4:6]}-{digits[6:8]}"
            if len(raw) >= 10 and raw[4] == "-":
                return raw[:10]
    except Exception:
        logger.exception("read lianban refresh stamp failed")
    last = _LIANBAN_REFRESH_STATE.get("last") or {}
    if last.get("ok") and last.get("refresh_day"):
        return str(last.get("refresh_day"))[:10]
    return ""


def _write_lianban_refresh_day(day: str) -> None:
    d = str(day or "")[:10]
    _LIANBAN_REFRESH_STATE["day"] = d
    path = _lianban_refresh_stamp_path()
    try:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as f:
            f.write(d + "\n")
    except Exception:
        logger.exception("write lianban refresh stamp failed")


def _ladder_stale(today, ladder_asof):
    today_d8 = str(today).replace("-", "")[:8]
    asof_d8 = str(ladder_asof).replace("-", "")[:8]
    return bool(
        datetime.now().weekday() < 5
        and today_d8
        and (not asof_d8 or asof_d8 < today_d8)
    )


def _latest_csv_content_asof() -> str:
    """lianban_ladder_latest.csv 首行 date（可能落后于 dated 文件）。"""
    path = str(Path(LIANBAN_DIR) / "lianban_ladder_latest.csv")
    try:
        if not Path(path).is_file():
            return ""
        rows = _read_csv(path)
        if rows and rows[0].get("date"):
            return _ymd(str(rows[0]["date"]))
    except Exception:
        logger.exception("read latest ladder content asof failed")
    return ""


def _effective_ladder_asof_ymd() -> str:
    """过期判断用基准日：取 dated 最新、latest 内容、资金对齐日中的较旧者。

    避免「已有东财当日 CSV 但 latest 仍前日 / 资金未对齐」时被误判已追上而跳过。
    """
    candidates: list[str] = []
    try:
        resolved = _ymd(_resolve_ladder_date(None))
        if resolved:
            candidates.append(resolved[:10])
    except Exception:
        pass
    latest_c = _latest_csv_content_asof()
    if latest_c:
        candidates.append(latest_c[:10])
    try:
        pref = _prefer_ladder_asof_with_fund(None)
        if pref:
            candidates.append(_ymd(pref)[:10])
    except Exception:
        pass
    good = [c for c in candidates if len(c) >= 10]
    if not good:
        return ""
    return min(good)


def _sync_ladder_latest_to_newest() -> str:
    """把最新非空 dated 天梯同步到 lianban_ladder_latest.csv，返回 YYYY-MM-DD。"""
    import shutil

    dated = list_ladder_dates(limit=5)
    if not dated:
        return _latest_csv_content_asof()
    d8 = dated[-1]
    src = str(Path(LIANBAN_DIR) / f"lianban_ladder_{d8}.csv")
    dst = str(Path(LIANBAN_DIR) / "lianban_ladder_latest.csv")
    if not Path(src).is_file():
        return _ymd(d8)
    try:
        shutil.copy2(src, dst)
    except Exception:
        logger.exception("sync ladder latest failed")
    return _ymd(d8)


def _ensure_em_ladder_for_calendar(
    today: str | None = None,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """TDX 日线落后日历日时，用东财涨停池补当日天梯并写 latest。"""
    today_ymd = (today or _today_local_ymd())[:10]
    today_d8 = today_ymd.replace("-", "")[:8]
    if datetime.strptime(today_ymd, "%Y-%m-%d").weekday() >= 5:
        return {
            "ok": True,
            "skipped": True,
            "reason": "weekend",
            "trade_date": today_ymd,
        }
    path = str(Path(LIANBAN_DIR) / f"lianban_ladder_{today_d8}.csv")
    if not force and _ladder_csv_nonempty(path):
        synced = _sync_ladder_latest_to_newest()
        return {
            "ok": True,
            "skipped": True,
            "reason": "em_or_dated_ready",
            "trade_date": today_ymd,
            "synced_latest": synced,
        }
    try:
        from scripts.em_zt_ladder import _write_one
    except Exception as e:
        return {"ok": False, "skipped": False, "error": str(e), "trade_date": today_ymd}
    try:
        out = _write_one(LIANBAN_DIR, today_d8, latest=True)
    except Exception as e:
        logger.exception("em zt ladder fill for calendar day failed")
        return {"ok": False, "skipped": False, "error": str(e), "trade_date": today_ymd}
    synced = _sync_ladder_latest_to_newest()
    try:
        invalidate_cache()
    except Exception:
        logger.exception("invalidate after em ladder fill failed")
    return {
        "ok": bool(out.get("ok")),
        "skipped": False,
        "force": bool(force),
        "trade_date": out.get("date") or today_ymd,
        "zt_n": out.get("zt_n"),
        "max_lbts": out.get("max_lbts"),
        "synced_latest": synced,
        "error": out.get("error"),
        "source": "em_zt_pool",
        "message": (
            f"东财涨停池补天梯 {out.get('date') or today_ymd}"
            f" · {out.get('zt_n') or 0} 只"
            if out.get("ok")
            else f"东财补天梯失败：{out.get('error') or 'empty'}"
        ),
    }


def _ladder_command(script, tdx, out_dir, run_mode, date):
    import sys

    cmd = [sys.executable, "-u", script, "--tdx", tdx, "--out", out_dir, "--mode", run_mode]
    d8 = str(date or "").replace("-", "")[:8]
    if len(d8) == 8 and d8.isdigit():
        cmd.extend(["--date", d8])
    return cmd


def _run_ladder_command(cmd):
    import subprocess

    started = _now_iso()
    started_at = time.time()
    result = subprocess.run(
        cmd,
        cwd=_HOME_DIR,
        capture_output=True,
        text=True,
        timeout=max(60, int(_LIANBAN_REFRESH_TIMEOUT or 180)),
        encoding="utf-8",
        errors="replace",
    )
    return result, int((time.time() - started_at) * 1000), started


def _ladder_refresh_message(result, force, trade_date, theme_ensure, concept_built):
    if result.returncode != 0:
        return "天梯脚本执行失败，请查看 stderr_tail"
    message = (
        f"{'强制更新天梯' if force else '今日首次更新天梯'}"
        f" · 基准日 {trade_date or '—'}"
    )
    if theme_ensure and not theme_ensure.get("skipped"):
        filled = theme_ensure.get("theme_filled")
        total = theme_ensure.get("ladder_rows")
        if filled is not None and total is not None:
            message += f" · 题材标签 {filled}/{total}"
    if concept_built:
        message += f" · 板块天梯 {concept_built} 条"
    return message


def _record_ladder_refresh_state(out, trade_date, elapsed_ms, run_mode, today, done_day):
    _LIANBAN_REFRESH_STATE["ts"] = time.time()
    _LIANBAN_REFRESH_STATE["last"] = {
        "ok": out["ok"],
        "trade_date": trade_date,
        "elapsed_ms": elapsed_ms,
        "finished_at": out["finished_at"],
        "mode": run_mode,
        "refresh_day": today if out["ok"] else done_day,
    }


def _post_ladder_success(result, *, force, today):
    global _FLOAT_MV_CACHE
    em_fill: dict[str, Any] = {}
    if result.returncode == 0:
        try:
            invalidate_cache()
        except Exception:
            logger.exception("invalidate theme cache after lianban refresh failed")
        _FLOAT_MV_CACHE = None
        # TDX 日线可能仍停在昨收；强制/过期时用东财涨停池补日历日
        tdx_asof = ""
        with contextlib.suppress(Exception):
            tdx_asof = _ymd(_resolve_ladder_date(None))
        if force or _ladder_stale(today, tdx_asof):
            em_fill = _ensure_em_ladder_for_calendar(today, force=bool(force))
        _sync_ladder_latest_to_newest()
        _write_lianban_refresh_day(today)
    return em_fill


def _post_refresh_trade_date():
    trade_date = None
    try:
        trade_date = _ymd(_resolve_ladder_date(None))
        # 再对齐一次 latest，避免 dated 已新、latest 仍旧
        synced = _sync_ladder_latest_to_newest()
        if synced and (not trade_date or synced.replace("-", "") > str(trade_date).replace("-", "")[:8]):
            trade_date = synced
    except Exception:
        logger.exception("resolve ladder date after refresh failed")
    return trade_date


def _concept_refresh(result, *, trade_date, out_dir, force):
    concept_built = 0
    theme_ensure: dict[str, Any] = {}
    if result.returncode == 0 and trade_date:
        d8_trade = str(trade_date).replace("-", "")[:8]
        try:
            theme_ensure = ensure_ladder_theme_labels(d8_trade, force=bool(force))
            concept_built = int(theme_ensure.get("concept_built") or 0)
        except Exception:
            logger.exception("ensure ladder theme labels after refresh failed")
            theme_ensure = {"ok": False, "error": "ensure_failed"}
        if concept_built <= 0:
            try:
                concept_path = str(Path(out_dir) / f"concept_ladder_{d8_trade}.csv")
                if not Path(concept_path).is_file():
                    built = build_concept_ladder_from_stocks(d8_trade, write=True)
                    concept_built = len(built or [])
            except Exception:
                logger.exception("ensure concept ladder after refresh failed")
    return theme_ensure, concept_built


def _ladder_refresh_result(
    result, *, force, run_mode, tdx, out_dir, today, started, elapsed_ms, cmd, done_day
):
    em_fill = _post_ladder_success(result, force=force, today=today)
    trade_date = _post_refresh_trade_date()
    theme_ensure, concept_built = _concept_refresh(
        result, trade_date=trade_date, out_dir=out_dir, force=force,
    )

    out = {
        "ok": result.returncode == 0,
        "skipped": False,
        "force": bool(force),
        "mode": run_mode,
        "tdx": tdx,
        "out_dir": out_dir,
        "refresh_day": today,
        "trade_date": trade_date,
        "concept_built": concept_built,
        "theme_ensure": theme_ensure or None,
        "em_fill": em_fill or None,
        "returncode": result.returncode,
        "elapsed_ms": elapsed_ms,
        "started_at": started,
        "finished_at": _now_iso(),
        "stdout_tail": (result.stdout or "")[-800:],
        "stderr_tail": (result.stderr or "")[-800:],
        "cmd": cmd,
    }
    if result.returncode != 0:
        out["error"] = "tdx_lianban_failed"
    out["message"] = _ladder_refresh_message(
        result, force, trade_date, theme_ensure, concept_built
    )
    if em_fill and em_fill.get("ok") and not em_fill.get("skipped"):
        out["message"] = (out.get("message") or "") + " · " + str(
            em_fill.get("message") or "东财已补当日天梯"
        )
    _record_ladder_refresh_state(out, trade_date, elapsed_ms, run_mode, today, done_day)
    return out


def refresh_lianban_ladder(
    *,
    force: bool = False,
    mode: str = "auto",
    date: str | None = None,
) -> dict[str, Any]:
    """跑 scripts/tdx_lianban.py 写天梯 CSV，供题材雷达刷新前调用。

    - 默认：每个自然日仅第一次真正跑脚本；同日后续跳过
    - 例外：工作日且天梯基准日仍落后于今日日历日 → 视为过期，自动重跑
      （避免早盘 stamp 后收盘仍被跳过、题材雷达与热度基准日脱节）
    - force=True：忽略 stamp，强制重跑（题材雷达「刷新」按钮）
    - 单飞互斥：占用中立即返回 busy
    - stamp 文件落盘，进程重启后同日仍跳过（除非过期）
    """
    import subprocess
    import sys

    today = _today_local_ymd()
    last = _LIANBAN_REFRESH_STATE.get("last") or {}
    done_day = _read_lianban_refresh_day()
    ladder_asof = ""
    try:
        # 用有效基准日（含 latest 内容）判断过期，避免仅 dated 文件名已新却跳过
        ladder_asof = _effective_ladder_asof_ymd() or _ymd(_resolve_ladder_date(None))
    except Exception:
        ladder_asof = str(last.get("trade_date") or "")
    ladder_stale = _ladder_stale(today, ladder_asof)
    if not force and done_day == today and not ladder_stale:
        return {
            "ok": True,
            "skipped": True,
            "reason": "already_refreshed_today",
            "refresh_day": today,
            "trade_date": ladder_asof or last.get("trade_date"),
            "message": f"今日（{today}）天梯已更新过，跳过重跑",
            "last": last or None,
        }
    if not force and done_day == today and ladder_stale:
        force = True
    # 强制刷新：始终重跑；若仅 stamp 跳过会被上面挡住，此处再保证 force 语义
    if force:
        ladder_stale = ladder_stale or _ladder_stale(today, ladder_asof)

    if not _LIANBAN_REFRESH_LOCK.acquire(blocking=False):
        return {
            "ok": False,
            "busy": True,
            "error": "天梯更新进行中，请稍后再试",
            "last": last or None,
        }

    script = str(Path(_HOME_DIR) / "scripts" / "tdx_lianban.py")
    out_dir = LIANBAN_DIR
    tdx = (
        os.environ.get("TDX_PATH", "").strip()
        or os.environ.get("VIBE_TDX_PATH", "").strip()
        or r"D:\tdx"
    )
    run_mode = (mode or "auto").strip().lower()
    if run_mode not in ("auto", "cache", "daily"):
        run_mode = "auto"
    cmd = [
        sys.executable,
        "-u",
        script,
        "--tdx",
        tdx,
        "--out",
        out_dir,
        "--mode",
        run_mode,
    ]
    d8 = str(date or "").replace("-", "")[:8]
    if len(d8) == 8 and d8.isdigit():
        cmd.extend(["--date", d8])

    try:
        if not Path(script).is_file():
            return {
                "ok": False,
                "error": "script_missing",
                "message": f"找不到脚本：{script}",
            }
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        result, elapsed_ms, started = _run_ladder_command(cmd)
        return _ladder_refresh_result(
            result,
            force=force,
            run_mode=run_mode,
            tdx=tdx,
            out_dir=out_dir,
            today=today,
            started=started,
            elapsed_ms=elapsed_ms,
            cmd=cmd,
            done_day=done_day,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "error": "timeout",
            "message": f"天梯更新超时（>{_LIANBAN_REFRESH_TIMEOUT}s）",
            "timeout_sec": _LIANBAN_REFRESH_TIMEOUT,
        }
    except Exception as e:
        logger.exception("refresh_lianban_ladder failed")
        return {"ok": False, "error": "refresh_failed", "message": str(e)}
    finally:
        _LIANBAN_REFRESH_LOCK.release()


def refresh_theme_daily_board(
    *,
    force: bool = False,
    date: str | None = None,
) -> dict[str, Any]:
    """强制重建当日 theme_daily/industry_board（甘特/交接相关行业日榜）。"""
    try:
        d8 = _resolve_ladder_date(date)
    except Exception as e:
        return {"ok": False, "error": "resolve_date_failed", "message": str(e)}
    ymd = _ymd(d8)
    path = industry_board_daily_path(d8)
    if not force and Path(path).is_file():
        cached = load_industry_board(d8) or {}
        if cached.get("items") and not cached.get("missing"):
            return {
                "ok": True,
                "skipped": True,
                "reason": "daily_board_ready",
                "trade_date": ymd,
                "item_n": len(cached.get("items") or []),
                "path": path,
            }
    try:
        board = build_and_save_industry_board(d8, fetch_em=True)
        items = board.get("items") or []
        write_theme_daily_meta(
            d8,
            {
                "ok": bool(items) and not board.get("missing"),
                "artifacts": {"industry_board": industry_board_daily_path(d8)},
                "source": board.get("source"),
                "item_n": len(items),
                "forced": bool(force),
            },
        )
        try:
            invalidate_cache()
        except Exception:
            logger.exception("invalidate after theme_daily refresh failed")
        return {
            "ok": bool(items) and not board.get("missing"),
            "skipped": False,
            "force": bool(force),
            "trade_date": ymd,
            "item_n": len(items),
            "source": board.get("source"),
            "path": industry_board_daily_path(d8),
            "message": f"行业日榜更新 {ymd} · {len(items)} 条",
        }
    except Exception as e:
        logger.exception("refresh_theme_daily_board failed")
        return {"ok": False, "error": "daily_board_failed", "message": str(e)}


def _bundle_trade_date(ladder, *, force, today):
    trade_date = ladder.get("trade_date")
    # 若 TDX 重跑后仍落后日历日，再强制东财补窗（refresh 内部已尝试；此处兜底）
    em_fill = (ladder.get("em_fill") if isinstance(ladder, dict) else None) or {}
    today = _today_local_ymd()
    if force and _ladder_stale(today, str(trade_date or "")):
        em_fill = _ensure_em_ladder_for_calendar(today, force=True)
        if em_fill.get("ok"):
            trade_date = em_fill.get("trade_date") or trade_date
            with contextlib.suppress(Exception):
                trade_date = _sync_ladder_latest_to_newest() or trade_date
            if isinstance(ladder, dict):
                ladder = dict(ladder)
                ladder["em_fill"] = em_fill
                ladder["trade_date"] = trade_date
    return ladder, trade_date, em_fill


def _bundle_theme_ensure(ladder, *, force, trade_date):
    # 天梯若跳过，仍强制把未回填标签与板块天梯补齐
    theme_ensure = ladder.get("theme_ensure") or {}
    if force or not theme_ensure or theme_ensure.get("skipped"):
        try:
            theme_ensure = ensure_ladder_theme_labels(
                str(trade_date or "").replace("-", "")[:8] or None,
                force=True,
            )
        except Exception as e:
            logger.exception("bundle theme ensure failed")
            theme_ensure = {"ok": False, "error": str(e)}
    return theme_ensure


def _bundle_message(trade_date, theme_ensure, fund, daily, em_fill):
    return (
        f"题材雷达全量刷新 · 基准日 {trade_date or '—'}"
        f" · 标签 {theme_ensure.get('theme_filled')}/{theme_ensure.get('ladder_rows')}"
        f" · 资金 {fund.get('fund_snapshot_date') or '—'}"
        f" · 日榜 {daily.get('item_n') if daily.get('item_n') is not None else '—'}"
        + (
            f" · 东财补窗 {em_fill.get('zt_n')}只"
            if em_fill and em_fill.get("ok") and not em_fill.get("skipped")
            else ""
        )
    )


def refresh_theme_radar_bundle(*, force: bool = True) -> dict[str, Any]:
    """题材雷达一键强制刷新：天梯+题材标签+概念资金+行业日榜。

    刷新按钮走此入口，相关题材数据全部重提，避免半新半旧。
    强制时天梯必定重跑（TDX + 必要时东财补当日），并同步 latest。
    """
    started = _now_iso()
    t0 = time.time()
    # 强制刷新：天梯始终 force，避免 stamp 跳过导致基准日停在昨收
    ladder = refresh_lianban_ladder(force=bool(force), mode="auto")
    ladder, trade_date, em_fill = _bundle_trade_date(
        ladder, force=force, today=_today_local_ymd(),
    )
    theme_ensure = _bundle_theme_ensure(
        ladder, force=force, trade_date=trade_date,
    )
    fund = refresh_theme_fund(force=force)
    daily = refresh_theme_daily_board(
        force=force,
        date=str(trade_date or "").replace("-", "")[:8] or None,
    )
    try:
        invalidate_cache()
    except Exception:
        logger.exception("invalidate after theme radar bundle failed")
    ok = bool(ladder.get("ok")) and bool(fund.get("ok")) and bool(
        theme_ensure.get("ok", True)
    )
    return {
        "ok": ok,
        "force": bool(force),
        "trade_date": trade_date,
        "started_at": started,
        "finished_at": _now_iso(),
        "elapsed_ms": int((time.time() - t0) * 1000),
        "ladder": ladder,
        "em_fill": em_fill or None,
        "theme_ensure": theme_ensure,
        "fund": fund,
        "daily_board": daily,
        "message": _bundle_message(trade_date, theme_ensure, fund, daily, em_fill),
    }


def _run_update_sectors(script):
    import subprocess
    import sys

    started = _now_iso()
    started_at = time.time()
    cmd = [sys.executable, "-u", script, "--no-l3"]
    result = subprocess.run(
        cmd,
        cwd=_HOME_DIR,
        capture_output=True,
        text=True,
        timeout=max(60, int(_FUND_REFRESH_TIMEOUT or 180)),
        encoding="utf-8",
        errors="replace",
    )
    elapsed_ms = int((time.time() - started_at) * 1000)
    return result, elapsed_ms, started, cmd


def _fund_refresh_message(result, force, fund_date, item_n, aligned):
    if result.returncode != 0:
        return "概念资金脚本执行失败，请查看 stderr_tail"
    if item_n <= 0:
        return "概念资金脚本已跑完但快照仍为空（涨幅/净流入不可用）"
    return (
        f"{'强制更新' if force else '更新'}概念资金"
        f" · 快照日 {fund_date or '—'}"
        f" · {item_n} 条"
        + (" · 已对齐天梯" if aligned else "")
    )


def _record_fund_refresh_state(out, fund_date, item_n, elapsed_ms, today):
    _FUND_REFRESH_STATE["ts"] = time.time()
    _FUND_REFRESH_STATE["day"] = today if out["ok"] else str(
        _FUND_REFRESH_STATE.get("day") or ""
    )
    _FUND_REFRESH_STATE["last"] = {
        "ok": out["ok"],
        "trade_date": out.get("trade_date"),
        "fund_snapshot_date": fund_date,
        "item_n": item_n,
        "elapsed_ms": elapsed_ms,
        "finished_at": out["finished_at"],
        "refresh_day": _FUND_REFRESH_STATE["day"],
    }


def _fund_refresh_result(result, *, force, ladder_asof, today, started, elapsed_ms, cmd):
    if result.returncode == 0:
        try:
            invalidate_cache()
        except Exception:
            logger.exception("invalidate theme cache after fund refresh failed")
    fund_date = ""
    item_n = 0
    try:
        fund_date, by_name = _load_concept_fund_snapshot(None)
        item_n = len(by_name or {})
        if ladder_asof and _fund_ready_for_ymd(ladder_asof):
            fund_date = ladder_asof
            item_n = len(_load_sector_fund_history().get(ladder_asof) or {})
    except Exception:
        logger.exception("resolve fund snapshot after refresh failed")
    aligned = bool(
        ladder_asof and fund_date and str(fund_date)[:10] == str(ladder_asof)[:10]
    )
    out = {
        "ok": result.returncode == 0 and item_n > 0,
        "skipped": False,
        "force": bool(force),
        "refresh_day": today,
        "trade_date": ladder_asof or fund_date,
        "fund_snapshot_date": fund_date,
        "fund_aligned": aligned,
        "item_n": item_n,
        "returncode": result.returncode,
        "elapsed_ms": elapsed_ms,
        "started_at": started,
        "finished_at": _now_iso(),
        "stdout_tail": (result.stdout or "")[-800:],
        "stderr_tail": (result.stderr or "")[-800:],
        "cmd": cmd,
    }
    if result.returncode != 0:
        out["error"] = "update_sectors_failed"
    elif item_n <= 0:
        out["error"] = "fund_empty"
    out["message"] = _fund_refresh_message(result, force, fund_date, item_n, aligned)
    _record_fund_refresh_state(out, fund_date, item_n, elapsed_ms, today)
    return out


def refresh_theme_fund(*, force: bool = False) -> dict[str, Any]:
    """跑 home/update_sectors.py，刷新题材热度榜依赖的概念涨幅/净流入。

    - 默认：天梯基准日已有非空资金快照则跳过
    - force=True：强制重拉（题材雷达「刷新」按钮）
    - 使用 --no-l3：热度榜只需 L1/L2 行业/概念快照
    """
    import subprocess

    today = _today_local_ymd()
    last = _FUND_REFRESH_STATE.get("last") or {}
    ladder_asof = ""
    try:
        ladder_asof = _ymd(_resolve_ladder_date(None))
    except Exception:
        ladder_asof = str(last.get("trade_date") or "")
    target_ymd = ladder_asof or today
    fund_ready = _fund_ready_for_ymd(target_ymd)
    if not force and fund_ready:
        return {
            "ok": True,
            "skipped": True,
            "reason": "fund_ready",
            "refresh_day": today,
            "trade_date": target_ymd,
            "fund_snapshot_date": target_ymd,
            "message": f"基准日 {target_ymd} 资金快照已就绪，跳过重拉",
            "last": last or None,
        }

    if not _FUND_REFRESH_LOCK.acquire(blocking=False):
        return {
            "ok": False,
            "busy": True,
            "error": "概念资金更新进行中，请稍后再试",
            "last": last or None,
        }

    script = str(Path(_HOME_DIR) / "home" / "update_sectors.py")
    try:
        if not Path(script).is_file():
            return {
                "ok": False,
                "error": "script_missing",
                "message": f"找不到脚本：{script}",
            }
        result, elapsed_ms, started, cmd = _run_update_sectors(script)
        return _fund_refresh_result(
            result,
            force=force,
            ladder_asof=ladder_asof,
            today=today,
            started=started,
            elapsed_ms=elapsed_ms,
            cmd=cmd,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "error": "timeout",
            "message": f"概念资金更新超时（>{_FUND_REFRESH_TIMEOUT}s）",
            "timeout_sec": _FUND_REFRESH_TIMEOUT,
        }
    except Exception as e:
        logger.exception("refresh_theme_fund failed")
        return {"ok": False, "error": "refresh_failed", "message": str(e)}
    finally:
        _FUND_REFRESH_LOCK.release()


def _pipeline_day_climate(ymds, ladder_by_date):
    day_climate_gate = ""
    day_climate_meta: dict[str, Any] = {}
    try:
        from quant.analysis.daily_elite_labels import infer_day_climate_from_stage
        from quant.analysis.theme_rotation import (
            build_rotation_stage,
            daily_items_from_concept_ladder,
        )

        boards: list[dict[str, Any]] = []
        for ymd in ymds:
            d8_i = str(ymd).replace("-", "")[:8]
            concepts = load_concept_ladder(d8_i, fallback_latest=False)
            stocks = ladder_by_date.get(ymd) or []
            if concepts:
                items = daily_items_from_concept_ladder(concepts)
            else:
                from collections import Counter

                from quant.analysis.theme_event_tree import split_theme_labels

                cnt: Counter[str] = Counter()
                max_lb: dict[str, int] = {}
                for stock in stocks:
                    for label in split_theme_labels(
                        stock.get("theme") or stock.get("reason") or ""
                    ):
                        if not label:
                            continue
                        cnt[label] += 1
                        max_lb[label] = max(
                            max_lb.get(label, 0), int(stock.get("lbts") or 0)
                        )
                items = [
                    {"label": key, "zt_count": value, "max_lbts": max_lb.get(key, 0)}
                    for key, value in cnt.most_common()
                ]
            boards.append({"date": ymd, "items": items, "missing": not bool(items)})
        stage = build_rotation_stage(boards, top_k=10)
        day_climate_meta = infer_day_climate_from_stage(stage)
        day_climate_gate = str(day_climate_meta.get("day_climate_gate") or "")
    except Exception:
        logger.exception("pipeline_v2 day climate from handoff failed")
    return day_climate_gate, day_climate_meta


def _attach_pipeline_overlap(payload):
    try:
        from quant.analysis.lianban_pipeline_v2 import (
            build_pipeline_theme_overlap,
            collect_pipeline_overlap_stocks,
        )
        from quant.analysis.tdx_concept_levels import (
            attach_tdx_concepts_to_stocks,
            batch_concepts_for_codes,
        )

        store = _open_store()
        pool = collect_pipeline_overlap_stocks(
            payload.get("yijiner"), payload.get("erjinsan")
        )
        codes = [str(stock.get("code") or "") for stock in pool]
        cmap = batch_concepts_for_codes(store, codes, kinds=("GN", "HY"))
        enriched = attach_tdx_concepts_to_stocks(pool, cmap)
        overlap = build_pipeline_theme_overlap(enriched)
        overlap["tdx_attached"] = bool(cmap)
        overlap["tdx_concept_code_n"] = sum(1 for value in cmap.values() if value)
        overlap["note"] = "主表仅统计通达信中级概念重合；细概念角色见下方折叠表"
        payload["theme_overlap"] = overlap
    except Exception:
        logger.exception("pipeline_v2 TDX concept overlap attach failed")


def get_pipeline_v2(date: str | None = None, *, lookback_days: int = 8) -> dict[str, Any]:
    """连板流水线 V2：四标签 + 一进二/二进三精选（题材雷达页）。"""
    from quant.analysis.lianban_pipeline_v2 import build_pipeline_v2_payload

    d8 = _resolve_ladder_date(date)
    dates8 = list_ladder_dates(limit=max(12, int(lookback_days) + 2))
    if d8 not in dates8:
        # 显式日或 latest 解析日不在文件列表时仍尝试加载
        dates8 = sorted(set(dates8 + [d8]))
    # 取 asof 及之前 lookback 日
    if d8 in dates8:
        idx = dates8.index(d8)
        dates8 = dates8[max(0, idx - int(lookback_days) + 1): idx + 1]
    else:
        dates8 = dates8[-int(lookback_days):]

    ladder_by_date: dict[str, list[dict[str, Any]]] = {}
    ymds: list[str] = []
    for x in dates8:
        rows = load_stock_ladder(x, fallback_latest=False)
        if not rows and x == d8:
            rows = load_stock_ladder(x, fallback_latest=(date is None))
        ymd = _ymd(x)
        # 挂涨停原因题材，便于身份/主线
        _, reasons, _ = load_reasons_for_date(x)
        rows = enrich_ladder_with_reasons(rows, reasons)
        ladder_by_date[ymd] = rows
        ymds.append(ymd)

    if not ymds:
        return {
            "ok": False,
            "error": "无天梯数据",
            "trade_date": _ymd(d8),
            "hint": "请先运行 scripts/tdx_lianban.py 生成 outputs/lianban/lianban_ladder_*.csv",
        }

    day_climate_gate, day_climate_meta = _pipeline_day_climate(ymds, ladder_by_date)

    payload = build_pipeline_v2_payload(
        ladder_by_date,
        ymds,
        asof=_ymd(d8),
        day_climate_gate=day_climate_gate,
        top_n=3,
    )
    _attach_pipeline_overlap(payload)
    payload["as_of"] = _now_iso()
    payload["ladder_dates"] = ymds
    payload["day_climate"] = day_climate_meta
    return payload


def get_event_tree(date: str | None = None, *, min_node_size: int = 1) -> dict[str, Any]:
    """涨停原因 → 题材事件树。"""
    from quant.analysis.theme_event_tree import build_event_tree

    d8 = _resolve_ladder_date(date)
    ymd, reasons, sources_used = load_reasons_for_date(d8)
    stocks = enrich_ladder_with_reasons(
        load_stock_ladder(d8, fallback_latest=(date is None)),
        reasons,
    )
    tree = build_event_tree(
        stocks,
        reasons_by_code=reasons,
        min_node_size=max(1, int(min_node_size or 1)),
    )
    tree.update({
        "as_of": _now_iso(),
        "trade_date": ymd,
        "reason_sources": sources_used,
        "reason_source_mode": ZT_REASON_SOURCE,
    })
    return tree


def _event_tree_ymd(date: str) -> str:
    d = str(date or "").replace("-", "")[:8]
    if len(d) == 8:
        return f"{d[:4]}-{d[4:6]}-{d[6:8]}"
    return str(date or "")[:10]


def _event_tree_code6(raw: Any) -> str:
    digits = "".join(ch for ch in str(raw or "") if ch.isdigit())
    return digits[-6:] if len(digits) >= 6 else ""


def _event_tree_fetch_klines(code: str, start_ymd: str, end_ymd: str, *, prefer_online: bool) -> tuple[list[dict[str, Any]], str]:
    """拉取日线；返回 (bars, source_tag)。prefer_online=True 时腾讯优先。"""
    from datetime import datetime, timedelta

    # 窗口略放宽，避免边界缺 asof
    try:
        start_d = datetime.strptime(_event_tree_ymd(start_ymd).replace("-", ""), "%Y%m%d").date() - timedelta(days=5)
        end_d = datetime.strptime(_event_tree_ymd(end_ymd).replace("-", ""), "%Y%m%d").date() + timedelta(days=1)
        start = start_d.isoformat()
        end = end_d.isoformat()
    except Exception:
        start, end = _event_tree_ymd(start_ymd), _event_tree_ymd(end_ymd)

    def _tdx() -> list[dict[str, Any]]:
        try:
            from quant.data.providers.tdx_local import read_day_bars

            return list(read_day_bars(code, start, end) or [])
        except Exception:
            logger.exception("event_tree verify TDX bars failed for %s", code)
            return []

    def _tencent() -> list[dict[str, Any]]:
        try:
            from deploy import core as _core

            return list(_core.tencent_klines(code, start, end, strict=False) or [])
        except Exception:
            logger.exception("event_tree verify tencent bars failed for %s", code)
            return []

    if prefer_online:
        bars = _tencent()
        if bars:
            return bars, "tencent_kline"
        bars = _tdx()
        if bars:
            return bars, "tdx"
        return [], "none"

    bars = _tdx()
    if bars:
        return bars, "tdx"
    bars = _tencent()
    if bars:
        return bars, "tencent_kline"
    return [], "none"


def _event_tree_quote_fill(
    px: dict[str, float] | None,
    *,
    code: str,
    next_ymd: str,
    quotes_by_code: dict[str, dict[str, Any]],
) -> tuple[dict[str, float] | None, bool]:
    """次日 K 缺失时，用在线实时行情补 next_open / next_close（仅当报价日=次日）。"""
    q = quotes_by_code.get(code) or {}
    if not q:
        return px, False
    q_date = _event_tree_ymd(str(q.get("trade_date") or ""))
    if q_date and q_date != _event_tree_ymd(next_ymd):
        return px, False
    out = dict(px or {})
    filled = False
    open_px = q.get("open")
    close_px = q.get("price")
    try:
        open_f = float(open_px) if open_px not in (None, "", 0, 0.0) else None
    except (TypeError, ValueError):
        open_f = None
    try:
        close_f = float(close_px) if close_px not in (None, "", 0, 0.0) else None
    except (TypeError, ValueError):
        close_f = None
    if out.get("next_open") is None and open_f and open_f > 0:
        out["next_open"] = open_f
        filled = True
    if out.get("next_close") is None and close_f and close_f > 0:
        out["next_close"] = close_f
        filled = True
    # 仅有报价、无 asof 时仍不够评分，但返回便于诊断
    return (out or None), filled


def _make_event_tree_bars_fn(
    *,
    source: str = "online",
    next_ymd: str | None = None,
    codes: list[str] | None = None,
) -> Any:
    """构建验证用 bars_fn：委托 P3 market_bars 全量重写提供器。"""
    from quant.theme.events.market_bars import build_market_bars_provider

    provider = build_market_bars_provider(
        source=source or "online",
        codes=codes or [],
        next_ymd=_event_tree_ymd(next_ymd) if next_ymd else None,
        use_defaults=True,
    )
    return provider.as_bars_fn()


def _event_tree_bars_fn(code: str, asof_ymd: str, next_ymd: str) -> dict[str, float] | None:
    """兼容旧调用：默认在线优先。"""
    return _make_event_tree_bars_fn(source="online")(code, asof_ymd, next_ymd)


def verify_event_tree_next_session(
    date: str | None = None,
    *,
    top_n: int = 12,
    stocks_per_node: int = 8,
    min_node_size: int = 1,
    bars_fn=None,
    source: str = "online",
) -> dict[str, Any]:
    """事件树次日开盘→收盘验证（节点 + 成分股路径）。

    source: online|local|auto — 默认 online（腾讯日线 + 当日实时补齐）。
    """
    from quant.analysis.theme_event_tree_verify import verify_event_tree
    from quant.analysis.theme_verify import next_trade_date

    tree = get_event_tree(date=date, min_node_size=min_node_size)
    if not tree.get("ok"):
        return {
            "ok": False,
            "error": "event_tree_unavailable",
            "message": "事件树不可用",
            "tree": tree,
        }
    asof8 = str(tree.get("trade_date") or "").replace("-", "")[:8]
    available = list_ladder_dates(limit=80)
    nxt = next_trade_date(asof8, available) if asof8 else None
    # 天梯尚未写入次日时，用交易日历推下一交易日（行情侧决定有无 K 线）
    if not nxt and asof8:
        try:
            from datetime import datetime, timedelta

            from quant.data.providers.calendar import is_trading_day

            cursor = datetime.strptime(asof8, "%Y%m%d").date() + timedelta(days=1)
            for _ in range(12):
                iso = cursor.isoformat()
                if is_trading_day(iso):
                    nxt = cursor.strftime("%Y%m%d")
                    break
                cursor += timedelta(days=1)
        except Exception:
            logger.exception("event_tree verify calendar next_date failed")

    used_fn = bars_fn
    data_stats = None
    if used_fn is None:
        codes: list[str] = []
        for node in list(tree.get("nodes") or [])[: max(1, int(top_n or 12))]:
            for s in list(node.get("stocks") or [])[: max(1, int(stocks_per_node or 8))]:
                c6 = _event_tree_code6(s.get("code"))
                if c6:
                    codes.append(c6)
        used_fn = _make_event_tree_bars_fn(
            source=source,
            next_ymd=_event_tree_ymd(nxt) if nxt else None,
            codes=codes,
        )
        data_stats = getattr(used_fn, "_event_tree_stats", None)

    result = verify_event_tree(
        tree,
        next_date=nxt,
        bars_fn=used_fn,
        top_n=top_n,
        stocks_per_node=stocks_per_node,
    )
    result["tree_meta"] = {
        "trade_date": tree.get("trade_date"),
        "node_count": tree.get("node_count"),
        "zt_total": tree.get("zt_total"),
        "reason_hit": tree.get("reason_hit"),
        "degraded": tree.get("degraded"),
    }
    result["data_source"] = {
        "mode": (source or "online"),
        **(data_stats or {}),
    }
    return result


def _ladder_turnover_maps(stocks: list[dict[str, Any]]) -> tuple[dict, dict, dict]:
    """code → turnover_pct / amount_wan / board_type。"""
    turns: dict[str, float] = {}
    amounts: dict[str, float] = {}
    boards: dict[str, str] = {}
    for s in stocks or []:
        code = "".join(ch for ch in str(s.get("code") or "") if ch.isdigit())[-6:]
        if len(code) != 6:
            continue
        if s.get("turnover_pct") is not None:
            turns[code] = float(s["turnover_pct"])
        if s.get("amount_wan") is not None:
            amounts[code] = float(s["amount_wan"] or 0)
        if s.get("board_type"):
            boards[code] = str(s["board_type"])
    return turns, amounts, boards


def _label_turnover_stats(stocks: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """按题材标签聚合均换手 / 成交额 / 换手板只数。"""
    from collections import defaultdict

    from quant.analysis.theme_event_tree import split_theme_labels

    buckets: dict[str, dict[str, list]] = defaultdict(lambda: {"t": [], "a": [], "hsl": 0})
    for s in stocks or []:
        labels = split_theme_labels(s.get("theme") or s.get("reason") or "")
        if not labels:
            continue
        t = s.get("turnover_pct")
        a = s.get("amount_wan")
        hsl = 1 if "换手" in str(s.get("board_type") or "") else 0
        for lab in labels:
            if t is not None:
                buckets[lab]["t"].append(float(t))
            if a is not None:
                buckets[lab]["a"].append(float(a or 0))
            buckets[lab]["hsl"] += hsl
    out: dict[str, dict[str, float]] = {}
    for lab, b in buckets.items():
        out[lab] = {
            "avg_turnover": round(sum(b["t"]) / len(b["t"]), 4) if b["t"] else 0.0,
            "sum_amount_wan": round(sum(b["a"]), 2) if b["a"] else 0.0,
            "hsl_board_n": int(b["hsl"]),
        }
    return out


# 日数据契约根目录：outputs/theme_daily/YYYYMMDD/*.json
# 读端（API/页面）只 load；写端仅日批 scripts/build_theme_daily.py
THEME_DAILY_DIR = os.environ.get(
    "VIBE_THEME_DAILY_DIR",
    str(Path(_HOME_DIR) / "outputs" / "theme_daily"),
)
# 旧扁平缓存（兼容只读回退；新写入仍双写一份）
INDUSTRY_BOARD_DIR = os.environ.get(
    "VIBE_INDUSTRY_BOARD_DIR",
    str(Path(_HOME_DIR) / "outputs" / "theme_path_vote" / "industry_boards"),
)


def theme_daily_day_dir(d8: str) -> str:
    d8 = str(d8).replace("-", "")[:8]
    return str(Path(THEME_DAILY_DIR) / d8)


def industry_board_daily_path(d8: str) -> str:
    """契约路径：theme_daily/YYYYMMDD/industry_board.json"""
    return str(Path(theme_daily_day_dir(d8)) / "industry_board.json")


def industry_board_cache_path(d8: str) -> str:
    """兼容旧路径；存在性检查优先认契约文件。"""
    d8 = str(d8).replace("-", "")[:8]
    daily = industry_board_daily_path(d8)
    if Path(daily).is_file():
        return daily
    return str(Path(INDUSTRY_BOARD_DIR) / f"industry_board_{d8}.json")


def industry_board_legacy_path(d8: str) -> str:
    d8 = str(d8).replace("-", "")[:8]
    return str(Path(INDUSTRY_BOARD_DIR) / f"industry_board_{d8}.json")


def save_industry_board(d8: str, board: dict[str, Any]) -> str:
    """写入日契约目录，并双写旧扁平缓存（迁移期兼容）。"""
    d8 = str(d8).replace("-", "")[:8]
    payload = dict(board or {})
    payload["date"] = payload.get("date") or _ymd(d8)
    payload["item_n"] = len(payload.get("items") or [])
    daily = industry_board_daily_path(d8)
    daily_path = Path(daily)
    daily_path.parent.mkdir(parents=True, exist_ok=True)
    with daily_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    legacy = industry_board_legacy_path(d8)
    try:
        legacy_path = Path(legacy)
        legacy_path.parent.mkdir(parents=True, exist_ok=True)
        with legacy_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    except Exception:
        logger.exception("legacy industry board write failed %s", d8)
    return daily


def load_industry_board(d8: str) -> dict[str, Any] | None:
    """只读：契约路径优先，其次旧扁平缓存。不触发网络/重建。"""
    d8 = str(d8).replace("-", "")[:8]
    for path in (industry_board_daily_path(d8), industry_board_legacy_path(d8)):
        if not Path(path).is_file():
            continue
        try:
            with Path(path).open(encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict) and raw.get("items") is not None:
                return raw
        except Exception:
            logger.exception("load industry board failed %s", path)
    return None


def write_theme_daily_meta(d8: str, meta: dict[str, Any]) -> str:
    d8 = str(d8).replace("-", "")[:8]
    path = str(Path(theme_daily_day_dir(d8)) / "meta.json")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(meta or {})
    payload["date"] = _ymd(d8)
    payload["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with target.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def build_and_save_industry_board(
    d8: str,
    *,
    code_ind: dict[str, str] | None = None,
    fetch_em: bool = True,
) -> dict[str, Any]:
    """日批写端：本地 hybk →（可选）东财池 → 成分映射 → 落盘契约。

    仅供 scripts/build_theme_daily / backfill 调用；API 读路径禁止调用。
    """
    d8 = str(d8).replace("-", "")[:8]
    board = build_industry_board_from_local(d8)
    if (board.get("missing") or int(board.get("item_n") or 0) < 3) and fetch_em:
        try:
            from scripts.em_zt_ladder import fetch_zt_pool, pool_to_rows

            pool = fetch_zt_pool(d8)
            board = build_industry_board_from_em_pool(pool, d8)
            if pool:
                ladder, reasons = pool_to_rows(pool, d8)
                write_industry_zt_sidecar(d8, ladder, reasons)
        except Exception:
            logger.exception("fetch em hybk failed %s", d8)
    if board.get("missing") or not (board.get("items") or []):
        board = build_industry_board_from_code_map(d8, code_ind)
    save_industry_board(d8, board)
    return board


def build_industry_board_from_em_pool(
    pool: list[dict[str, Any]], d8: str
) -> dict[str, Any]:
    """东财涨停池 hybk → 行业日榜（涨停家数排序）。"""
    from collections import defaultdict

    ymd = _ymd(str(d8).replace("-", "")[:8])
    buckets: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"zt_count": 0, "max_lbts": 0, "stocks": [], "sum_amount_wan": 0.0}
    )
    for it in pool or []:
        hy = str(it.get("hybk") or "").strip()
        if not hy:
            continue
        code = str(it.get("c") or "").zfill(6)[-6:]
        if not code.isdigit():
            continue
        name = str(it.get("n") or "").strip()
        try:
            lbts = int(it.get("lbc") or 1)
        except (TypeError, ValueError):
            lbts = 1
        amount = float(it.get("amount") or 0)
        amount_wan = round(amount / 1e4, 2) if amount else 0.0
        b = buckets[hy]
        b["zt_count"] += 1
        b["max_lbts"] = max(int(b["max_lbts"] or 0), lbts)
        b["sum_amount_wan"] = float(b["sum_amount_wan"] or 0) + amount_wan
        b["stocks"].append({
            "code": code,
            "name": name,
            "lbts": lbts,
            "theme": hy,
            "reason": hy,
            "source": "em_hybk",
        })
    items = []
    for lab, b in buckets.items():
        items.append({
            "label": lab,
            "zt_count": int(b["zt_count"]),
            "max_lbts": int(b["max_lbts"]),
            "sum_amount_wan": float(b["sum_amount_wan"] or 0),
            "avg_turnover": 0.0,
            "stocks": list(b["stocks"]),
            "source": "em_hybk",
        })
    items.sort(
        key=lambda x: (
            -int(x.get("zt_count") or 0),
            -float(x.get("sum_amount_wan") or 0),
            -int(x.get("max_lbts") or 0),
            x.get("label") or "",
        )
    )
    return {
        "date": ymd,
        "items": items,
        "missing": not items,
        "source": "em_hybk",
        "item_n": len(items),
    }


def build_industry_board_from_local(d8: str) -> dict[str, Any]:
    """本地天梯/原因里已是 em_zt_pool 行业标签时，聚合为行业日榜。"""
    from collections import defaultdict

    d8 = str(d8).replace("-", "")[:8]
    ymd = _ymd(d8)
    _, reasons, _ = load_reasons_for_date(d8)
    stocks = enrich_ladder_with_reasons(
        load_stock_ladder(d8, fallback_latest=False), reasons
    )
    buckets: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"zt_count": 0, "max_lbts": 0, "stocks": [], "sum_amount_wan": 0.0}
    )
    for s in stocks:
        src = str(s.get("reason_source") or s.get("source") or "")
        lab = str(s.get("theme") or s.get("reason") or "").strip()
        # 仅单标签行业（无 + 拼接）
        if "em_zt" not in src and "em_hybk" not in src:
            continue
        if not lab or "+" in lab or "｜" in lab or "|" in lab:
            continue
        code = "".join(ch for ch in str(s.get("code") or "") if ch.isdigit())[-6:]
        if len(code) != 6:
            continue
        try:
            lbts = int(s.get("lbts") or 1)
        except (TypeError, ValueError):
            lbts = 1
        try:
            amount_wan = float(s.get("amount_wan") or 0)
        except (TypeError, ValueError):
            amount_wan = 0.0
        b = buckets[lab]
        b["zt_count"] += 1
        b["max_lbts"] = max(int(b["max_lbts"] or 0), lbts)
        b["sum_amount_wan"] = float(b["sum_amount_wan"] or 0) + amount_wan
        b["stocks"].append({
            "code": code,
            "name": str(s.get("name") or ""),
            "lbts": lbts,
            "theme": lab,
            "reason": lab,
            "source": "em_hybk_local",
        })
    if not buckets:
        return {"date": ymd, "items": [], "missing": True, "source": "empty", "item_n": 0}
    items = []
    for lab, b in buckets.items():
        items.append({
            "label": lab,
            "zt_count": int(b["zt_count"]),
            "max_lbts": int(b["max_lbts"]),
            "sum_amount_wan": float(b["sum_amount_wan"] or 0),
            "avg_turnover": 0.0,
            "stocks": list(b["stocks"]),
            "source": "em_hybk_local",
        })
    items.sort(
        key=lambda x: (
            -int(x.get("zt_count") or 0),
            -float(x.get("sum_amount_wan") or 0),
            -int(x.get("max_lbts") or 0),
            x.get("label") or "",
        )
    )
    return {
        "date": ymd,
        "items": items,
        "missing": False,
        "source": "em_hybk_local",
        "item_n": len(items),
    }


def write_industry_zt_sidecar(
    d8: str, ladder: list[dict[str, Any]], reasons: list[dict[str, Any]]
) -> None:
    """把 EM 行业涨停池旁路落盘（不覆盖主天梯，便于复核）。"""
    d8 = str(d8).replace("-", "")[:8]
    out_dir = str(Path(LIANBAN_DIR) / "em_hybk")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    ladder_path = str(Path(out_dir) / f"lianban_ladder_{d8}.csv")
    reason_path = str(Path(out_dir) / f"zt_reason_{d8}.csv")
    fields = [
        "date", "lbts", "code", "name", "market", "board", "limit_pct",
        "close", "prev_close", "pct_chg", "limit_price", "board_type",
        "amount_wan", "float_mv_yi", "streak_chg_pct", "fde",
        "first_zt_time", "last_zt_time", "break_count", "theme", "source",
    ]
    reason_fields = ["date", "code", "reason", "theme", "source"]
    with Path(ladder_path).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in ladder:
            w.writerow({k: r.get(k, "") for k in fields})
    with Path(reason_path).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=reason_fields, extrasaction="ignore")
        w.writeheader()
        for r in reasons:
            w.writerow({k: r.get(k, "") for k in reason_fields})


def build_hybk_code_industry_map(
    dates8: list[str] | None = None,
) -> dict[str, str]:
    """累积 code→行业（优先较新日；来自 industry_board / em_hybk sidecar）。"""
    code_ind: dict[str, str] = {}
    if dates8 is None:
        found: set[str] = set()
        daily_root = Path(THEME_DAILY_DIR)
        if daily_root.is_dir():
            for path in daily_root.iterdir():
                name = path.name
                if (len(name) == 8 and name.isdigit()
                        and Path(industry_board_daily_path(name)).is_file()):
                    found.add(name)
        legacy_root = Path(INDUSTRY_BOARD_DIR)
        if legacy_root.is_dir():
            for path in legacy_root.iterdir():
                f = path.name
                if f.startswith("industry_board_") and f.endswith(".json"):
                    found.add(f[len("industry_board_") : -5])
        dates8 = sorted(found)
    for d8 in dates8:
        d8 = str(d8).replace("-", "")[:8]
        board = load_industry_board(d8) or {}
        # 跳过纯映射板，避免自引用固化
        if str(board.get("source") or "") == "em_hybk_mapped":
            continue
        for it in board.get("items") or []:
            lab = str(it.get("label") or "").strip()
            for s in it.get("stocks") or []:
                code = "".join(ch for ch in str(s.get("code") or "") if ch.isdigit())[-6:]
                if len(code) == 6 and lab:
                    code_ind[code] = lab
        side = str(Path(LIANBAN_DIR) / "em_hybk" / f"lianban_ladder_{d8}.csv")
        if Path(side).is_file():
            try:
                with Path(side).open(encoding="utf-8-sig", newline="") as f:
                    for row in csv.DictReader(f):
                        code = "".join(
                            ch for ch in str(row.get("code") or "") if ch.isdigit()
                        )[-6:]
                        lab = str(row.get("theme") or "").strip()
                        if len(code) == 6 and lab and "+" not in lab:
                            code_ind[code] = lab
            except Exception:
                logger.exception("read hybk sidecar failed %s", d8)
    return code_ind


def build_industry_board_from_code_map(
    d8: str, code_ind: dict[str, str] | None = None
) -> dict[str, Any]:
    """天梯涨停股 × 累计 hybk 成分映射 → 行业日榜（东财池空窗降级）。"""
    from collections import defaultdict

    d8 = str(d8).replace("-", "")[:8]
    ymd = _ymd(d8)
    mapping = code_ind if code_ind is not None else build_hybk_code_industry_map()
    if not mapping:
        return {
            "date": ymd, "items": [], "missing": True,
            "source": "em_hybk_mapped", "item_n": 0, "map_miss": 0, "ladder_n": 0,
        }
    _, reasons, _ = load_reasons_for_date(d8)
    stocks = enrich_ladder_with_reasons(
        load_stock_ladder(d8, fallback_latest=False), reasons
    )
    buckets: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"zt_count": 0, "max_lbts": 0, "stocks": [], "sum_amount_wan": 0.0}
    )
    miss = 0
    for s in stocks:
        code = "".join(ch for ch in str(s.get("code") or "") if ch.isdigit())[-6:]
        lab = mapping.get(code)
        if not lab:
            miss += 1
            continue
        try:
            lbts = int(s.get("lbts") or 1)
        except (TypeError, ValueError):
            lbts = 1
        try:
            amount_wan = float(s.get("amount_wan") or 0)
        except (TypeError, ValueError):
            amount_wan = 0.0
        b = buckets[lab]
        b["zt_count"] += 1
        b["max_lbts"] = max(int(b["max_lbts"] or 0), lbts)
        b["sum_amount_wan"] = float(b["sum_amount_wan"] or 0) + amount_wan
        b["stocks"].append({
            "code": code,
            "name": str(s.get("name") or ""),
            "lbts": lbts,
            "theme": lab,
            "reason": lab,
            "source": "em_hybk_mapped",
        })
    items = []
    for lab, b in buckets.items():
        items.append({
            "label": lab,
            "zt_count": int(b["zt_count"]),
            "max_lbts": int(b["max_lbts"]),
            "sum_amount_wan": float(b["sum_amount_wan"] or 0),
            "avg_turnover": 0.0,
            "stocks": list(b["stocks"]),
            "source": "em_hybk_mapped",
        })
    items.sort(
        key=lambda x: (
            -int(x.get("zt_count") or 0),
            -float(x.get("sum_amount_wan") or 0),
            -int(x.get("max_lbts") or 0),
            x.get("label") or "",
        )
    )
    return {
        "date": ymd,
        "items": items,
        "missing": not items,
        "source": "em_hybk_mapped",
        "item_n": len(items),
        "map_miss": miss,
        "ladder_n": len(stocks),
    }


def _daily_industry_board_for_date(d8: str) -> dict[str, Any]:
    """单日行业题材榜（只读契约）。缺文件则 missing，不在请求路径回补。"""
    cached = load_industry_board(d8)
    if cached and not cached.get("missing") and (cached.get("items") or []):
        return cached
    return {
        "date": _ymd(str(d8).replace("-", "")[:8]),
        "items": [],
        "missing": True,
        "source": "missing",
        "item_n": 0,
        "hint": "run scripts/build_theme_daily.py --date " + str(d8).replace("-", "")[:8],
    }


def _daily_board_for_date(d8: str) -> dict[str, Any]:
    """单日题材榜：优先事件树；无节点则降级板块天梯。含换手辅助排序。"""
    from quant.analysis.theme_alias import normalize_daily_items
    from quant.analysis.theme_rotation import (
        daily_items_from_concept_ladder,
        daily_items_from_event_nodes,
        enrich_daily_items_turnover,
    )

    ymd = _ymd(d8)
    if not ladder_file_exists(d8):
        return {"date": ymd, "items": [], "missing": True, "source": "missing"}

    _, reasons, _ = load_reasons_for_date(d8)
    stocks = enrich_ladder_with_reasons(
        load_stock_ladder(d8, fallback_latest=False), reasons
    )
    turns, amounts, boards = _ladder_turnover_maps(stocks)
    label_stats = _label_turnover_stats(stocks)

    tree = get_event_tree(d8)
    items = daily_items_from_event_nodes(
        tree.get("nodes") or [],
        turnover_by_code=turns,
        amount_by_code=amounts,
        board_type_by_code=boards,
    )
    source = "event_tree"
    if not items:
        concepts = load_concept_ladder(d8, fallback_latest=False)
        if concepts:
            items = enrich_daily_items_turnover(
                daily_items_from_concept_ladder(concepts), label_stats
            )
            source = "ladder_fallback"
        if not items:
            # 再用天梯 theme 字段计数
            from collections import Counter

            from quant.analysis.theme_event_tree import split_theme_labels

            cnt: Counter[str] = Counter()
            max_lb: dict[str, int] = {}
            stocks_by_lab: dict[str, list] = {}
            for s in stocks:
                labels = split_theme_labels(s.get("theme") or s.get("reason") or "")
                for lab in labels:
                    cnt[lab] += 1
                    max_lb[lab] = max(max_lb.get(lab, 0), int(s.get("lbts") or 0))
                    stocks_by_lab.setdefault(lab, []).append(s)
            items = enrich_daily_items_turnover(
                [
                    {
                        "label": k,
                        "zt_count": v,
                        "max_lbts": max_lb.get(k, 0),
                        "stocks": stocks_by_lab.get(k) or [],
                        "source": "ladder_fallback",
                    }
                    for k, v in cnt.most_common()
                ],
                label_stats,
            )
            source = "ladder_fallback" if items else "empty"
        if not items:
            # 最后兜底：TDX 涨停×概念重合（与热度榜同源），避免日切交接停在旧日
            overlap_items = _daily_items_from_tdx_overlap(d8, stocks)
            if overlap_items:
                items = enrich_daily_items_turnover(overlap_items, label_stats)
                source = "tdx_overlap"
    else:
        items = enrich_daily_items_turnover(items, label_stats)
    items = normalize_daily_items(items, attach_theme_id=True)
    for it in items:
        it.setdefault("source", source)
    return {"date": ymd, "items": items, "missing": False, "source": source}


def _load_tdx_overlap_rows(d8: str) -> list[dict[str, Any]]:
    ymd = _ymd(d8)
    store = _open_store()
    if store is None:
        return []
    try:
        from quant.data.tdx_concept_store import ConceptSnapshotNotFound

        try:
            return store.zt_concept_overlap(
                ymd,
                kind="GN",
                min_members=5,
                max_members=800,
                membership_mode="point_in_time",
            )
        except ConceptSnapshotNotFound:
            return []
    except Exception:
        logger.exception("tdx overlap daily board failed %s", d8)
        return []
    finally:
        with contextlib.suppress(Exception):
            store.close()


def _overlap_item(ov, lb_by_code):
    name = str(ov.get("name") or "").strip()
    if not name:
        return None
    zt_n = int(ov.get("overlap_count") or 0)
    if zt_n <= 0:
        return None
    max_lb = int(ov.get("max_lbts") or ov.get("height") or 0)
    if max_lb <= 0:
        max_lb = max(lb_by_code.values()) if lb_by_code else 0
    return {
        "label": name,
        "zt_count": zt_n,
        "max_lbts": max_lb,
        "member_count": int(ov.get("member_count") or 0),
        "overlap_ratio": float(ov.get("overlap_ratio") or 0),
        "source": "tdx_overlap",
    }


def _daily_items_from_tdx_overlap(
    d8: str,
    stocks: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """用 TdxConceptStore.zt_concept_overlap 构造日榜 items（交接空窗兜底）。"""
    rows = _load_tdx_overlap_rows(d8)

    # 用个股天梯补 max_lbts（重合行未必带高度）
    lb_by_code: dict[str, int] = {}
    for s in stocks or []:
        code = _norm_code(s.get("code") or "")
        if code:
            lb_by_code[code] = max(lb_by_code.get(code, 0), int(s.get("lbts") or 0))

    items: list[dict[str, Any]] = []
    for ov in rows or []:
        item = _overlap_item(ov, lb_by_code)
        if item is not None:
            items.append(item)
    items.sort(
        key=lambda x: (-int(x.get("zt_count") or 0), -int(x.get("max_lbts") or 0))
    )
    return items


def _rotation_window_dates(
    date: str | None,
    n: int,
    *,
    calendar_days: int | None = None,
) -> tuple[str, list[str]]:
    """asof + 近窗有天梯的交易日（旧→新）。

    - 默认：近 n 个**交易日**
    - calendar_days：asof 起回溯若干**自然日**内的交易日（自动跳过非交易日）
    """
    asof8 = _resolve_ladder_date(date)
    available = list_ladder_dates(limit=max(120, int(n or 30) + 40))
    prior = [d for d in available if d <= asof8]
    cal = int(calendar_days) if calendar_days is not None else 0
    if cal > 0:
        from datetime import datetime as _dt
        from datetime import timedelta as _td

        asof_dt = _dt.strptime(asof8, "%Y%m%d")
        start8 = (asof_dt - _td(days=cal)).strftime("%Y%m%d")
        window8 = [d for d in prior if d >= start8]
        if asof8 not in window8:
            window8 = list(window8) + [asof8]
        return asof8, window8
    if asof8 not in prior:
        window8 = (prior[-(n - 1):] if prior else []) + [asof8]
    else:
        idx = prior.index(asof8)
        start = max(0, idx + 1 - n)
        window8 = prior[start: idx + 1]
    return asof8, window8


def get_theme_rotation(
    date: str | None = None,
    *,
    n: int = 5,
    top_n_track: int = 30,
) -> dict[str, Any]:
    """近 N 日题材轮动（连续/回流/退潮/新晋）。"""
    from quant.analysis.theme_rotation import build_rotation

    n = max(2, min(40, int(n or 5)))
    top_n_track = max(5, min(50, int(top_n_track or 30)))
    asof8, window8 = _rotation_window_dates(date, n)

    # 若不足 n 天，仍返回已有天数并 degraded
    daily_boards = [_daily_board_for_date(d) for d in window8]
    rot = build_rotation(daily_boards, top_n_track=top_n_track)
    if int(rot.get("n") or 0) < n:
        rot["degraded"] = True
    rot.update({
        "as_of": _now_iso(),
        "trade_date": _ymd(asof8),
        "requested_n": n,
        "board_sources": [b.get("source") for b in daily_boards],
    })
    return rot


def _stocks_for_theme_on_board(
    daily_board: dict[str, Any],
    label: str,
) -> tuple[list[dict[str, Any]], str]:
    """从日榜 item.stocks 取成分；返回 (stocks, item_source)。"""
    from quant.analysis.theme_alias import normalize_theme_label

    key = normalize_theme_label(label)
    for it in daily_board.get("items") or []:
        lab = normalize_theme_label(str(it.get("label") or ""))
        raw = str(it.get("label") or "")
        if lab in (key, label) or raw == label:
            src = str(it.get("source") or daily_board.get("source") or "event_tree")
            return list(it.get("stocks") or []), src
    return [], str(daily_board.get("source") or "event_tree")


def _stocks_for_theme_hist(
    label: str,
    *,
    asof_board: dict[str, Any],
    daily_boards: list[dict[str, Any]] | None = None,
    present_hist: list[bool] | None = None,
) -> tuple[list[dict[str, Any]], str, str | None]:
    """优先 asof 成分；离榜则回退到最近上榜日成分。

    返回 (stocks, board_source, structure_asof_date)。
    """
    stocks, src = _stocks_for_theme_on_board(asof_board, label)
    if stocks:
        return stocks, src, str(asof_board.get("date") or "")[:10] or None
    boards = list(daily_boards or [])
    present = list(present_hist or [])
    # 从新到旧找最近有成分的一天
    for i in range(len(boards) - 1, -1, -1):
        if present and i < len(present) and not present[i]:
            continue
        st, ssrc = _stocks_for_theme_on_board(boards[i], label)
        if st:
            return st, ssrc, str(boards[i].get("date") or "")[:10] or None
    return [], src, None


def _enrich_persistence_structure(
    themes: list[dict[str, Any]],
    *,
    asof_board: dict[str, Any],
    market: dict[str, Any],
    daily_boards: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    from quant.analysis.theme_structure import enrich_theme_row

    out = []
    for t in themes:
        stocks, src, struct_date = _stocks_for_theme_hist(
            str(t.get("label") or ""),
            asof_board=asof_board,
            daily_boards=daily_boards,
            present_hist=list(t.get("present_hist") or []),
        )
        row = enrich_theme_row(t, stocks=stocks, market=market)
        row["board_source"] = src
        row["wide_concept"] = src == "ladder_fallback"
        row["structure_asof"] = struct_date
        out.append(row)
    return out


def _build_mainline_card(
    *,
    active_leader: dict[str, Any] | None,
    strongest: dict[str, Any] | None,
    themes: list[dict[str, Any]],
    market: dict[str, Any],
    trade_ymd: str,
    fund_meta: dict[str, Any],
) -> dict[str, Any]:
    """今日主线卡：当前连续王 + 窗口最长亚军 + 生命周期/龙头。"""
    primary = active_leader or strongest
    runner = None
    if strongest and primary and strongest.get("label") != primary.get("label"):
        runner = strongest
    elif themes:
        for t in themes:
            if primary and t.get("label") == primary.get("label"):
                continue
            runner = t
            break
    struct = (primary or {}).get("structure") or {}
    leader = struct.get("leader")
    return {
        "trade_date": trade_ymd,
        "primary": primary,
        "runner_up": runner,
        "lifecycle": (primary or {}).get("lifecycle"),
        "lifecycle_zh": (primary or {}).get("lifecycle_zh"),
        "leader": leader,
        "universe_tradeable": list(struct.get("universe_tradeable") or []),
        "board_source": (primary or {}).get("board_source"),
        "wide_concept": bool((primary or {}).get("wide_concept")),
        "turnover_role": (primary or {}).get("turnover_role"),
        "turnover_role_zh": (primary or {}).get("turnover_role_zh"),
        "market": market,
        "fund": {
            "fund_date": fund_meta.get("fund_date"),
            "fund_soft_fresh": fund_meta.get("fund_soft_fresh"),
            "fund_stale": fund_meta.get("fund_stale"),
            "fund_note": fund_meta.get("fund_note"),
        },
    }


def get_theme_persistence(
    date: str | None = None,
    *,
    n: int = 30,
    top_n: int = 30,
    calendar_days: int | None = None,
) -> dict[str, Any]:
    """每日 TopN 连续上榜 → 持续度主线（按 streak / max_streak）。

    附加验证：概念资金净流入 + 超大单/大单（东财本地快照；过期则只展示不排序）。
    附加：lifecycle / 龙头结构 / 今日主线卡 / 市场情绪简报。
    附加：近窗每日资金序列 net_inflow_hist / large_force_hist。

    calendar_days: 若给定，按 asof 回溯自然日取交易日窗（跳过非交易日）；
    否则仍按近 n 个交易日。
    """
    from quant.analysis.theme_rotation import (
        build_asof_theme_rank_matrix,
        build_persistence,
    )
    from quant.analysis.theme_structure import market_mood_brief

    # 回测多窗需盖住约一季（9月→今 ~70 交易日）；UI 默认仍传 30
    n = max(5, min(80, int(n or 30)))
    top_n = max(5, min(50, int(top_n or 30)))
    cal = int(calendar_days) if calendar_days is not None else None
    if cal is not None:
        cal = max(5, min(150, cal))
    asof_pref = _prefer_ladder_asof_with_fund(date)
    asof8, window8 = _rotation_window_dates(asof_pref, n, calendar_days=cal)
    daily_boards = [_daily_board_for_date(d) for d in window8]
    # 甘特：优先东财 hybk 行业日榜（与 11-24 Top30 口径一致），覆盖窗内全市场名次
    industry_boards = [_daily_industry_board_for_date(d) for d in window8]
    industry_ok = sum(
        1 for b in industry_boards
        if not b.get("missing") and (b.get("items") or [])
    )
    asof_boards = (
        industry_boards
        if industry_ok >= max(3, len(window8) // 3)
        else daily_boards
    )
    asof_top_themes = build_asof_theme_rank_matrix(asof_boards, top_n=top_n)
    out = build_persistence(daily_boards, top_n=top_n)
    out["asof_board_source"] = (
        "em_hybk" if asof_boards is industry_boards else "event_tree"
    )
    out["industry_board_days"] = industry_ok
    out["theme_daily_dir"] = THEME_DAILY_DIR
    # 交易日窗：不足 n 日降级；自然日窗：空窗才降级（非交易日已自动跳过）
    if cal is not None:
        if int(out.get("n") or 0) < 2:
            out["degraded"] = True
            out.setdefault("degraded_reason", "自然日窗交易日不足")
    elif int(out.get("n") or 0) < n:
        out["degraded"] = True
        out.setdefault("degraded_reason", f"交易日窗不足 {out.get('n')}/{n}")
    if industry_ok < max(3, len(window8) // 3):
        out["degraded"] = True
        out["degraded_reason"] = (
            f"行业日榜契约仅 {industry_ok}/{len(window8)} 日，"
            "请跑 scripts/build_theme_daily.py 回补"
        )

    trade_ymd = _ymd(asof8)
    asof_board = daily_boards[-1] if daily_boards else {"items": [], "source": "empty"}
    _, reasons, _ = load_reasons_for_date(asof8)
    asof_stocks = enrich_ladder_with_reasons(
        load_stock_ladder(asof8, fallback_latest=False), reasons
    )
    # 连板天梯常不含首板；情绪简报叠加事件树 zt_total 作全市场涨停口径
    market = market_mood_brief(asof_stocks)
    try:
        tree = get_event_tree(asof8)
        zt_total = int(tree.get("zt_total") or 0)
        if zt_total > int(market.get("zt_count") or 0):
            market = dict(market)
            market["ladder_n"] = int(market.get("zt_count") or 0)
            market["zt_count"] = zt_total
            market["pool"] = "event_tree_zt"
        else:
            market = dict(market)
            market["ladder_n"] = int(market.get("zt_count") or 0)
            market["pool"] = "lianban_ladder"
    except Exception:
        market = dict(market)
        market.setdefault("ladder_n", int(market.get("zt_count") or 0))
        market.setdefault("pool", "lianban_ladder")

    fund_date, fund_by_name = _load_concept_fund_snapshot()
    themes, fund_meta = _attach_fund_to_persistence(
        out.get("themes") or [],
        fund_by_name=fund_by_name,
        fund_date=fund_date,
        trade_date=trade_ymd,
    )
    # StockDB×TDX 概念资金方向旁路：只读挂接，不改题材名、不进排序键
    stockdb_direction_meta: dict[str, Any] = {
        "available": False,
        "ranking_integration": "disabled",
        "source": "stockdb_tdx",
    }
    try:
        from quant.analysis.theme_fund_direction import attach_fund_direction

        themes, stockdb_direction_meta = attach_fund_direction(
            themes,
            trade_date=trade_ymd,
            prefer_narrow=True,
        )
        stockdb_direction_meta = dict(stockdb_direction_meta)
        stockdb_direction_meta["ranking_integration"] = "disabled"
    except Exception:
        logger.exception("stockdb fund_direction attach failed")
        stockdb_direction_meta = {
            "available": False,
            "ranking_integration": "disabled",
            "source": "stockdb_tdx",
            "error": "attach_failed",
        }
    fund_meta = dict(fund_meta)
    fund_meta["stockdb_direction"] = stockdb_direction_meta
    themes = _enrich_persistence_structure(
        themes,
        asof_board=asof_board,
        market=market,
        daily_boards=daily_boards,
    )
    # 每日资金序列（与 dates 对齐；缺日软填充 ≤3 天）
    # 概念+行业合并：甘特 hybk 行挂行业资金，概念行仍吃概念资金
    fund_by_date = _load_sector_fund_history()
    themes, fund_hist_meta = _attach_fund_hist_to_themes(
        themes,
        dates=list(out.get("dates") or []),
        fund_by_date=fund_by_date,
        soft_days=3,
        # 东财空窗大时不要结转整窗，留给 TDX 代理补洞（更贴交易日）
        carry_prior=False,
    )
    gap_meta = _fund_window_gap_note(list(out.get("dates") or []), fund_by_date)
    # TDX vipdoc 日线代理：补 net_inflow_hist 空格（非 L2 eday）
    try:
        from quant.analysis.tdx_fund_proxy import fill_theme_fund_hist_with_tdx

        themes, tdx_meta = fill_theme_fund_hist_with_tdx(
            themes,
            dates=list(out.get("dates") or []),
            daily_boards=daily_boards,
            only_when_missing=True,
        )
    except Exception:
        logger.exception("tdx fund proxy fill failed")
        tdx_meta = {"ok": False, "filled_cells": 0, "note": "TDX代理失败"}
    # 须在东财序列 + TDX 代理之后：离榜展示列吃最近非空 hist
    themes = _backfill_fund_display_from_hist(themes)
    fund_meta = dict(fund_meta)
    fund_hist_meta = dict(fund_hist_meta)
    fund_hist_meta["tdx_proxy"] = tdx_meta
    fund_hist_meta["em_gap"] = gap_meta
    if gap_meta.get("note"):
        fund_hist_meta["note"] = (
            str(fund_hist_meta.get("note") or "")
            + ("；" if fund_hist_meta.get("note") else "")
            + str(gap_meta["note"])
        )
    if tdx_meta.get("note"):
        fund_hist_meta["note"] = (
            str(fund_hist_meta.get("note") or "")
            + ("；" if fund_hist_meta.get("note") else "")
            + str(tdx_meta.get("note"))
        )
    # 资金序列齐后重算持续度综合分 + 资金流专业分；并给 asof TopN 矩阵挂资金
    try:
        from quant.analysis.theme_rotation import (
            apply_fund_flow_metrics,
            apply_persistence_metrics,
        )

        win_n = len(list(out.get("dates") or []))
        themes = [
            apply_fund_flow_metrics(
                apply_persistence_metrics(t, top_n=top_n, window_n=win_n or None)
            )
            for t in themes
        ]
        # 一日游打标：当日正流入且连续仅 1 日 → 永不进默认可交易主链
        try:
            from quant.agent.strategy_playbook import detect_one_day_tour

            for t in themes:
                hist = t.get("net_inflow_hist") or []
                od = detect_one_day_tour(hist)
                t["one_day_tour"] = bool(od)
                if od and not t.get("continuation_verdict"):
                    t["continuation_verdict"] = "一日游"
        except Exception:
            logger.exception("one_day_tour tag failed")
        themes.sort(
            key=lambda x: (
                -float(x.get("persist_score") or 0),
                -int(x.get("max_streak") or 0),
                -int(x.get("days_in_top") or 0),
                -float(x.get("mean_turnover") or 0),
                -int(x.get("streak") or 0),
                0 if x.get("active") else 1,
                x["rank"] if x.get("rank") is not None else 999,
                x.get("label") or "",
            )
        )
        # asof TopN：复用同窗资金挂载逻辑后重算分
        asof_top_themes, _ = _attach_fund_hist_to_themes(
            asof_top_themes,
            dates=list(out.get("dates") or []),
            fund_by_date=fund_by_date,
            soft_days=3,
            carry_prior=False,
        )
        try:
            from quant.analysis.tdx_fund_proxy import fill_theme_fund_hist_with_tdx

            asof_top_themes, _ = fill_theme_fund_hist_with_tdx(
                asof_top_themes,
                dates=list(out.get("dates") or []),
                daily_boards=daily_boards,
                only_when_missing=True,
            )
        except Exception:
            logger.exception("tdx fund proxy for asof_top failed")
        asof_top_themes = [
            apply_fund_flow_metrics(
                apply_persistence_metrics(t, top_n=max(top_n, 80), window_n=win_n or None)
            )
            for t in asof_top_themes
        ]
        # 保持 asof 日榜名次顺序（第1=当日最热）
        asof_top_themes.sort(
            key=lambda x: int(x.get("asof_rank") or x.get("rank") or 999)
        )
    except Exception:
        logger.exception("persist/fund score recompute failed")
    # 天梯落后于已有资金日时提示（如梯 11-17、资 11-19）
    latest_fund = max(fund_by_date.keys()) if fund_by_date else ""
    if latest_fund and trade_ymd and latest_fund > trade_ymd:
        lag_note = (
            f"天梯止于 {trade_ymd}，东财资金已有 {latest_fund}；"
            f"补齐 lianban_ladder_{latest_fund.replace('-', '')}.csv 后可得精确日"
        )
        fund_hist_meta["ladder_fund_lag"] = lag_note
        fund_hist_meta["note"] = (
            str(fund_hist_meta.get("note") or "")
            + ("；" if fund_hist_meta.get("note") else "")
            + lag_note
        )
    fund_meta["hist"] = fund_hist_meta

    # 重算 strongest / active_leader（结构 enrichment 后）
    strongest = themes[0] if themes and int(themes[0].get("max_streak") or 0) > 0 else None
    active_sorted = sorted(
        [t for t in themes if t.get("active")],
        key=lambda x: (
            -int(x.get("streak") or 0),
            -int(x.get("max_streak") or 0),
            -float(x.get("avg_turnover") or 0),
            -float(x.get("large_force_inflow") or x.get("net_inflow") or 0)
            if fund_meta.get("fund_soft_fresh") else 0.0,
            x["rank"] if x.get("rank") is not None else 999,
            x.get("label") or "",
        ),
    )
    active_leader = (
        active_sorted[0]
        if active_sorted and int(active_sorted[0].get("streak") or 0) > 0
        else None
    )
    leaders = [t for t in themes if int(t.get("max_streak") or 0) >= 2 or int(t.get("streak") or 0) >= 2]
    mainline = _build_mainline_card(
        active_leader=active_leader,
        strongest=strongest,
        themes=themes,
        market=market,
        trade_ymd=trade_ymd,
        fund_meta=fund_meta,
    )

    # 窗内 Top10 交接（与雷达同源规则，供持续度页摘要）
    try:
        from quant.analysis.theme_rotation import build_rotation_stage

        rotation_stage = build_rotation_stage(daily_boards, top_k=10)
    except Exception:
        logger.exception("persistence rotation_stage failed")
        rotation_stage = {"ok": False, "days": [], "handoff": {}}

    out.update({
        "themes": themes,
        "asof_top_themes": asof_top_themes,
        "leaders": leaders[:15],
        "strongest": strongest,
        "active_leader": active_leader,
        "mainline": mainline,
        "market": market,
        "as_of": _now_iso(),
        "trade_date": trade_ymd,
        "requested_n": n,
        "calendar_days": cal,
        "board_sources": [b.get("source") for b in daily_boards],
        "fund": fund_meta,
        "rotation_stage": rotation_stage,
    })
    if fund_meta.get("fund_stale") or not fund_by_name:
        out["degraded"] = True
        out["degraded_reason"] = fund_meta.get("fund_note")
    elif int(fund_hist_meta.get("window_miss_n") or 0) > 0:
        # 资金日不全时声明，但不覆盖更严重的 stale 原因
        out.setdefault("degraded", False)
        note = fund_hist_meta.get("note")
        if note and not out.get("degraded_reason"):
            out["fund_coverage_note"] = note
    return out


def rotation_index(rot: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """label → 摘要，便于雷达表 join。"""
    from quant.analysis.theme_alias import normalize_theme_label

    out: dict[str, dict[str, Any]] = {}
    for t in rot.get("themes") or []:
        payload = {
            "tag": t.get("tag"),
            "streak": t.get("streak"),
            "max_streak": t.get("max_streak"),
            "rank_hist": t.get("rank_hist"),
            "zt_count_hist": t.get("zt_count_hist"),
            "present_hist": t.get("present_hist"),
            "rank": t.get("rank"),
        }
        lab = str(t.get("label") or "")
        if not lab:
            continue
        out[lab] = payload
        # 别名：带/去「概念」后缀 + 归一名
        out[lab + "概念"] = payload
        stripped = lab.replace("概念", "")
        if stripped:
            out[stripped] = payload
        norm = normalize_theme_label(lab)
        if norm:
            out[norm] = payload
            out[norm + "概念"] = payload
    return out


def _continuation_lookup_index() -> dict[str, dict[str, Any]]:
    """从雷达/持续度主题建 label→裁决索引（失败返回空）。"""
    from quant.analysis.theme_alias import normalize_theme_label

    idx: dict[str, dict[str, Any]] = {}

    def _put(lab: str, row: dict[str, Any]) -> None:
        if not lab or not row.get("continuation_verdict"):
            return
        payload = {
            "continuation_verdict": row.get("continuation_verdict"),
            "continuation_score": row.get("continuation_score"),
            "continuation_reason": row.get("continuation_reason"),
            "rotation_tag": row.get("rotation_tag") or row.get("tag"),
            "streak": row.get("streak") or row.get("rotation_streak"),
            "lifecycle": row.get("lifecycle"),
            "lifecycle_zh": row.get("lifecycle_zh"),
        }
        for key in (lab, normalize_theme_label(lab), lab.replace("概念", "")):
            if key and key not in idx:
                idx[key] = payload

    try:
        radar = get_theme_radar(top_n=40)
        for t in radar.get("themes") or []:
            _put(str(t.get("name") or ""), t)
    except Exception:
        logger.exception("continuation lookup: radar failed")
    try:
        persist = get_theme_persistence(n=20, top_n=30)
        for t in persist.get("themes") or []:
            _put(str(t.get("label") or ""), t)
        for t in persist.get("asof_top_themes") or []:
            _put(str(t.get("label") or ""), t)
    except Exception:
        logger.exception("continuation lookup: persistence failed")
    return idx


def attach_continuation_to_mine(mine: dict[str, Any]) -> dict[str, Any]:
    """个股挖题材结果旁路挂市场题材延续裁决（只读引用，不改 AI 叙事）。"""
    from quant.analysis.theme_alias import normalize_theme_label

    out = dict(mine or {})
    ai = dict(out.get("ai") or {})
    idx = _continuation_lookup_index()
    if not idx:
        out["continuation_attach"] = {"ok": False, "n": 0, "note": "无可用市场裁决索引"}
        return out

    def _enrich_list(items: list) -> list:
        enriched = []
        for it in items or []:
            row = dict(it or {})
            name = str(row.get("name") or "").strip()
            hit = (
                idx.get(name)
                or idx.get(normalize_theme_label(name))
                or idx.get(name.replace("概念", ""))
            )
            if hit:
                row.update(hit)
                row["continuation_matched"] = True
            else:
                row["continuation_matched"] = False
            enriched.append(row)
        return enriched

    ai["primary_themes"] = _enrich_list(ai.get("primary_themes") or [])
    ai["secondary_themes"] = _enrich_list(ai.get("secondary_themes") or [])
    out["ai"] = ai
    matched = sum(
        1
        for t in (ai.get("primary_themes") or []) + (ai.get("secondary_themes") or [])
        if t.get("continuation_matched")
    )
    out["continuation_attach"] = {
        "ok": True,
        "n": matched,
        "note": "市场轮动×资金延续裁决旁路（非 AI 生成）",
    }
    return out


def get_stock_themes(code: str, *, kinds: list[str] | None = None) -> dict[str, Any]:
    code = _norm_code(code)
    if not _CODE_RE.match(code):
        return {"ok": False, "error": "code 须为 6 位数字"}

    kinds = kinds or ["GN", "HY"]
    store = _open_store()
    if store is None:
        return {
            "ok": False,
            "error": f"概念库不存在：{CONCEPT_DB}，请先运行 scripts/tdx_build_concept_db.py",
        }
    try:
        name_row = store.conn.execute(
            "SELECT name, market FROM stock WHERE code=?", (code,)
        ).fetchone()
        name = (name_row["name"] if name_row else "") or ""
        market = (name_row["market"] if name_row else "") or ""
        concepts = store.concepts_of(code, kinds=kinds)
        # 优先展示更「具体」的题材：成员数升序，GN 优先
        concepts.sort(
            key=lambda c: (
                0 if c.get("kind") == "GN" else 1,
                int(c.get("member_count") or 9999),
                c.get("name") or "",
            )
        )
        zt_rows = store.conn.execute(
            "SELECT date, lbts, name FROM zt_event WHERE code=? "
            "ORDER BY date DESC LIMIT 20",
            (code,),
        ).fetchall()
        zt_history = [
            {"date": r["date"], "lbts": r["lbts"], "name": r["name"]}
            for r in zt_rows
        ]
    finally:
        store.close()

    # 当日天梯命中
    on_ladder = None
    for s in load_stock_ladder():
        if s["code"] == code:
            on_ladder = s
            break

    return {
        "ok": True,
        "code": code,
        "name": name,
        "market": market,
        "tdx_concepts": concepts,
        "zt_history": zt_history,
        "on_ladder": on_ladder,
        "concept_db": CONCEPT_DB,
    }


def _verify_store():
    from quant.analysis.theme_verify import ThemeVerifyStore
    return ThemeVerifyStore(THEME_VERIFY_DIR)


def create_theme_verify(
    *,
    asof: str | None = None,
    theme_id: str = "",
    theme_name: str = "",
    hypothesis: str = "",
    universe: list[str] | None = None,
    metric: str = "promote",
    threshold: float = 0.0,
    meta: dict[str, Any] | None = None,
    track: str | None = None,
    prefer_structure: bool = True,
) -> dict[str, Any]:
    """写入明日验证假设。

    prefer_structure=True 时优先用龙头+中军池（非全成分长尾）。
    track: persist|heat|path — 写入 meta.track 供分轨胜率。
    """
    from quant.analysis.theme_structure import build_structure

    d8 = _resolve_ladder_date(asof)
    meta = dict(meta or {})
    if track:
        meta["track"] = str(track)
    # universe 缺省：结构池 → 事件树匹配 → 天梯模糊
    codes = list(universe or [])
    if not codes and prefer_structure and (theme_name or theme_id):
        key = (theme_name or theme_id or "").replace("概念", "")
        tree = get_event_tree(d8)
        matched_stocks: list[dict] = []
        for n in tree.get("nodes") or []:
            lab = str(n.get("label") or "")
            if lab == key or key in lab or lab in key:
                matched_stocks.extend(n.get("stocks") or [])
        if matched_stocks:
            struct = build_structure(matched_stocks)
            codes = list(struct.get("universe_tradeable") or [])
            meta.setdefault("structure", {
                "leader": (struct.get("leader") or {}).get("code"),
                "core": [c.get("code") for c in (struct.get("core") or [])],
                "n_members": struct.get("n_members"),
            })
    if not codes and (theme_name or theme_id):
        key = (theme_name or theme_id or "").replace("概念", "")
        tree = get_event_tree(d8)
        for n in tree.get("nodes") or []:
            lab = str(n.get("label") or "")
            if lab == key or key in lab or lab in key:
                codes.extend(s.get("code") for s in (n.get("stocks") or []))
        if not codes:
            for s in load_stock_ladder(d8, fallback_latest=False):
                th = s.get("theme") or ""
                if key and key in th:
                    codes.append(s["code"])
        codes = sorted({c for c in codes if c})
    if not codes:
        # 再退一步：取当日天梯前若干只，避免空仓；调用方应显式传 universe
        codes = [s["code"] for s in load_stock_ladder(d8)[:8]]
    try:
        row = _verify_store().create(
            asof=_ymd(d8),
            theme_id=theme_id or theme_name or "theme",
            theme_name=theme_name or theme_id or "",
            hypothesis=hypothesis,
            universe=codes,
            metric=metric,
            threshold=threshold,
            meta=meta,
        )
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": True, "hypothesis": row}


def write_mainline_verify(
    *,
    date: str | None = None,
    metric: str = "promote",
) -> dict[str, Any]:
    """主线卡一键验证：当前持续主线 × 龙头+中军池。"""
    persist = get_theme_persistence(date=date, n=30, top_n=10)
    main = persist.get("mainline") or {}
    primary = main.get("primary") or persist.get("active_leader") or persist.get("strongest")
    if not primary:
        return {"ok": False, "error": "no_mainline", "persistence": {
            "trade_date": persist.get("trade_date"),
            "theme_count": persist.get("theme_count"),
        }}
    label = str(primary.get("label") or "")
    universe = list(main.get("universe_tradeable") or [])
    if not universe:
        struct = primary.get("structure") or {}
        universe = list(struct.get("universe_tradeable") or [])
    created = create_theme_verify(
        asof=persist.get("trade_date") or date,
        theme_id=label,
        theme_name=label,
        hypothesis=(
            f"主线轨 {label} lifecycle={primary.get('lifecycle')} "
            f"streak={primary.get('streak')} → 次日晋级"
        ),
        universe=universe or None,
        metric=metric,
        prefer_structure=True,
        track="persist",
        meta={
            "source": "mainline",
            "lifecycle": primary.get("lifecycle"),
            "streak": primary.get("streak"),
            "max_streak": primary.get("max_streak"),
            "leader": (main.get("leader") or {}).get("code"),
        },
    )
    created["mainline"] = {
        "label": label,
        "lifecycle": primary.get("lifecycle"),
        "leader": main.get("leader"),
        "universe": universe,
    }
    return created


def list_theme_verify(*, limit: int = 50, asof: str | None = None) -> dict[str, Any]:
    rows = _verify_store().list(limit=limit, asof=asof)
    return {"ok": True, "items": rows, "n": len(rows)}


def run_theme_verify(
    *,
    hyp_id: str | None = None,
    asof: str | None = None,
    bars_fn=None,
) -> dict[str, Any]:
    """次日对账：指定 id 或某日全部 pending。"""
    from quant.analysis.theme_verify import next_trade_date, run_hypothesis

    store = _verify_store()
    if hyp_id:
        rows = [store.get(hyp_id)]
        if not rows[0]:
            return {"ok": False, "error": f"假设不存在: {hyp_id}"}
    else:
        rows = [
            r for r in store.list(limit=200, asof=asof)
            if r.get("status") in ("pending", "incomplete", "error")
            or not r.get("result")
        ]
    if not rows:
        return {"ok": True, "ran": [], "message": "无待对账假设"}

    available = list_ladder_dates(limit=80)
    ran = []
    for hyp in rows:
        asof8 = str(hyp.get("asof") or "").replace("-", "")[:8]
        nxt = next_trade_date(asof8, available)
        asof_ladder = load_stock_ladder(asof8, fallback_latest=False)
        next_ladder = None
        if nxt and ladder_file_exists(nxt):
            next_ladder = load_stock_ladder(nxt, fallback_latest=False)
        result = run_hypothesis(
            hyp,
            asof_ladder=asof_ladder,
            next_ladder=next_ladder,
            next_date=nxt,
            bars_fn=bars_fn,
        )
        if result.get("ok"):
            hyp["status"] = result.get("status") or "done"
            hyp["result"] = result
        else:
            hyp["status"] = "error"
            hyp["result"] = result
        store.save(hyp)
        ran.append({"id": hyp["id"], "status": hyp["status"], "result": result})
    return {"ok": True, "ran": ran, "n": len(ran)}


def theme_verify_stats(*, limit_days: int = 20, track: str | None = None) -> dict[str, Any]:
    from quant.analysis.theme_verify import summarize_stats

    rows = _verify_store().list(limit=500)
    stats = summarize_stats(rows, limit_days=limit_days, track=track)
    stats["store"] = THEME_VERIFY_DIR
    return stats


def export_theme_verify_pool(
    *,
    asof: str | None = None,
    hyp_id: str | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    from quant.analysis.theme_verify import export_hit_pool

    store = _verify_store()
    if hyp_id:
        row = store.get(hyp_id)
        rows = [row] if row else []
    else:
        rows = store.list(limit=100, asof=asof)
    rows = [r for r in rows if (r.get("result") or {}).get("hit_codes")]
    if not rows:
        return {"ok": False, "error": "无命中代码可导出"}
    stamp = (asof or rows[0].get("asof") or "latest").replace("-", "")[:8]
    out = str(Path(THEME_VERIFY_DIR) / f"pool_hits_{stamp}.json")
    return export_hit_pool(
        rows,
        out_path=out,
        name=name or f"theme_verify_{stamp}",
    )


def write_path_vote_verify(
    date: str | None = None,
    *,
    theme: str | None = None,
    metric: str = "promote",
) -> dict[str, Any]:
    """将 path_vote 某题材（默认 strongest）归属股写入明日验证。"""
    pv = get_path_vote(date=date)
    if pv.get("disabled"):
        return {"ok": False, "error": "path_vote_disabled", "path_vote": pv}
    themes = pv.get("themes") or []
    hit = None
    if theme:
        for t in themes:
            if str(t.get("theme") or "") == str(theme):
                hit = t
                break
    if hit is None:
        hit = pv.get("strongest") if isinstance(pv.get("strongest"), dict) else None
    if not hit or not hit.get("theme"):
        return {"ok": False, "error": "no_strongest", "path_vote": {
            "degraded": pv.get("degraded"),
            "degraded_reason": pv.get("degraded_reason"),
            "n_assigned": pv.get("n_assigned"),
        }}
    codes = [s.get("code") for s in (hit.get("stocks") or []) if s.get("code")]
    if not codes:
        return {"ok": False, "error": "empty_universe", "theme": hit.get("theme")}
    created = create_theme_verify(
        asof=date or pv.get("trade_date"),
        theme_name=str(hit.get("theme")),
        hypothesis=f"path_vote strongest → 次日晋级（votes={hit.get('votes')}）",
        universe=codes,
        metric=metric or "promote",
        prefer_structure=False,
        track="path",
        meta={
            "source": "path_vote",
            "votes": hit.get("votes"),
            "avg_sim": hit.get("avg_sim"),
            "n_stocks": hit.get("n_stocks"),
            "mode": pv.get("mode"),
            "window": pv.get("window"),
        },
    )
    created["path_theme"] = hit.get("theme")
    created["universe_n"] = len(codes)
    return created


def get_path_vote(
    date: str | None = None,
    *,
    window: int | None = None,
    mode: str | None = None,
    w: int | None = None,
) -> dict[str, Any]:
    """涨停股路径相似投票 → 当期最强题材。"""
    if not THEME_PATH_SIM_ENABLED:
        return {"ok": True, "disabled": True, "degraded": True, "degraded_reason": "VIBE_THEME_PATH_SIM=0"}

    from quant.analysis.theme_path_vote import (
        load_config,
        resolve_theme_universe,
        run_path_vote,
    )

    cfg = load_config(THEME_PATH_VOTE_CFG)
    if window is not None or w is not None:
        cfg["window"] = int(window or w or cfg.get("window") or 10)
    if mode:
        cfg["mode"] = str(mode)

    d8 = _resolve_ladder_date(date)
    ymd = _ymd(d8)
    stocks = load_stock_ladder(d8, fallback_latest=(date is None))

    # 候选题材：事件树 + 窄 GN
    tree = get_event_tree(d8)
    event_nodes = tree.get("nodes") or []
    gn_concepts: list[dict] = []
    store = _open_store()
    try:
        if store is not None:
            rows = store.conn.execute(
                "SELECT concept_id, name, kind, member_count FROM concept "
                "WHERE kind='GN' AND member_count>=5 AND member_count<=? "
                "ORDER BY member_count ASC LIMIT ?",
                (
                    int(cfg.get("max_gn_members") or 400),
                    int(cfg.get("max_themes") or 40) * 3,
                ),
            ).fetchall()
            for r in rows:
                members = store.members_of(r["concept_id"])
                gn_concepts.append({
                    "name": r["name"],
                    "member_count": r["member_count"],
                    "codes": [m["code"] for m in members],
                })
            # 事件树节点若成分少，用同名 GN 扩成分
            for n in event_nodes:
                lab = str(n.get("label") or "")
                codes = [s.get("code") for s in (n.get("stocks") or []) if s.get("code")]
                if len(codes) >= 3:
                    continue
                for g in gn_concepts:
                    if g["name"] == lab or g["name"].replace("概念", "") == lab.replace("概念", ""):
                        n.setdefault("stocks", [])
                        have = {s.get("code") for s in n["stocks"]}
                        for c in g["codes"][: int(cfg.get("max_members") or 80)]:
                            if c not in have:
                                n["stocks"].append({"code": c})
                        break
    finally:
        if store is not None:
            store.close()

    universe = resolve_theme_universe(
        event_nodes=event_nodes,
        gn_concepts=gn_concepts,
        prefer_event_tree=bool(cfg.get("prefer_event_tree", True)),
        max_themes=int(cfg.get("max_themes") or 40),
        max_gn_members=int(cfg.get("max_gn_members") or 400),
    )
    result = run_path_vote(
        [{"code": s["code"], "name": s.get("name"), "lbts": s.get("lbts")} for s in stocks],
        universe,
        end=ymd,
        config=cfg,
    )
    result.update({
        "as_of": _now_iso(),
        "trade_date": ymd,
        "config_path": THEME_PATH_VOTE_CFG,
    })
    return result


def invalidate_cache() -> None:
    with _CACHE_LOCK:
        _CACHE["ts"] = 0.0
        _CACHE["radar"] = None
        _CACHE["membership_mode"] = None
