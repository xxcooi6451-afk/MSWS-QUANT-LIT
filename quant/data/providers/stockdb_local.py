"""StockDB 本地行情读取（日线 + 5/15/30/60 分钟）。

按 ``D:\\数据库\\stockdb\\调用方式`` 官方【方式2】本地方案：

1. 启动 ``stockdb.exe``（``127.0.0.1:7899``）
2. 经 ``pybao/stock_sdk.py`` 的 ``rd.get_data`` / 原生 ``rd.vals("日k"...)`` 取数

禁止远程批量分钟；不走通达信 vipdoc。各分钟周期由 StockDB 原生 frequency 提供。
"""
from __future__ import annotations

import contextlib
import importlib
import logging
import os
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_STOCKDB_HOME = Path(r"D:\数据库\stockdb")
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 7899

SUPPORTED_FREQ = ("1d", "5m", "15m", "30m", "60m")


class StockDBBarsError(RuntimeError):
    """StockDB 行情不可用或返回异常。"""


def resolve_stockdb_home(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    env = os.environ.get("STOCKDB_HOME", "").strip()
    if env:
        return Path(env)
    return DEFAULT_STOCKDB_HOME


def _code6(code: str) -> str:
    digits = "".join(ch for ch in str(code or "") if ch.isdigit())
    if len(digits) < 6:
        raise StockDBBarsError(f"invalid stock code: {code!r}")
    return digits[-6:]


def _ymd8(value: str | date | None, *, default: str | None = None) -> str | None:
    """规范化日期；官方语义 ``end='N'`` 表示「到最新」。"""
    if value is None:
        return default
    if isinstance(value, date):
        return value.strftime("%Y%m%d")
    raw = str(value).strip()
    if raw.upper() == "N":
        return "N"
    raw = raw.replace("-", "")
    if len(raw) >= 8 and raw[:8].isdigit():
        return raw[:8]
    raise StockDBBarsError(f"invalid date: {value!r}")


def connect_rd(
    *,
    home: str | Path | None = None,
    host: str | None = None,
    port: int | None = None,
    socket_timeout: int = 3,
) -> Any:
    """初始化本地 StockDB SDK，返回 ``rd`` 句柄。"""
    root = resolve_stockdb_home(home)
    pybao = root / "pybao"
    sdk_path = pybao / "stockdb.pyd"
    if not sdk_path.is_file():
        raise StockDBBarsError(f"StockDB SDK not found: {sdk_path}")
    host_s = (host or os.environ.get("STOCKDB_HOST") or DEFAULT_HOST).strip()
    try:
        port_n = int(port if port is not None else os.environ.get("STOCKDB_PORT") or DEFAULT_PORT)
    except (TypeError, ValueError) as exc:
        raise StockDBBarsError(f"invalid StockDB port: {port!r}") from exc
    timeout_n = int(socket_timeout)

    if str(pybao) not in sys.path:
        sys.path.insert(0, str(pybao))
    try:
        # get_data 在 stock_sdk 封装层；原生 stockdb.pyd 的 init 客户端无此方法
        sdk = importlib.import_module("stock_sdk")
        sdk.init(
            host=host_s,
            port=port_n,
            socket_timeout=timeout_n,
            warm=False,
        )
        rd = getattr(sdk, "rd", None)
        if rd is None or not hasattr(rd, "get_data"):
            rd = sdk.StockDBClient(
                host=host_s,
                port=port_n,
                socket_timeout=timeout_n,
            )
    except Exception as exc:
        raise StockDBBarsError(
            f"cannot initialize StockDB SDK at {host_s}:{port_n}: {exc}"
        ) from exc
    return rd


def _records_from_dict(payload: dict[str, Any], code: str) -> list[dict[str, Any]]:
    if payload.get("error"):
        raise StockDBBarsError(str(payload["error"]))
    if code in payload and isinstance(payload[code], list):
        return [dict(row) for row in payload[code] if isinstance(row, dict)]
    if any(k in payload for k in ("open", "close", "high", "low", "date")):
        return [dict(payload)]
    for key in ("data", "items", "rows"):
        if key in payload:
            return _as_records(payload[key], code)
    return []


def _records_from_rows(rows: list[Any] | tuple[Any, ...]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        if isinstance(row, dict):
            out.append(dict(row))
        elif isinstance(row, (list, tuple)) and len(row) == 2 and isinstance(row[1], dict):
            out.append(dict(row[1]))
    return out


def _as_records(payload: Any, code: str) -> list[dict[str, Any]]:
    if payload is None:
        return []
    if isinstance(payload, dict):
        return _records_from_dict(payload, code)
    if hasattr(payload, "to_dict"):
        try:
            return [dict(r) for r in payload.to_dict("records")]
        except TypeError:
            pass
    if isinstance(payload, (list, tuple)):
        return _records_from_rows(payload)
    raise StockDBBarsError(f"unexpected StockDB bars payload: {type(payload).__name__}")


def _norm_bar(row: dict[str, Any], *, period: str) -> dict[str, Any] | None:
    raw_dt = row.get("datetime") or row.get("date") or row.get("time")
    if raw_dt is None:
        return None
    text = str(raw_dt).strip()
    # 允许 20260625 / 2026-06-25 / 20260625093500 / 2026-06-25 09:35:00
    digits = "".join(ch for ch in text if ch.isdigit())
    if len(digits) < 8:
        return None
    day = f"{digits[0:4]}-{digits[4:6]}-{digits[6:8]}"
    if period == "1d" or len(digits) == 8:
        dt = day
    else:
        hh = digits[8:10] if len(digits) >= 10 else "00"
        mm = digits[10:12] if len(digits) >= 12 else "00"
        dt = f"{day} {hh}:{mm}"
    try:
        o = float(row.get("open"))
        h = float(row.get("high"))
        low = float(row.get("low"))
        c = float(row.get("close"))
    except (TypeError, ValueError):
        return None
    vol = row.get("volume")
    if vol is None:
        vol = row.get("vol")
    amt = row.get("amount")
    try:
        volume = float(vol or 0.0)
    except (TypeError, ValueError):
        volume = 0.0
    try:
        amount = float(amt or 0.0)
    except (TypeError, ValueError):
        amount = 0.0
    bar = {
        "date": day,
        "open": o,
        "high": h,
        "low": low,
        "close": c,
        "volume": volume,
        "amount": amount,
        "period": period,
        "source": "stockdb",
    }
    # 透传日K附加字段（换手/市值/振幅等），供主力行为 C/D 链使用
    # 字段口径对齐官方示例：turnover/float_mv/amplitude/pct_chg/name…
    for key in (
        "turnover",
        "turnover_rate",
        "pct_chg",
        "amplitude",
        "float_mv",
        "total_mv",
        "float_share",
        "total_share",
        "vol_ratio",
        "pre_close",
        "pe_ttm",
        "pb",
        "name",
        "code",
        "is_st",
    ):
        if key in row and row.get(key) is not None:
            if key in ("name", "code"):
                bar[key] = str(row[key])
            elif key == "is_st":
                bar[key] = bool(row[key])
            else:
                try:
                    bar[key] = float(row[key])
                except (TypeError, ValueError):
                    bar[key] = row[key]
    if "turnover" not in bar and row.get("turnover_rate") is not None:
        with contextlib.suppress(TypeError, ValueError):
            bar["turnover"] = float(row["turnover_rate"])
    if period != "1d":
        bar["datetime"] = dt
    else:
        bar["datetime"] = day
    return bar


def _moneyflow_row(code6: str, d8: str, row: dict[str, Any]) -> dict[str, Any]:
    return {
        "code": code6,
        "trade_date": f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}",
        "date": d8,
        "super_inflow": _safe_num(row.get("jumbo_net")),
        "big_inflow": _safe_num(row.get("big_net")),
        "mid_inflow": _safe_num(row.get("mid_net")),
        "small_inflow": _safe_num(row.get("small_net")),
        "net_inflow": _safe_num(row.get("main_net")),
        "change_pct": _safe_num(row.get("change_pct"), default=None),
        "raw": {
            k: row.get(k)
            for k in ("jumbo_net", "big_net", "mid_net", "small_net", "main_net")
        },
    }


def read_moneyflow_days(
    code: str,
    dates: list[str],
    *,
    rd: Any = None,
    home: str | Path | None = None,
    host: str | None = None,
    port: int | None = None,
) -> list[dict[str, Any]]:
    """按交易日读取本地 ``rd.get/vals("资金流", code, date)``（单位：元）。"""
    code6 = _code6(code)
    if not dates:
        return []
    ready = preflight(home=home, host=host, port=port)
    if rd is None and not ready.get("ok"):
        return []
    handle = rd if rd is not None else connect_rd(home=home, host=host, port=port)
    raw_rd = getattr(handle, "rd", None) or handle
    if raw_rd is None or not hasattr(raw_rd, "get"):
        return []

    d8_list: list[str] = []
    for raw_date in dates:
        d8 = str(raw_date).replace("-", "")[:8]
        if len(d8) == 8 and d8.isdigit():
            d8_list.append(d8)
    if not d8_list:
        return []
    d8_list = sorted(set(d8_list))

    out: list[dict[str, Any]] = []
    # 优先区间 vals，减少逐日往返（官方：table+code+date_query）
    vals_fn = getattr(raw_rd, "vals", None)
    if callable(vals_fn) and len(d8_list) >= 2:
        date_q = f"{d8_list[0]}<{d8_list[-1]}" if d8_list[0] != d8_list[-1] else d8_list[0]
        # 含尾日：用 start<N 再过滤，或 start<=end 用 * 前缀
        date_q = f"{d8_list[0]}<N"
        try:
            query = vals_fn("资金流", code6, date_q)
            payload = query.do() if hasattr(query, "do") else query
            wanted = set(d8_list)
            rows_raw: list[dict[str, Any]] = []
            if isinstance(payload, list):
                for item in payload:
                    if isinstance(item, dict):
                        rows_raw.append(item)
                    elif (
                        isinstance(item, (list, tuple))
                        and len(item) >= 2
                        and isinstance(item[1], dict)
                    ):
                        rows_raw.append(item[1])
            for row in rows_raw:
                rd8 = str(row.get("date") or row.get("trade_date") or "").replace("-", "")[:8]
                if rd8 in wanted:
                    out.append(_moneyflow_row(code6, rd8, row))
            if out:
                out.sort(key=lambda r: str(r.get("trade_date") or ""))
                return out
        except Exception:
            logger.debug("moneyflow vals range failed %s", code6, exc_info=True)

    for d8 in d8_list:
        try:
            payload = raw_rd.get("资金流", code6, d8)
            if hasattr(payload, "do"):
                payload = payload.do()
        except Exception:
            logger.debug("moneyflow get failed %s %s", code6, d8, exc_info=True)
            continue
        rows: list[dict[str, Any]] = []
        if isinstance(payload, dict) and not payload.get("error"):
            rows = [payload]
        elif isinstance(payload, (list, tuple)):
            for item in payload:
                if isinstance(item, dict):
                    rows.append(item)
                elif (
                    isinstance(item, (list, tuple))
                    and len(item) == 2
                    and isinstance(item[1], dict)
                ):
                    rows.append(item[1])
        out.extend(_moneyflow_row(code6, d8, row) for row in rows)
    out.sort(key=lambda r: str(r.get("trade_date") or ""))
    return out


def _safe_num(value: Any, default: float | None = 0.0) -> float | None:
    if value is None or value == "":
        return default
    try:
        x = float(value)
    except (TypeError, ValueError):
        return default
    else:
        return x if x == x else default


def read_day_bars_native(
    code: str,
    *,
    start: str | date | None = None,
    end: str | date | None = "N",
    limit: int | None = None,
    rd: Any = None,
    home: str | Path | None = None,
    host: str | None = None,
    port: int | None = None,
) -> list[dict[str, Any]]:
    """官方原生模板：``rd.vals("日k", code, date_query)``，保留全字段。"""
    code6 = _code6(code)
    start8 = _ymd8(start)
    end8 = _ymd8(end, default="N")
    handle = rd if rd is not None else connect_rd(home=home, host=host, port=port)
    raw_get = getattr(handle, "rd", None) or handle
    vals_fn = getattr(raw_get, "vals", None)
    if not callable(vals_fn):
        raise StockDBBarsError("StockDB rd missing vals()")

    if start8 and end8 and start8 == end8 and end8 != "N":
        date_q = start8
    elif start8 and end8:
        date_q = f"{start8}<{end8}"
    elif start8:
        date_q = f"{start8}<N"
    else:
        date_q = "*"

    try:
        query = vals_fn("日k", code6, date_q)
        if limit is not None and hasattr(query, "__getitem__"):
            with contextlib.suppress(Exception):
                query = query[-int(limit) :]
        payload = query.do() if hasattr(query, "do") else query
    except Exception as exc:
        raise StockDBBarsError(
            f"StockDB vals(日k) failed code={code6}: {exc}"
        ) from exc

    rows: list[dict[str, Any]] = []
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                rows.append(item)
            elif isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], dict):
                rows.append(item[1])
    elif isinstance(payload, dict) and not payload.get("error"):
        rows = [payload]

    out: list[dict[str, Any]] = []
    for row in rows:
        bar = _norm_bar(row, period="1d")
        if bar is not None:
            out.append(bar)
    out.sort(key=lambda b: str(b.get("date") or ""))
    return out


def read_stockdb_bars(
    code: str,
    *,
    frequency: str = "1d",
    start: str | date | None = None,
    end: str | date | None = None,
    limit: int | None = None,
    fq: str | None = "qfq",
    rd: Any = None,
    home: str | Path | None = None,
    host: str | None = None,
    port: int | None = None,
) -> list[dict[str, Any]]:
    """读取单个周期 bars；官方 ``rd.get_data``（``frequency`` ∈ 1d/5m/15m/30m/60m）。

    ``end='N'`` 表示到最新（官方语义）。默认 ``fq='qfq'``。
    """
    freq = str(frequency or "1d").strip().lower()
    if freq not in SUPPORTED_FREQ:
        raise StockDBBarsError(f"unsupported frequency: {frequency!r}")
    code6 = _code6(code)
    start8 = _ymd8(start)
    end8 = _ymd8(end)
    handle = rd if rd is not None else connect_rd(home=home, host=host, port=port)
    if handle is None or not hasattr(handle, "get_data"):
        raise StockDBBarsError("StockDB rd handle missing get_data")

    kwargs: dict[str, Any] = {
        "frequency": freq,
        "fq": fq,
        "desc": False,
        "as_df": False,
    }
    if start8 is not None:
        kwargs["start"] = start8
    if end8 is not None:
        kwargs["end"] = end8
    if limit is not None:
        kwargs["limit"] = int(limit)

    try:
        payload = handle.get_data(code6, **kwargs)
    except TypeError:
        # 部分 SDK 版本用位置参数
        payload = handle.get_data(
            code6,
            start8,
            end8,
            freq,
            None,
            limit,
            False,
            False,
            fq,
        )
    except Exception as exc:
        raise StockDBBarsError(
            f"StockDB get_data failed code={code6} freq={freq}: {exc}"
        ) from exc

    rows = _as_records(payload, code6)
    out: list[dict[str, Any]] = []
    for row in rows:
        bar = _norm_bar(row, period=freq)
        if bar is not None:
            out.append(bar)
    out.sort(key=lambda b: str(b.get("datetime") or b.get("date") or ""))
    return out


def load_multi_tf_bars(
    code: str,
    *,
    rd: Any = None,
    home: str | Path | None = None,
    host: str | None = None,
    port: int | None = None,
    day_lookback: int = 180,
    minute_lookback_days: int = 40,
    fq: str | None = "qfq",
    require_ready: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """一次加载日线与 5/15/30/60 分钟（各周期独立 ``get_data``，不重采样）。

    官方本地方案：``start=YYYYMMDD, end='N'`` 拉到最新。
    ``require_ready=True`` 时先做 TCP 预检；未就绪立刻返回空，避免拖死调用方。
    """
    empty = {k: [] for k in ("1d", "5m", "15m", "30m", "60m")}
    code6 = _code6(code)
    if rd is None and require_ready:
        ready = preflight(home=home, host=host, port=port)
        if not ready.get("ok"):
            logger.info(
                "stockdb not ready code=%s err=%s",
                code6,
                ready.get("error") or ready.get("error_detail"),
            )
            return empty

    handle = rd if rd is not None else connect_rd(home=home, host=host, port=port)
    today = date.today()
    day_start = (today - timedelta(days=max(day_lookback, 30))).strftime("%Y%m%d")
    min_start = (today - timedelta(days=max(minute_lookback_days, 5))).strftime("%Y%m%d")
    end_latest = "N"

    result: dict[str, list[dict[str, Any]]] = {}
    try:
        result["1d"] = read_stockdb_bars(
            code6,
            frequency="1d",
            start=day_start,
            end=end_latest,
            fq=fq,
            rd=handle,
        )
        # get_data 若缺附加字段，用原生日k补 name/float_mv/turnover
        if result["1d"] and (
            result["1d"][-1].get("float_mv") is None
            or result["1d"][-1].get("turnover") is None
        ):
            try:
                native = read_day_bars_native(
                    code6,
                    start=day_start,
                    end=end_latest,
                    rd=handle,
                )
                by_date = {b["date"]: b for b in native}
                for bar in result["1d"]:
                    src = by_date.get(bar["date"])
                    if not src:
                        continue
                    for k in (
                        "turnover", "float_mv", "total_mv", "amplitude",
                        "pct_chg", "vol_ratio", "name", "pre_close",
                    ):
                        if bar.get(k) is None and src.get(k) is not None:
                            bar[k] = src[k]
            except Exception:
                logger.debug("native 日k enrich failed code=%s", code6, exc_info=True)
    except Exception:
        logger.exception("stockdb 1d failed code=%s", code6)
        result["1d"] = []

    for freq in ("5m", "15m", "30m", "60m"):
        try:
            result[freq] = read_stockdb_bars(
                code6,
                frequency=freq,
                start=min_start,
                end=end_latest,
                fq=fq,
                rd=handle,
            )
        except Exception:
            logger.exception("stockdb %s failed code=%s", freq, code6)
            result[freq] = []
    return result


_PREFLIGHT_CACHE: dict[str, Any] = {"key": "", "ts": 0.0, "result": None}
_PREFLIGHT_TTL_SEC = 2.0


def preflight(
    *,
    home: str | Path | None = None,
    host: str | None = None,
    port: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """只读预检：SDK 文件 + TCP 端口（短 TTL 缓存，避免档案连打）。"""
    import socket
    import time

    root = resolve_stockdb_home(home)
    host_s = (host or os.environ.get("STOCKDB_HOST") or DEFAULT_HOST).strip()
    try:
        port_n = int(port if port is not None else os.environ.get("STOCKDB_PORT") or DEFAULT_PORT)
    except (TypeError, ValueError):
        port_n = -1
    cache_key = f"{root}|{host_s}|{port_n}"
    now = time.monotonic()
    if (
        not force
        and _PREFLIGHT_CACHE.get("key") == cache_key
        and _PREFLIGHT_CACHE.get("result") is not None
        and now - float(_PREFLIGHT_CACHE.get("ts") or 0) < _PREFLIGHT_TTL_SEC
    ):
        cached = dict(_PREFLIGHT_CACHE["result"])
        cached["cached"] = True
        return cached

    sdk = root / "pybao" / "stockdb.pyd"
    out: dict[str, Any] = {
        "ok": False,
        "stockdb_home": str(root),
        "sdk": str(sdk),
        "sdk_ok": sdk.is_file(),
        "tcp_ok": False,
        "host": host_s,
        "port": port_n,
        "cached": False,
        "hint": "",
    }
    def _store(result: dict[str, Any]) -> dict[str, Any]:
        # 写入时刻打戳，避免 TCP 超时本身吃掉 TTL
        _PREFLIGHT_CACHE.update({
            "key": cache_key,
            "ts": time.monotonic(),
            "result": dict(result),
        })
        return result

    if not out["sdk_ok"]:
        out["error"] = f"StockDB SDK not found: {sdk}"
        out["hint"] = (
            f"确认 STOCKDB_HOME={root} 下存在 pybao/stockdb.pyd；"
            "或设置环境变量 STOCKDB_HOME 指向本机 StockDB 安装目录"
        )
        return _store(out)
    if not 1 <= port_n <= 65535:
        out["error"] = f"invalid StockDB port: {port_n}"
        out["hint"] = "检查 STOCKDB_PORT（默认 7899）"
        return _store(out)
    try:
        with socket.create_connection((host_s, port_n), timeout=0.5):
            pass
        out["tcp_ok"] = True
    except OSError as exc:
        out["error"] = f"StockDB endpoint unavailable: {host_s}:{port_n}"
        out["error_detail"] = str(exc)
        out["hint"] = (
            f"请启动 {root}\\stockdb.exe（或「数据服务」），确认监听 "
            f"{host_s}:{port_n}；再用「数据更新.exe」同步日K/分钟/资金流后重试"
        )
        return _store(out)
    out["ok"] = True
    out["hint"] = "StockDB 端口可达；若个股仍无K线，请运行数据更新同步近端行情"
    return _store(out)


def health_check(
    *,
    home: str | Path | None = None,
    host: str | None = None,
    port: int | None = None,
) -> dict[str, Any]:
    """P3 健康检查：preflight +（可选）进程 stuck 诊断；永不杀进程。"""
    ready = preflight(home=home, host=host, port=port, force=True)
    out: dict[str, Any] = {
        "ok": bool(ready.get("ok")),
        "preflight": ready,
        "hint": ready.get("hint") or "",
        "schedule": {
            "daily": "交易日收盘后运行「数据更新.exe」同步日K/分钟/资金流",
            "heal": "python -m scripts.stockdb_supervisor heal",
            "avoid": "禁止远程批量分钟当默认路径；仅本机 127.0.0.1:7899",
        },
    }
    try:
        from scripts.stockdb_supervisor import diagnose_stockdb

        root = str(resolve_stockdb_home(home))
        host_s = str(ready.get("host") or host or DEFAULT_HOST)
        port_n = int(ready.get("port") or port or DEFAULT_PORT)
        diag = diagnose_stockdb(root, host_s, port_n)
        out["diagnosis"] = diag.get("diagnosis")
        out["stuck_not_listening"] = bool(diag.get("stuck_not_listening"))
        out["process_alive"] = bool(diag.get("process_alive"))
        out["pids"] = list(diag.get("pids") or [])
        if diag.get("hint"):
            out["hint"] = str(diag["hint"])
        if diag.get("schedule"):
            out["schedule"] = dict(diag["schedule"])
        out["ok"] = bool(diag.get("ok"))
    except Exception as exc:
        out["diagnosis"] = "preflight_only"
        out["diagnose_error"] = str(exc)
    return out


def smoke_stockdb(
    code: str = "600519",
    *,
    home: str | Path | None = None,
    host: str | None = None,
    port: int | None = None,
) -> dict[str, Any]:
    """U0 冒烟：预检 + 单票五日各频条数（服务未就绪时立刻返回，不拖死）。"""
    ready = preflight(home=home, host=host, port=port, force=True)
    out: dict[str, Any] = {
        "ok": False,
        "code": _code6(code) if str(code or "").strip() else "600519",
        "preflight": ready,
        "coverage": dict.fromkeys(SUPPORTED_FREQ, 0),
        "fund_days": 0,
        "hint": ready.get("hint") or "",
    }
    if not ready.get("ok"):
        out["error"] = ready.get("error") or "stockdb_not_ready"
        return out
    code6 = out["code"]
    try:
        bars = load_multi_tf_bars(
            code6, home=home, host=host, port=port, require_ready=True,
        )
        out["coverage"] = {k: len(bars.get(k) or []) for k in SUPPORTED_FREQ}
        day = list(bars.get("1d") or [])[-5:]
        dates = [str(b.get("date") or "") for b in day]
        funds = read_moneyflow_days(code6, dates, home=home, host=host, port=port)
        out["fund_days"] = len(funds)
        has_day = out["coverage"].get("1d", 0) > 0
        has_min = any(out["coverage"].get(f, 0) > 0 for f in ("5m", "15m", "30m", "60m"))
        out["ok"] = bool(has_day)
        if not has_day:
            out["error"] = "no_day_bars"
            out["hint"] = (
                "端口已通但日K为空：请用「数据更新.exe」同步该股近端日线后重试"
            )
        elif not has_min:
            out["hint"] = (
                "日K可读、分钟为空：可先用日线联调；完整多周期请同步分钟数据"
            )
        else:
            out["hint"] = "冒烟通过：日K+分钟可读"
    except Exception as exc:
        out["error"] = str(exc)
        out["hint"] = "预检通过但取数失败，检查 SDK 版本与数据文件"
    return out


def try_fetch_micro_payloads(
    code: str,
    *,
    rd: Any = None,
    home: str | Path | None = None,
    host: str | None = None,
    port: int | None = None,
    timeout_budget_sec: float = 1.5,
) -> dict[str, Any]:
    """尽力拉取微观原始字段；任一失败则该子键为空，永不抛到调用方。

    批量选股路径禁止调用本函数（仅单票研究懒加载）。
    本机 StockDB 常仅有日K/资金流；分笔/竞价/龙虎/两融缺表时返回 empty + gaps。
    """
    import time

    code6 = _code6(code)
    empty: dict[str, Any] = {
        "ticks": [],
        "auction": None,
        "minute_fund": [],
        "billboard": [],
        "margin": None,
        "errors": {},
        "elapsed_ms": 0,
        "attempted": [],
        "gaps": [],
    }
    ready = preflight(home=home, host=host, port=port)
    if not ready.get("ok"):
        empty["errors"]["preflight"] = ready.get("error") or "not_ready"
        empty["gaps"].append("stockdb_not_ready")
        return empty
    t0 = time.monotonic()
    handle = rd
    try:
        if handle is None:
            handle = connect_rd(home=home, host=host, port=port, socket_timeout=2)
    except Exception as exc:
        empty["errors"]["connect"] = str(exc)
        empty["gaps"].append("stockdb_connect_failed")
        return empty

    raw_get = getattr(handle, "rd", None) or handle

    def _budget_ok() -> bool:
        return (time.monotonic() - t0) < timeout_budget_sec

    def _normalize_rows(payload: Any) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        if isinstance(payload, list):
            for item in payload:
                if isinstance(item, dict):
                    rows.append(item)
                elif (
                    isinstance(item, (list, tuple))
                    and len(item) >= 2
                    and isinstance(item[1], dict)
                ):
                    rows.append(item[1])
        elif isinstance(payload, dict) and not payload.get("error"):
            rows = [payload]
        return rows

    def _try_tables(tables: list[str], *, as_list: bool = True) -> Any:
        """vals / get / get_data 多路径；空结果不算异常。"""
        if handle is None or not _budget_ok():
            empty["gaps"].append("budget_exhausted")
            return None
        for table in tables:
            empty["attempted"].append(table)
            # 1) vals(table, code, date_q) — 与日K同风格
            vals_fn = getattr(raw_get, "vals", None)
            if callable(vals_fn) and _budget_ok():
                for date_q in ("N", "*", "N-1"):
                    try:
                        query = vals_fn(table, code6, date_q)
                        if hasattr(query, "__getitem__"):
                            with contextlib.suppress(Exception):
                                query = query[-120:]
                        payload = query.do() if hasattr(query, "do") else query
                        rows = _normalize_rows(payload)
                        if rows:
                            return rows if as_list else rows[0]
                    except Exception as exc:
                        empty["errors"][f"vals:{table}:{date_q}"] = str(exc)
            # 2) get(table, code)
            get_fn = getattr(handle, "get", None) or getattr(raw_get, "get", None)
            if callable(get_fn) and _budget_ok():
                try:
                    payload = get_fn(table, code6)
                    if hasattr(payload, "do"):
                        payload = payload.do()
                    rows = _normalize_rows(payload)
                    if rows:
                        return rows if as_list else rows[0]
                except Exception as exc:
                    empty["errors"][f"get:{table}"] = str(exc)
            # 3) 专名方法（旧 SDK）
            for meth in (f"get_{table}", table):
                fn = getattr(handle, meth, None)
                if not callable(fn) or not _budget_ok():
                    continue
                try:
                    payload = fn(code6)
                    if hasattr(payload, "do"):
                        payload = payload.do()
                    rows = _normalize_rows(payload)
                    if rows:
                        return rows if as_list else rows[0]
                except Exception as exc:
                    empty["errors"][meth] = str(exc)
        return None

    ticks = _try_tables(["分笔", "tick", "ticks"])
    if isinstance(ticks, list):
        empty["ticks"] = [dict(x) for x in ticks if isinstance(x, dict)][:200]

    auction = _try_tables(["竞价", "auction"], as_list=False)
    if isinstance(auction, dict):
        empty["auction"] = dict(auction)
    elif isinstance(auction, list) and auction:
        empty["auction"] = dict(auction[0]) if isinstance(auction[0], dict) else None

    mf = _try_tables(["分钟资金", "money_flow_min"])
    if isinstance(mf, list):
        empty["minute_fund"] = [dict(x) for x in mf if isinstance(x, dict)][:120]

    bb = _try_tables(["龙虎榜", "billboard"])
    if isinstance(bb, list):
        empty["billboard"] = [dict(x) for x in bb if isinstance(x, dict)][:50]

    margin = _try_tables(["两融", "margin"], as_list=False)
    if isinstance(margin, dict):
        empty["margin"] = dict(margin)
    elif isinstance(margin, list) and margin and isinstance(margin[0], dict):
        empty["margin"] = dict(margin[0])

    empty["elapsed_ms"] = int((time.monotonic() - t0) * 1000)
    if not empty["ticks"]:
        empty["gaps"].append("ticks_unavailable")
    if not empty["auction"]:
        empty["gaps"].append("auction_unavailable")
    if not empty["minute_fund"]:
        empty["gaps"].append("minute_fund_unavailable")
    if not empty["billboard"]:
        empty["gaps"].append("billboard_unavailable")
    if not empty["margin"]:
        empty["gaps"].append("margin_unavailable")
    # 去重且保序
    seen: set[str] = set()
    gaps_u: list[str] = []
    for g in empty["gaps"]:
        if g not in seen:
            seen.add(g)
            gaps_u.append(g)
    empty["gaps"] = gaps_u
    return empty


def coverage_range(
    code: str,
    *,
    home: str | Path | None = None,
    host: str | None = None,
    port: int | None = None,
    lookback_days: int = 4000,
) -> dict[str, Any]:
    """探测个股在 StockDB 上的日K可用区间（前复权）。"""
    code6 = _code6(code)
    ready = preflight(home=home, host=host, port=port, force=True)
    if not ready.get("ok"):
        return {
            "ok": False,
            "code": code6,
            "source": "stockdb",
            "start": None,
            "end": None,
            "bars": 0,
            "error": ready.get("error") or ready.get("hint") or "StockDB 未就绪",
            "hint": ready.get("hint") or "",
        }
    today = date.today()
    start = (today - timedelta(days=max(int(lookback_days), 120))).strftime("%Y-%m-%d")
    try:
        bars = read_stockdb_bars(
            code6,
            frequency="1d",
            start=start,
            end="N",
            fq="qfq",
            home=home,
            host=host,
            port=port,
        )
    except Exception as exc:
        return {
            "ok": False,
            "code": code6,
            "source": "stockdb",
            "start": None,
            "end": None,
            "bars": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }
    if not bars:
        return {
            "ok": False,
            "code": code6,
            "source": "stockdb",
            "start": None,
            "end": None,
            "bars": 0,
            "error": "无日线数据（请用数据更新.exe 同步该股）",
        }
    return {
        "ok": True,
        "code": code6,
        "source": "stockdb",
        "start": bars[0]["date"],
        "end": bars[-1]["date"],
        "bars": len(bars),
        "adjust": "qfq",
    }


class StockDBLocalProvider:
    """Backtest-facing StockDB day-bar provider (official local mode, qfq)."""

    adjust: str = "qfq"

    def __init__(
        self,
        *,
        home: str | Path | None = None,
        host: str | None = None,
        port: int | None = None,
        fq: str | None = "qfq",
    ) -> None:
        self.home = resolve_stockdb_home(home)
        self.host = host
        self.port = port
        self.fq = fq

    @property
    def provider_id(self) -> str:
        return "stockdb"

    @property
    def provider_version(self) -> str:
        return "1.0.0"

    def is_available(self) -> bool:
        try:
            return bool(preflight(home=self.home, host=self.host, port=self.port).get("ok"))
        except Exception:
            return False

    def fetch(
        self, code: str, start: str, end: str, *, period: str = "1d"
    ) -> Any:
        from ...db import now_shanghai
        from .base import ProviderRequest, ProviderResult

        if period != "1d":
            raise ValueError(
                f"StockDBLocalProvider 回测入口暂只支持 period='1d'（got {period!r}）"
            )
        request_time = now_shanghai()
        bars: list[dict[str, Any]] = []
        error: str | None = None
        try:
            raw = read_stockdb_bars(
                code,
                frequency="1d",
                start=start,
                end=end,
                fq=self.fq,
                home=self.home,
                host=self.host,
                port=self.port,
            )
            # 引擎日线只需 date；去掉分钟字段避免混淆
            bars = [
                {
                    "date": b["date"],
                    "open": b["open"],
                    "high": b["high"],
                    "low": b["low"],
                    "close": b["close"],
                    "volume": b["volume"],
                    "amount": b.get("amount", 0.0),
                }
                for b in raw
                if b.get("date")
            ]
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            logger.warning("[stockdb] fetch failed code=%s: %s", code, error)

        request = ProviderRequest(
            provider_id=self.provider_id,
            provider_version=self.provider_version,
            request_time=request_time,
            response_time=now_shanghai(),
            coverage=f"{code} {start}~{end}",
            source="stockdb_local",
            records=len(bars),
        )
        _ = error
        return ProviderResult(bars=bars, request=request)


__all__ = [
    "DEFAULT_STOCKDB_HOME",
    "SUPPORTED_FREQ",
    "StockDBBarsError",
    "StockDBLocalProvider",
    "connect_rd",
    "coverage_range",
    "load_multi_tf_bars",
    "preflight",
    "read_day_bars_native",
    "read_moneyflow_days",
    "read_stockdb_bars",
    "resolve_stockdb_home",
    "smoke_stockdb",
    "try_fetch_micro_payloads",
]
