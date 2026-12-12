"""通达信本地 vipdoc Provider（.day 日线，不复权）。

依赖可选包 ``tdxlocal``（import 名为 ``tdxdata``）。目录解析：
``TDX_VIPDOC`` → ``TDX_PATH/vipdoc`` → 默认 ``D:\\tdx\\vipdoc``。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .base import DataProvider, ProviderRequest, ProviderResult, log

DEFAULT_VIPDOC = Path(r"D:\tdx\vipdoc")


def resolve_vipdoc_root(explicit: str | Path | None = None) -> Path:
    """Resolve the vipdoc directory used for local TDX bars."""
    if explicit is not None:
        return Path(explicit)
    env_vipdoc = os.environ.get("TDX_VIPDOC", "").strip()
    if env_vipdoc:
        return Path(env_vipdoc)
    env_tdx = os.environ.get("TDX_PATH", "").strip()
    if env_tdx:
        root = Path(env_tdx)
        vipdoc = root / "vipdoc"
        return vipdoc if vipdoc.is_dir() else root
    return DEFAULT_VIPDOC


def _tdxdata_module() -> Any:
    try:
        import tdxdata  # type: ignore[import-not-found]  # noqa: PLC0415
    except ImportError:
        return None
    return tdxdata


def _normalize_code(code: str) -> str:
    text = str(code or "").strip().lower()
    if not text:
        raise ValueError("code 不能为空")
    try:
        from ..contract import normalize_symbol

        return str(normalize_symbol(text)).lower()
    except Exception:
        digits = "".join(ch for ch in text if ch.isdigit())
        if text.startswith(("sh", "sz", "bj")) and len(digits) == 6:
            return text[:2] + digits
        if len(digits) == 6:
            if digits.startswith(("5", "6", "9")):
                return "sh" + digits
            if digits.startswith(("0", "1", "2", "3")):
                return "sz" + digits
            if digits.startswith(("4", "8")):
                return "bj" + digits
        return text


def _yyyymmdd_to_iso(value: int | str) -> str:
    raw = str(int(value))
    if len(raw) != 8:
        raise ValueError(f"非法通达信日期: {value!r}")
    return f"{raw[0:4]}-{raw[4:6]}-{raw[6:8]}"


def day_bar_to_dict(bar: Any) -> dict[str, Any]:
    """Convert a tdxdata DayBar (or duck-typed object) to engine bar dict."""
    vol = getattr(bar, "vol", None)
    if vol is None:
        vol = getattr(bar, "volume", 0)
    return {
        "date": _yyyymmdd_to_iso(bar.date),
        "open": float(bar.open),
        "high": float(bar.high),
        "low": float(bar.low),
        "close": float(bar.close),
        "volume": float(0.0 if vol is None else vol),
        "amount": float(getattr(bar, "amount", 0.0) or 0.0),
    }


def _resolve_market_file(
    root: Path, code: str, *, subdir: str, suffix: str
) -> Path | None:
    """Locate vipdoc/{sh,sz,bj}/{subdir}/{market}{code}.{suffix}."""
    text = str(code or "").strip().lower()
    if text[:2] in ("sh", "sz", "bj") and len(text) >= 8:
        path = root / text[:2] / subdir / f"{text}.{suffix}"
        return path if path.is_file() else None
    digits = "".join(ch for ch in text if ch.isdigit())[-6:]
    if len(digits) != 6:
        return None
    prefer = []
    try:
        prefer = [_normalize_code(digits)[:2]]
    except Exception:
        prefer = []
    markets = list(dict.fromkeys([*prefer, "sh", "sz", "bj"]))
    for market in markets:
        path = root / market / subdir / f"{market}{digits}.{suffix}"
        if path.is_file():
            return path
    return None


def _resolve_day_file(root: Path, code: str) -> Path | None:
    """Locate vipdoc/{sh,sz,bj}/lday/{market}{code}.day."""
    return _resolve_market_file(root, code, subdir="lday", suffix="day")


def _resolve_min_file(root: Path, code: str, period: str) -> Path | None:
    """Locate .lc5 (fzline) or .lc1 (minline)."""
    p = str(period or "").strip().lower()
    if p in ("5m", "5min", "lc5"):
        return _resolve_market_file(root, code, subdir="fzline", suffix="lc5")
    if p in ("1m", "1min", "lc1"):
        return _resolve_market_file(root, code, subdir="minline", suffix="lc1")
    raise ValueError(f"不支持的分钟周期: {period!r}（仅 1m/5m）")


def _decode_tdx_minute_date(raw: int) -> str:
    year = raw // 2048 + 2004
    month = (raw % 2048) // 100
    day = (raw % 2048) % 100
    if not (1990 <= year <= 2100 and 1 <= month <= 12 and 1 <= day <= 31):
        raise ValueError(f"非法通达信分钟日期打包值: {raw}")
    return f"{year:04d}-{month:02d}-{day:02d}"


def read_min_bars(
    code: str,
    start: str | None = None,
    end: str | None = None,
    *,
    period: str = "5m",
    vipdoc: str | Path | None = None,
) -> list[dict[str, Any]]:
    """读取通达信本地分钟线（.lc5 / .lc1），32 字节 ``<HHfffffII``。

    返回字段：date, datetime, open, high, low, close, volume, amount, period。
    """
    import struct

    root = resolve_vipdoc_root(vipdoc)
    if not root.is_dir():
        raise FileNotFoundError(f"vipdoc 不存在: {root}")
    path = _resolve_min_file(root, code, period)
    if path is None:
        return []

    start_s = str(start)[:10] if start else "1990-01-01"
    end_s = str(end)[:10] if end else "2099-12-31"
    canon = "5m" if str(period).lower() in ("5m", "5min", "lc5") else "1m"
    out: list[dict[str, Any]] = []
    raw = path.read_bytes()
    n = len(raw) // 32
    for i in range(n):
        chunk = raw[i * 32 : (i + 1) * 32]
        d_raw, t_raw, o, h, low, c, amt, vol, _res = struct.unpack("<HHfffffII", chunk)
        try:
            date = _decode_tdx_minute_date(int(d_raw))
        except ValueError:
            continue
        if date < start_s or date > end_s:
            continue
        minutes = int(t_raw)
        if minutes < 0 or minutes > 24 * 60:
            continue
        hh, mm = divmod(minutes, 60)
        out.append({
            "date": date,
            "datetime": f"{date} {hh:02d}:{mm:02d}",
            "open": float(o),
            "high": float(h),
            "low": float(low),
            "close": float(c),
            "volume": float(vol),
            "amount": float(amt),
            "period": canon,
        })
    return out


def _session_bucket_60m(hhmm: str) -> str:
    """A 股常见四节 60 分钟：10:30 / 11:30 / 14:00 / 15:00。"""
    if hhmm <= "10:30":
        return "10:30"
    if hhmm <= "11:30":
        return "11:30"
    if hhmm <= "14:00":
        return "14:00"
    return "15:00"


def _clock_bucket(hhmm: str, minutes: int) -> str:
    hh, mm = map(int, hhmm.split(":"))
    total = hh * 60 + mm
    # 通达信分钟 bar 时间为结束时刻；归到 floor 桶的结束标签
    if minutes <= 0:
        return hhmm
    floored = (total // minutes) * minutes
    if floored != total and total % minutes != 0:
        floored = ((total + minutes - 1) // minutes) * minutes
    # 使用 ceil-to-bucket-end：如 09:35→09:45 for 15m
    end = ((total + minutes - 1) // minutes) * minutes
    eh, em = divmod(end, 60)
    if eh >= 24:
        eh, em = 23, 59
    return f"{eh:02d}:{em:02d}"


def _resample_target(target: str) -> tuple[int, str]:
    value = str(target or "").strip().lower()
    if value in ("15m", "15min"):
        return 15, "15m"
    if value in ("30m", "30min"):
        return 30, "30m"
    if value in ("60m", "60min", "1h"):
        return 60, "60m"
    raise ValueError(f"不支持的重采样目标: {target!r}")


def _aggregate_minute_chunk(
    date: str, bucket: str, canon: str, chunk: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "date": date,
        "datetime": f"{date} {bucket}",
        "open": float(chunk[0]["open"]),
        "high": max(float(x["high"]) for x in chunk),
        "low": min(float(x["low"]) for x in chunk),
        "close": float(chunk[-1]["close"]),
        "volume": float(sum(float(x.get("volume") or 0) for x in chunk)),
        "amount": float(sum(float(x.get("amount") or 0) for x in chunk)),
        "period": canon,
    }


def resample_minutes(
    bars: list[dict[str, Any]],
    target: str,
) -> list[dict[str, Any]]:
    """将 1m/5m bars 重采样为 15m / 30m / 60m。"""
    step, canon = _resample_target(target)

    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    order: list[tuple[str, str]] = []
    for b in bars:
        dt = str(b.get("datetime") or "")
        if len(dt) < 16:
            continue
        date, hhmm = dt[:10], dt[11:16]
        if canon == "60m":
            bucket = _session_bucket_60m(hhmm)
        else:
            bucket = _clock_bucket(hhmm, step)
        key = (date, bucket)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(b)

    out: list[dict[str, Any]] = []
    for key in order:
        chunk = groups[key]
        if not chunk:
            continue
        date, bucket = key
        out.append(_aggregate_minute_chunk(date, bucket, canon, chunk))
    return out


def load_multi_tf_bars(
    code: str,
    *,
    vipdoc: str | Path | None = None,
    day_lookback: int = 180,
    include_1m: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """一次加载日线 + 5m 及重采样 15/30/60（可选 1m）。"""
    from datetime import date, timedelta

    end = date.today().isoformat()
    start_day = (date.today() - timedelta(days=max(day_lookback, 30))).isoformat()
    start_min = (date.today() - timedelta(days=120)).isoformat()

    day = read_day_bars(code, start_day, end, vipdoc=vipdoc)
    m5 = read_min_bars(code, start_min, end, period="5m", vipdoc=vipdoc)
    result: dict[str, list[dict[str, Any]]] = {
        "1d": day,
        "5m": m5,
        "15m": resample_minutes(m5, "15m") if m5 else [],
        "30m": resample_minutes(m5, "30m") if m5 else [],
        "60m": resample_minutes(m5, "60m") if m5 else [],
    }
    if include_1m:
        result["1m"] = read_min_bars(
            code, start_min, end, period="1m", vipdoc=vipdoc
        )
    return result


def read_day_bars_struct(
    code: str,
    start: str,
    end: str,
    *,
    vipdoc: str | Path | None = None,
) -> list[dict[str, Any]]:
    """纯 struct 解析 .day（无 tdxlocal 依赖）。"""
    import struct

    root = resolve_vipdoc_root(vipdoc)
    if not root.is_dir():
        raise FileNotFoundError(f"vipdoc 不存在: {root}")
    path = _resolve_day_file(root, code)
    if path is None:
        return []
    size = path.stat().st_size
    if size < 32:
        return []
    start_s, end_s = str(start)[:10], str(end)[:10]
    out: list[dict[str, Any]] = []
    with path.open("rb") as fh:
        for _ in range(size // 32):
            raw = fh.read(32)
            if len(raw) < 32:
                break
            d, o, h, low, c, amt, vol, _res = struct.unpack("<IIIIIfII", raw)
            if d < 19900101:
                continue
            date = _yyyymmdd_to_iso(d)
            if date < start_s or date > end_s:
                continue
            out.append({
                "date": date,
                "open": o / 100.0,
                "high": h / 100.0,
                "low": low / 100.0,
                "close": c / 100.0,
                "volume": float(vol),
                "amount": float(amt),
            })
    return out


def read_day_bars(
    code: str,
    start: str,
    end: str,
    *,
    vipdoc: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Read daily bars for ``code`` from vipdoc and filter ``[start, end]``.

    Prefer ``tdxlocal``；缺失时回退纯 struct 解析 ``.day``。
    """
    mod = _tdxdata_module()
    root = resolve_vipdoc_root(vipdoc)
    if not root.is_dir():
        raise FileNotFoundError(f"vipdoc 不存在: {root}")

    if mod is None:
        return read_day_bars_struct(code, start, end, vipdoc=root)

    symbol = _normalize_code(code)
    # VipdocStore.accepts 600519 or sh600519 via find_bar_file
    bare = "".join(ch for ch in symbol if ch.isdigit())
    store = mod.VipdocStore(str(root))
    try:
        raw = store.read(bare or symbol, "day")
    except FileNotFoundError:
        raw = store.read(symbol, "day")

    start_s, end_s = str(start)[:10], str(end)[:10]
    out: list[dict[str, Any]] = []
    for item in raw or []:
        row = day_bar_to_dict(item)
        if start_s <= row["date"] <= end_s:
            out.append(row)
    return out


def coverage_range(
    code: str, *, vipdoc: str | Path | None = None
) -> dict[str, Any]:
    """Return local vipdoc coverage for ``code`` (first/last date + count)."""
    mod = _tdxdata_module()
    root = resolve_vipdoc_root(vipdoc)
    if not root.is_dir():
        raise FileNotFoundError(f"vipdoc 不存在: {root}")

    symbol = _normalize_code(code)
    if mod is None:
        bars = read_day_bars_struct(code, "1990-01-01", "2099-12-31", vipdoc=root)
        if not bars:
            return {
                "ok": False,
                "code": symbol,
                "source": "tdx",
                "start": None,
                "end": None,
                "bars": 0,
                "error": "无日线数据",
            }
        return {
            "ok": True,
            "code": symbol,
            "source": "tdx",
            "start": bars[0]["date"],
            "end": bars[-1]["date"],
            "bars": len(bars),
            "adjust": "none",
            "vipdoc": str(root),
        }

    bare = "".join(ch for ch in symbol if ch.isdigit())
    store = mod.VipdocStore(str(root))
    try:
        raw = store.read(bare or symbol, "day")
    except FileNotFoundError:
        raw = store.read(symbol, "day")
    if not raw:
        return {
            "ok": False,
            "code": symbol,
            "source": "tdx",
            "start": None,
            "end": None,
            "bars": 0,
            "error": "无日线数据",
        }
    first = day_bar_to_dict(raw[0])["date"]
    last = day_bar_to_dict(raw[-1])["date"]
    return {
        "ok": True,
        "code": symbol,
        "source": "tdx",
        "start": first,
        "end": last,
        "bars": len(raw),
        "adjust": "none",
        "vipdoc": str(root),
    }


class TdxLocalProvider(DataProvider):
    """Offline Tongdaxin vipdoc reader. Prices are unadjusted (adjust=none)."""

    adjust: str = "none"

    def __init__(
        self,
        vipdoc: str | Path | None = None,
        *,
        min_interval_sec: float = 0.0,
    ):
        super().__init__(min_interval_sec=min_interval_sec)
        self.vipdoc = resolve_vipdoc_root(vipdoc)

    @property
    def provider_id(self) -> str:
        return "tdx"

    @property
    def provider_version(self) -> str:
        return "1.0.0"

    def is_available(self) -> bool:
        return self.vipdoc.is_dir()

    def fetch(
        self, code: str, start: str, end: str, *, period: str = "1d"
    ) -> ProviderResult:
        from ...db import now_shanghai

        self._throttle()
        request_time = now_shanghai()
        if period != "1d":
            raise ValueError(
                f"TdxLocalProvider 阶段一只支持 period='1d'（got {period!r}）"
            )
        bars: list[dict[str, Any]] = []
        error: str | None = None
        try:
            bars = read_day_bars(code, start, end, vipdoc=self.vipdoc)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            log.warning("[tdx] fetch failed code=%s: %s", code, error)

        request = ProviderRequest(
            provider_id=self.provider_id,
            provider_version=self.provider_version,
            request_time=request_time,
            response_time=now_shanghai(),
            coverage=f"{code} {start}~{end}",
            source="tdx_local",
            records=len(bars),
        )
        # Keep ProviderResult shape stable; empty bars signal miss upstream.
        _ = error
        return ProviderResult(bars=bars, request=request)


__all__ = [
    "DEFAULT_VIPDOC",
    "TdxLocalProvider",
    "coverage_range",
    "day_bar_to_dict",
    "load_multi_tf_bars",
    "read_day_bars",
    "read_day_bars_struct",
    "read_min_bars",
    "resample_minutes",
    "resolve_vipdoc_root",
]
