"""quant/data/local_download.py

本地数据下载 + 无偏差核验工具。

背景：回测要求"数据先落到本地、离线运行"。本模块把联网取数 → 落盘为
可迁移快照 → 逐项核验"与请求无偏差"串起来，输出结构化核验报告。

设计要点：
  - 取数走 DataFeed 多源回退（rds / rds_promax / akshare / tushare / tencent），
    不新起网络逻辑
  - 落盘复用 SnapshotManager.create()：纯 CSV + manifest.json + checksum.sha256，
    布局 data/snapshots/{snapshot_id}/，任何 CSV/tushare 兼容客户端可读（跨端通用）。
    日线写 market/daily.csv；分钟线(5m/15m/30m/60m)写 market/{granularity}.csv
  - 无偏差核验分三层：
      1) 目录校验和：SnapshotManager.verify()，SHA-256 全程不可篡改
      2) 交易日完整性：对比请求区间内的交易日历，检出缺天/漏取（防上游 202 抖动）
      3) 抽样交叉抽查：用另一独立数据源对部分交易日二次拉取，对比 OHLC 数值
  - 幂等：同 snapshot_id 已存在时可选覆盖（force）或报错（默认）
"""

from __future__ import annotations

import csv
import logging
import shutil
import tempfile
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from ..data.bars import is_intraday, validate_granularity
from ..data.snapshot import SnapshotError, SnapshotManager
from ..store.trade_calendar import DEFAULT_CN_CALENDAR

log = logging.getLogger(__name__)

_MAX_MISMATCH_REPORT = 20


@dataclass(frozen=True)
class DownloadConfig:
    """download_and_verify() 的默认配置（校准值收敛此一处，可整体替换）。

    调用方可通过 download_and_verify(config=...) 传入自定义配置；也可以单独传
    某项参数覆盖对应配置项（单项参数优先）。以下为四组可调项：
      - period/adjust：取数粒度与复权方式
      - force：同 snapshot_id 已存在时是否覆盖
      - drop_auction_bar：分钟线下是否丢弃每交易日 09:30 的"集合竞价扁 bar"
      - crosscheck_size/tolerance/max_missing：抽样交叉抽查的规模、OHLC 数值容差、
        以及"整日备用源取数失败"（上游瞬时抖动）的容忍天数
    """

    period: str = "1d"
    adjust: str = "qfq"
    force: bool = False
    drop_auction_bar: bool = True
    crosscheck_size: int = 3
    crosscheck_tolerance: float = 0.01
    crosscheck_max_missing: int = 1


DEFAULT_DOWNLOAD_CONFIG = DownloadConfig()

_DAILY_FIELDS = ("date", "open", "close", "high", "low", "volume")
_INTRADAY_FIELDS = ("date", "datetime", "open", "close", "high", "low", "volume")


def _sanitize(code: str) -> str:
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in code)


def snapshot_id_for(code: str, period: str, start: str, end: str) -> str:
    """生成快照 ID：DL-{code}-{period}-{start}-{end}（日期去横线）。"""
    return (
        f"DL-{_sanitize(code)}-{period}-{start.replace('-', '')}-{end.replace('-', '')}"
    )


def _bar_key(bar: dict[str, Any], period: str) -> str:
    return bar["datetime"] if is_intraday(period) else str(bar["date"])


def _bar_date(bar: dict[str, Any], period: str) -> str:
    return _bar_key(bar, period)[:10]


def _expected_trading_days(calendar: Any, start: str, end: str) -> list[str]:
    d0 = date.fromisoformat(start)
    d1 = date.fromisoformat(end)
    out: list[str] = []
    d = d0
    while d <= d1:
        if calendar.is_trading_day(d):
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def _evenly_sample(items: list[str], n: int) -> list[str]:
    """均匀抽取 n 个样本（含首尾），n>=len 时全量返回。"""
    items = sorted(items)
    if n <= 0:
        return []
    if len(items) <= n:
        return items
    step = (len(items) - 1) / (n - 1) if n > 1 else 0.0
    idx = sorted({round(i * step) for i in range(n)})
    return [items[i] for i in idx]


def _write_market_source(bars: list[dict[str, Any]], dest: Path, period: str) -> Path:
    market = dest / "market"
    market.mkdir(parents=True, exist_ok=True)
    fields = _INTRADAY_FIELDS if is_intraday(period) else _DAILY_FIELDS
    fname = f"{period}.csv" if is_intraday(period) else "daily.csv"
    with (market / fname).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for b in bars:
            writer.writerow([b.get(k, "") for k in fields])
    return dest


def _drop_auction_bars(bars: list[dict[str, Any]], period: str) -> list[dict[str, Any]]:
    """分钟线下丢弃每交易日 09:30 的"集合竞价扁 bar"（OHLC 全等值）。

    rds(datahubco) 每交易日输出 17 根 bar，比标准 16 根多出一根 09:30 全等值
    集合竞价 bar，使真实交易桶整体后移一格（首交易桶标 09:45）。此处按
    "时间=09:30 且 open==close==high==low"判定并剔除，使主源对齐标准 16 bar/日，
    消除交叉抽查在 09:30/09:45 的系统性偏差。日线不受影响。
    """
    if not is_intraday(period):
        return bars
    out = []
    for b in bars:
        t = str(b.get("datetime", ""))
        if (
            len(t) >= 16
            and t[11:16] == "09:30"
            and b.get("open") == b.get("close")
            and b.get("high") == b.get("low")
            and b.get("open") == b.get("high")
        ):
            continue
        out.append(b)
    return out


def _check_completeness(
    bars: list[dict[str, Any]], calendar: Any, start: str, end: str, period: str
) -> dict[str, Any]:
    actual = sorted({_bar_date(b, period) for b in bars})
    expected = _expected_trading_days(calendar, start, end)
    missing = [d for d in expected if d not in actual]
    extra = [d for d in actual if d < start or d > end]
    return {
        "expected_trading_days": len(expected),
        "actual_records": len(actual),
        "missing": missing,
        "extra": extra,
        "ok": not missing and not extra,
    }


def _rel_diff(pv: float, av: float, tolerance: float) -> tuple[float, bool]:
    if pv == av:
        return 0.0, True
    if pv == 0:
        return (float("inf") if av != 0 else 0.0), av == 0
    rel = abs(av - pv) / abs(pv)
    return rel, rel <= tolerance


def _build_crosscheck_feed(primary_provider: str) -> Any:
    """构建独立数据源 feed：把非 primary 的源排前，primary 兜底最后。

    这样对同一区间二次拉取时优先走另一个 RDS/源实例，实现"交叉"。
    """
    from ..data.provider import DataFeed, FeedConfig

    preferred = (
        "rds_promax" if primary_provider == "rds" else "rds",
        "tencent",
        "akshare",
        "tushare",
    )
    order = [p for p in preferred if p != primary_provider]
    order.append(primary_provider)
    return DataFeed(config=FeedConfig(providers=tuple(order)))


def _empty_crosscheck_result(
    enabled: bool, max_missing: int | None = None
) -> dict[str, Any]:
    result = {
        "enabled": enabled,
        "checked_bars": 0,
        "missing_days": 0,
        "mismatch_count": 0,
        "mismatches": [],
        "ok": True,
    }
    if max_missing is not None:
        result["max_missing_days"] = max_missing
    return result


def _record_crosscheck_mismatch(
    mismatches: list[dict[str, Any]], item: dict[str, Any]
) -> None:
    if len(mismatches) < _MAX_MISMATCH_REPORT:
        mismatches.append(item)


def _compare_crosscheck_bar(
    day: str,
    key: str,
    primary_bar: dict[str, Any],
    alternate_bar: dict[str, Any],
    tolerance: float,
    mismatches: list[dict[str, Any]],
) -> int:
    mismatch_count = 0
    for field in ("open", "close", "high", "low"):
        pv = float(primary_bar.get(field) or 0) if primary_bar.get(field) else 0.0
        av = float(alternate_bar.get(field) or 0) if alternate_bar.get(field) else 0.0
        rel, ok = _rel_diff(pv, av, tolerance)
        if ok:
            continue
        mismatch_count += 1
        _record_crosscheck_mismatch(
            mismatches,
            {
                "date": day,
                "key": key,
                "field": field,
                "primary": pv,
                "alt": av,
                "rel_diff": round(rel, 6) if rel != float("inf") else None,
            },
        )
    return mismatch_count


def _crosscheck_day(
    code: str,
    period: str,
    day: str,
    primary_by_key: dict[str, dict[str, Any]],
    crosscheck_feed: Any,
    tolerance: float,
    mismatches: list[dict[str, Any]],
) -> tuple[str, int, int, int]:
    res = crosscheck_feed.get_klines(code, day, day, period=period)
    keys = sorted(key for key in primary_by_key if key.startswith(day))
    alternate_by_key = {_bar_key(bar, period): bar for bar in res.bars}
    if not any(key in alternate_by_key for key in keys):
        # 整个抽样日备用源无数据（如上游瞬时抖动整日取数失败）
        _record_crosscheck_mismatch(
            mismatches,
            {"date": day, "reason": "day_missing", "primary_bars": len(keys)},
        )
        return res.provider or "", 0, 0, 1

    checked_bars = 0
    mismatch_bars = 0
    for key in keys:
        primary_bar = primary_by_key[key]
        alternate_bar = alternate_by_key.get(key)
        if alternate_bar is None:
            mismatch_bars += 1
            _record_crosscheck_mismatch(
                mismatches, {"date": day, "key": key, "reason": "alt_missing"}
            )
            continue
        checked_bars += 1
        mismatch_bars += _compare_crosscheck_bar(
            day, key, primary_bar, alternate_bar, tolerance, mismatches
        )
    return res.provider or "", checked_bars, mismatch_bars, 0


def _crosscheck(
    code: str,
    period: str,
    primary_bars: list[dict[str, Any]],
    crosscheck_feed: Any,
    size: int,
    tolerance: float,
    max_missing: int,
) -> dict[str, Any]:
    if size <= 0:
        return _empty_crosscheck_result(enabled=False)

    primary_by_key = {_bar_key(bar, period): bar for bar in primary_bars}
    days = sorted({_bar_date(bar, period) for bar in primary_bars})
    if not days:
        result = _empty_crosscheck_result(enabled=True, max_missing=max_missing)
        result["crosscheck_provider"] = ""
        return result

    sample = _evenly_sample(days, size)
    checked_bars = 0
    mismatch_bars = 0
    missing_days = 0
    mismatches: list[dict[str, Any]] = []
    alternate_provider = ""

    for day in sample:
        provider, day_checked, day_mismatches, day_missing = _crosscheck_day(
            code, period, day, primary_by_key, crosscheck_feed, tolerance, mismatches
        )
        alternate_provider = provider or alternate_provider
        checked_bars += day_checked
        mismatch_bars += day_mismatches
        missing_days += day_missing

    return {
        "enabled": True,
        "tolerance": tolerance,
        "crosscheck_provider": alternate_provider,
        "sample_dates": sample,
        "checked_bars": checked_bars,
        "missing_days": missing_days,
        "max_missing_days": max_missing,
        "mismatch_count": mismatch_bars,
        "mismatches": mismatches,
        "ok": mismatch_bars == 0 and missing_days <= max_missing,
    }


@dataclass(frozen=True)
class _DownloadSettings:
    period: str
    adjust: str
    force: bool
    drop_auction_bar: bool
    crosscheck_size: int
    crosscheck_tolerance: float
    crosscheck_max_missing: int


def _resolve_download_settings(
    config: Any,
    period: str | None,
    adjust: str | None,
    force: bool | None,
    drop_auction_bar: bool | None,
    crosscheck_size: int | None,
    crosscheck_tolerance: float | None,
    crosscheck_max_missing: int | None,
) -> _DownloadSettings:
    cfg = config or DEFAULT_DOWNLOAD_CONFIG
    return _DownloadSettings(
        period=validate_granularity(period or cfg.period),
        adjust=adjust or cfg.adjust,
        force=cfg.force if force is None else force,
        drop_auction_bar=(
            cfg.drop_auction_bar if drop_auction_bar is None else drop_auction_bar
        ),
        crosscheck_size=(
            cfg.crosscheck_size if crosscheck_size is None else crosscheck_size
        ),
        crosscheck_tolerance=(
            cfg.crosscheck_tolerance
            if crosscheck_tolerance is None
            else crosscheck_tolerance
        ),
        crosscheck_max_missing=(
            cfg.crosscheck_max_missing
            if crosscheck_max_missing is None
            else crosscheck_max_missing
        ),
    )


def _fetch_delivery_bars(
    feed: Any, code: str, start: str, end: str, settings: _DownloadSettings
) -> tuple[Any, list[dict[str, Any]]]:
    result = feed.get_klines(code, start, end, period=settings.period)
    if not result.bars:
        raise SnapshotError(
            f"下载无数据（{code} {start}~{end} {settings.period}），"
            f"provider={result.provider or 'N/A'}"
        )
    bars = (
        _drop_auction_bars(result.bars, settings.period)
        if settings.drop_auction_bar
        else result.bars
    )
    return result, bars


def _prepare_snapshot_destination(
    mgr: SnapshotManager, snapshot_id: str, force: bool
) -> None:
    if not mgr.path(snapshot_id).exists():
        return
    if not force:
        raise SnapshotError(f"快照已存在: {snapshot_id}（force=True 可覆盖）")
    shutil.rmtree(mgr.path(snapshot_id))


def _write_and_verify_snapshot(
    mgr: SnapshotManager,
    bars: list[dict[str, Any]],
    snapshot_id: str,
    period: str,
    provider: str,
    effective_start: str,
    effective_end: str,
) -> bool:
    with tempfile.TemporaryDirectory(prefix="dl_src_") as tmp:
        source_dir = _write_market_source(bars, Path(tmp) / snapshot_id, period)
        mgr.create(
            snapshot_id=snapshot_id,
            source_dir=source_dir,
            dataset_name="本地回测"
            + ("日线" if not is_intraday(period) else f"{period}线"),
            dataset_version=f"{effective_start}_{effective_end}",
            source=provider,
            effective_start=effective_start,
            effective_end=effective_end,
            record_count=len(bars),
            granularity=period,
        )
    try:
        mgr.verify(snapshot_id)
    except SnapshotError:
        return False
    else:
        return True


def _crosscheck_delivery(
    code: str,
    period: str,
    bars: list[dict[str, Any]],
    primary_provider: str,
    crosscheck_feed: Any,
    settings: _DownloadSettings,
) -> dict[str, Any]:
    cc_feed = crosscheck_feed
    if cc_feed is None and settings.crosscheck_size > 0:
        cc_feed = _build_crosscheck_feed(primary_provider)
    result = _crosscheck(
        code,
        period,
        bars,
        cc_feed,
        settings.crosscheck_size,
        settings.crosscheck_tolerance,
        settings.crosscheck_max_missing,
    )
    result["independent"] = result.get("crosscheck_provider") != primary_provider
    return result


def _delivery_report(
    snap_id: str,
    mgr: SnapshotManager,
    code: str,
    start: str,
    end: str,
    settings: _DownloadSettings,
    result: Any,
    bars: list[dict[str, Any]],
    effective_start: str,
    effective_end: str,
    completeness: dict[str, Any],
    crosscheck: dict[str, Any],
    checksum_verified: bool,
) -> dict[str, Any]:
    return {
        "snapshot_id": snap_id,
        "path": str(mgr.path(snap_id)),
        "root": str(mgr.root),
        "request": {
            "code": code,
            "start": start,
            "end": end,
            "period": settings.period,
            "adjust": settings.adjust,
        },
        "delivered": {
            "provider": result.provider,
            "records": len(bars),
            "first_date": effective_start,
            "last_date": effective_end,
            "fallback_used": result.fallback_used,
        },
        "completeness": completeness,
        "crosscheck": crosscheck,
        "checksum_verified": checksum_verified,
    }


def download_and_verify(
    code: str,
    start: str,
    end: str,
    *,
    config: DownloadConfig | None = None,
    period: str | None = None,
    adjust: str | None = None,
    snapshot_id: str | None = None,
    snapshot_root: str | Path | None = None,
    feed: Any = None,
    calendar: Any = None,
    force: bool | None = None,
    drop_auction_bar: bool | None = None,
    crosscheck_feed: Any = None,
    crosscheck_size: int | None = None,
    crosscheck_tolerance: float | None = None,
    crosscheck_max_missing: int | None = None,
) -> dict[str, Any]:
    """Download bars into a portable snapshot and verify delivery.

    Call-specific arguments override ``config``. ``feed`` and ``crosscheck_feed``
    are injectable for offline tests. Missing data and an existing snapshot without
    ``force`` raise ``SnapshotError``. The report contains request, delivery,
    completeness, crosscheck, and checksum-verification fields.
    """
    from ..data.provider import get_default_feed

    settings = _resolve_download_settings(
        config,
        period,
        adjust,
        force,
        drop_auction_bar,
        crosscheck_size,
        crosscheck_tolerance,
        crosscheck_max_missing,
    )

    feed = feed or get_default_feed()
    cal = calendar or DEFAULT_CN_CALENDAR
    res, bars = _fetch_delivery_bars(feed, code, start, end, settings)

    snap_id = snapshot_id or snapshot_id_for(code, settings.period, start, end)
    mgr = SnapshotManager(root=snapshot_root)
    _prepare_snapshot_destination(mgr, snap_id, settings.force)

    dates = sorted({_bar_date(b, settings.period) for b in bars})
    effective_start = min(dates)
    effective_end = max(dates)

    checksum_verified = _write_and_verify_snapshot(
        mgr,
        bars,
        snap_id,
        settings.period,
        res.provider,
        effective_start,
        effective_end,
    )

    completeness = _check_completeness(bars, cal, start, end, settings.period)
    crosscheck = _crosscheck_delivery(
        code, settings.period, bars, res.provider, crosscheck_feed, settings
    )

    return _delivery_report(
        snap_id, mgr, code, start, end, settings, res, bars,
        effective_start, effective_end, completeness, crosscheck,
        checksum_verified,
    )
