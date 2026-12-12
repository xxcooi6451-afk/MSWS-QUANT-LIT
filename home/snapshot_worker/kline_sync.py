"""个股日K快照同步（P1 Task 4）。

对自选股清单逐标的拉取指定交易日的日K（经 DataFeed 多源），
每个标的写入一个独立快照：KL-{code}-{YYYYMMDD}。

设计要点：
  - feed 依赖注入：生产用 get_default_feed()，测试注入 stub（不联网）
  - 单标的异常不影响其余标的（ok / skip / fail 三分桶）
  - 幂等：同 code+date 已存在快照时记 skip，不视为失败
"""
from __future__ import annotations

import csv
import logging
import tempfile
from pathlib import Path

from quant.data.snapshot import SnapshotError

log = logging.getLogger(__name__)

_CSV_FIELDS = ("date", "open", "close", "high", "low", "volume")


def kline_snapshot_id(code: str, trade_date: str) -> str:
    """个股日K快照 ID：KL-{code}-{YYYYMMDD}。"""
    return f"KL-{code}-{trade_date.replace('-', '')}"


def _write_source_dir(bars: list[dict], dest: Path) -> Path:
    """把 bars 写成 SnapshotManager 要求的源目录（market/daily.csv）。"""
    market = dest / "market"
    market.mkdir(parents=True, exist_ok=True)
    with open(market / "daily.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(_CSV_FIELDS)
        for b in bars:
            writer.writerow([b.get(k, "") for k in _CSV_FIELDS])
    return dest


def sync_daily_klines(codes: list[str], trade_date: str, snapshot_mgr,
                      feed=None) -> dict:
    """同步个股日K到快照库。

    Args:
        codes: 股票代码列表（如 sh600519）
        trade_date: 交易日期 YYYY-MM-DD
        snapshot_mgr: SnapshotManager 实例
        feed: DataFeed 实例（None → get_default_feed()，测试注入 stub）

    Returns:
        {"ok": [...], "skip": [...], "fail": [...]}
    """
    if feed is None:
        from quant.data.provider import get_default_feed
        feed = get_default_feed()

    result: dict[str, list[str]] = {"ok": [], "skip": [], "fail": []}

    for code in codes:
        snap_id = kline_snapshot_id(code, trade_date)
        try:
            res = feed.get_klines(code, trade_date, trade_date)
            if not res.bars:
                log.info("[kline] %s 无数据，跳过", code)
                result["skip"].append(code)
                continue

            with tempfile.TemporaryDirectory(prefix="kl_src_") as tmp:
                source_dir = _write_source_dir(res.bars, Path(tmp) / snap_id)
                snapshot_mgr.create(
                    snapshot_id=snap_id,
                    source_dir=source_dir,
                    dataset_name="个股日K",
                    dataset_version=trade_date.replace("-", ""),
                    source=str(res.provider),
                    effective_start=trade_date,
                    effective_end=trade_date,
                    record_count=len(res.bars),
                )
            result["ok"].append(code)
            log.info("[kline] %s → %s（provider=%s, %d 条）",
                     code, snap_id, res.provider, len(res.bars))
        except SnapshotError as e:
            msg = str(e)
            if "已存在" in msg:
                # 幂等：当日已同步过，安静跳过
                log.info("[kline] %s 快照已存在 → skip", code)
                result["skip"].append(code)
            else:
                # 其他快照错误（源目录缺失/校验失败等）属异常 → fail
                log.warning("[kline] %s 快照写入失败：%s", code, e)
                result["fail"].append(code)
        except Exception as e:  # noqa: BLE001 — 单标的异常不得影响其余标的
            log.warning("[kline] %s 同步失败：%s", code, e)
            result["fail"].append(code)

    log.info("[kline] 同步完成：ok=%d skip=%d fail=%d",
             len(result["ok"]), len(result["skip"]), len(result["fail"]))
    return result
