"""数据准备模块：把 home/data/sectors/history/daily/ JSON 转换为 SnapshotManager 可接受的格式。

SnapshotManager.create() 期望的源目录结构：
  source_dir/
    market/daily.csv   ← date,open,close,high,low,volume + sector fields
    meta/security.csv ← code,name,listing_date,delisting_date,exchange
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .config import SECTORS_DIR


def daily_json_path(trade_date: str) -> Path:
    """返回指定交易日的 daily JSON 路径。"""
    # trade_date: "2026-09-10" → "20260910"
    date_str = trade_date.replace("-", "")
    return SECTORS_DIR / "history" / "daily" / f"{date_str}.json"


def _ensure_source_layout(work_dir: Path) -> tuple[Path, Path, Path]:
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    market_dir = work_dir / "market"
    market_dir.mkdir(exist_ok=True)
    meta_dir = work_dir / "meta"
    meta_dir.mkdir(exist_ok=True)
    return work_dir, market_dir, meta_dir


def _load_snapshot_items(trade_date: str) -> list[dict]:
    json_path = daily_json_path(trade_date)
    if not json_path.exists():
        raise FileNotFoundError(
            f"未找到 {trade_date} 的板块快照：{json_path}\n"
            "请先运行 home/update_sectors.py 采集，再执行 home/merge_daily.py --apply 合并"
        )

    with open(json_path, encoding="utf-8") as handle:
        snapshot = json.load(handle)
    items = snapshot.get("items", [])
    if not items:
        raise ValueError(f"{trade_date} 快照为空（items=[]）")
    return items


def _daily_row(trade_date: str, item: dict) -> list[object]:
    pct = float(item.get("pct", 0))
    close_price = 100.0 * (1 + pct / 100)
    open_price = close_price
    high_price = close_price * 1.005
    low_price = close_price * 0.995
    amount = float(item.get("amount", 0))
    return [
        trade_date,
        round(open_price, 4),
        round(close_price, 4),
        round(high_price, 4),
        round(low_price, 4),
        amount,
        item.get("code", ""),
        item.get("name", ""),
        item.get("type", ""),
        pct,
        amount,
        float(item.get("net_inflow", 0)),
        float(item.get("super_inflow", 0)),
        float(item.get("big_inflow", 0)),
        float(item.get("mid_inflow", 0)),
        float(item.get("small_inflow", 0)),
    ]


def _write_daily_csv(path: Path, trade_date: str, items: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "date", "open", "close", "high", "low", "volume",
            "code", "name", "type",
            "pct", "amount", "net_inflow",
            "super_inflow", "big_inflow", "mid_inflow", "small_inflow",
        ])
        for item in items:
            writer.writerow(_daily_row(trade_date, item))


def _write_security_csv(path: Path, items: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "code", "name", "listing_date", "delisting_date", "exchange"
        ])
        for item in items:
            writer.writerow([
                item.get("code", ""),
                item.get("name", ""),
                "2020-01-01",
                "",
                "SECTOR",
            ])


def prepare_source_dir(trade_date: str, work_dir: Path) -> Path:
    """为指定交易日准备 SnapshotManager.create() 可接受的源目录。"""
    source_dir, market_dir, meta_dir = _ensure_source_layout(work_dir)
    items = _load_snapshot_items(trade_date)
    _write_daily_csv(market_dir / "daily.csv", trade_date, items)
    _write_security_csv(meta_dir / "security.csv", items)
    return source_dir


def count_records(source_dir: Path) -> int:
    """统计源目录中的记录数（market/daily.csv 行数 - 1 表头）。"""
    daily_csv = source_dir / "market" / "daily.csv"
    if not daily_csv.exists():
        return 0
    with open(daily_csv, encoding="utf-8") as handle:
        return sum(1 for _ in handle) - 1
