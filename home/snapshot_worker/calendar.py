"""交易日历（A 股）。

简单实现：硬编码 2026 年节假日 + 周末判断。
P1 替换为 akshare.tool_trade_date_hist_sina()。
"""
from __future__ import annotations

from datetime import datetime, timedelta

from .config import is_holiday


def is_trading_day(d: datetime | None = None) -> bool:
    """判断给定日期是否为 A 股交易日。

    规则：
      1. 不是周末（周一~周五）
      2. 不在硬编码节假日列表内
    """
    d = d or datetime.now()
    if d.weekday() >= 5:      # 周六=5，周日=6
        return False
    if is_holiday(d.strftime("%Y-%m-%d")):
        return False
    return True


def next_trading_day(d: datetime) -> datetime:
    """返回给定日期的下一个交易日（含自身若是交易日）。"""
    while not is_trading_day(d):
        d += timedelta(days=1)
    return d


def previous_trading_day(d: datetime) -> datetime:
    """返回给定日期的上一个交易日（含自身若是交易日）。"""
    while not is_trading_day(d):
        d -= timedelta(days=1)
    return d


def today_str() -> str:
    """返回今日 YYYY-MM-DD 格式（系统时区）。"""
    return datetime.now().strftime("%Y-%m-%d")


def snapshot_id_for(d: datetime) -> str:
    """生成 snapshot_id 字符串：SNAP-YYYYMMDD-001。

    当前简化版：固定 -001 后缀（每日只创建一份快照）。
    P1 升级：-001/-002/-003（同一日多次补充采集）。
    """
    return f"SNAP-{d.strftime('%Y%m%d')}-001"
