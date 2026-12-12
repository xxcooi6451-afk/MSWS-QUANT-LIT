"""P1 交易日历（A 股）—— PR-05b derive_available_time 的正式日历实现。

规则（上交所/深交所休市约定）：
  1. 周六、周日一律休市（调休补班的周末股市依然不开，无需 make-up 逻辑）；
  2. 法定节假日休市（内嵌 2019-2026 国务院公布放假日期；周末条目无害冗余）。

注入协议（与 pit_store.derive_available_time 对齐）：
  is_trading_day(d: date) -> bool
  next_trading_day(d: date) -> date   # 严格晚于 d（晚于观测量，不含自身）
  previous_trading_day(d: date) -> date

2027 年及以后：放假安排公布前仅按周末规则判断（误差集中在法定节假日），
可用 TradeCalendar(holidays=...) 或 from_json() 注入修正表。届时须更新
CN_HOLIDAYS 并在 logs/ 留变更记录。
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path


def _dates(*ranges: tuple[str, str]) -> set[str]:
    out: set[str] = set()
    for lo, hi in ranges:
        d = date.fromisoformat(lo)
        while d <= date.fromisoformat(hi):
            out.add(d.isoformat())
            d += timedelta(days=1)
    return out


# 2019-2026 法定节假日（国务院公布口径，含周末日期的完整区间）。
CN_HOLIDAYS: frozenset[str] = frozenset(_dates(
    # 2019
    ("2018-12-30", "2019-01-01"),  # 元旦
    ("2019-02-04", "2019-02-10"),  # 春节
    ("2019-04-05", "2019-04-05"),  # 清明
    ("2019-05-01", "2019-05-04"),  # 劳动节
    ("2019-06-07", "2019-06-07"),  # 端午
    ("2019-09-13", "2019-09-13"),  # 中秋
    ("2019-10-01", "2019-10-07"),  # 国庆
    # 2020
    ("2020-01-01", "2020-01-01"),
    ("2020-01-24", "2020-02-02"),  # 春节（含疫情延长）
    ("2020-04-04", "2020-04-06"),
    ("2020-05-01", "2020-05-05"),
    ("2020-06-25", "2020-06-27"),
    ("2020-10-01", "2020-10-08"),  # 国庆中秋
    # 2021
    ("2021-01-01", "2021-01-03"),
    ("2021-02-11", "2021-02-17"),
    ("2021-04-03", "2021-04-05"),
    ("2021-05-01", "2021-05-05"),
    ("2021-06-12", "2021-06-14"),
    ("2021-09-19", "2021-09-21"),
    ("2021-10-01", "2021-10-07"),
    # 2022
    ("2022-01-01", "2022-01-03"),
    ("2022-01-31", "2022-02-06"),
    ("2022-04-03", "2022-04-05"),
    ("2022-04-30", "2022-05-04"),
    ("2022-06-03", "2022-06-05"),
    ("2022-09-10", "2022-09-12"),
    ("2022-10-01", "2022-10-07"),
    # 2023
    ("2022-12-31", "2023-01-02"),
    ("2023-01-21", "2023-01-27"),
    ("2023-04-05", "2023-04-05"),
    ("2023-04-29", "2023-05-03"),
    ("2023-06-22", "2023-06-24"),
    ("2023-09-29", "2023-10-06"),
    # 2024
    ("2023-12-30", "2024-01-01"),
    ("2024-02-10", "2024-02-17"),
    ("2024-04-04", "2024-04-06"),
    ("2024-05-01", "2024-05-05"),
    ("2024-06-08", "2024-06-10"),
    ("2024-09-15", "2024-09-17"),
    ("2024-10-01", "2024-10-07"),
    # 2025
    ("2025-01-01", "2025-01-01"),
    ("2025-01-28", "2025-02-04"),
    ("2025-04-04", "2025-04-06"),
    ("2025-05-01", "2025-05-05"),
    ("2025-05-31", "2025-06-02"),
    ("2025-10-01", "2025-10-08"),
    # 2026（与 home/snapshot_worker/config.py 同源核对）
    ("2026-01-01", "2026-01-03"),
    ("2026-02-15", "2026-02-21"),
    ("2026-04-04", "2026-04-06"),
    ("2026-05-01", "2026-05-05"),
    ("2026-06-19", "2026-06-21"),
    ("2026-09-25", "2026-09-27"),
    ("2026-10-01", "2026-10-08"),
))


class TradeCalendar:
    """A 股交易日历。节假日集合可注入/覆盖，满足 pit_store 日历协议。"""

    def __init__(self, holidays: set[str] | frozenset[str] | None = None):
        self.holidays = frozenset(holidays) if holidays is not None else CN_HOLIDAYS

    @classmethod
    def from_json(cls, path: str | Path) -> TradeCalendar:
        """从 JSON 文件加载自定义节假日表：{"holidays": ["YYYY-MM-DD", ...]}。"""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls(set(data["holidays"]))

    def is_trading_day(self, d: date) -> bool:
        return d.weekday() < 5 and d.isoformat() not in self.holidays

    def next_trading_day(self, d: date) -> date:
        """严格晚于 d 的下一个交易日（PR-05b 协议口径）。"""
        d = d + timedelta(days=1)
        while not self.is_trading_day(d):
            d += timedelta(days=1)
        return d

    def previous_trading_day(self, d: date) -> date:
        """严格早于 d 的上一个交易日。"""
        d = d - timedelta(days=1)
        while not self.is_trading_day(d):
            d -= timedelta(days=1)
        return d


DEFAULT_CN_CALENDAR = TradeCalendar()
