"""A-share trading calendar and security-code helpers."""

from __future__ import annotations

from typing import Any


def _strip_market_prefix(code: str) -> str:
    """去掉 sh/sz/bj 前缀，返回 6 位纯代码。"""
    code = code.lower().strip()
    for prefix in ("sh", "sz", "bj"):
        if code.startswith(prefix):
            return code[len(prefix):]
    return code


def _detect_market(pure_code: str) -> str:
    """根据代码判断市场（SH/SZ/BJ）。"""
    if not pure_code or len(pure_code) < 6:
        return "SH"
    c = pure_code[0]
    if c in ("6", "5", "9"):
        return "SH"
    if c in ("4", "8"):
        return "BJ"
    return "SZ"


def _is_fund(pure_code: str) -> bool:
    """ETF/LOF/场内基金:SH 5 开头、SZ 15/16/18 开头;daily 接口不覆盖,
    需走 fund_daily(实测 2026-09-24 datahubco 支持,promax 不支持)。"""
    return (len(pure_code) == 6
            and (pure_code[0] == "5"
                 or pure_code[:2] in ("15", "16", "18")))


# ── 节假日（A 股交易日历） ──────────────────────────────────────────────

HARD_CODED_HOLIDAYS_2024 = {
    "2024-01-01",
    "2024-02-09", "2024-02-12", "2024-02-13", "2024-02-14", "2024-02-15",
    "2024-02-16",
    "2024-04-04", "2024-04-05",
    "2024-05-01", "2024-05-02", "2024-05-03",
    "2024-06-10",
    "2024-09-16", "2024-09-17",
    "2024-10-01", "2024-10-02", "2024-10-03", "2024-10-04", "2024-10-07",
}

HARD_CODED_HOLIDAYS_2025 = {
    "2025-01-01",
    "2025-01-28", "2025-01-29", "2025-01-30", "2025-01-31",
    "2025-02-03", "2025-02-04",
    "2025-04-04", "2025-04-05", "2025-04-06",
    "2025-05-01", "2025-05-02", "2025-05-05",
    "2025-05-31", "2025-06-02",
    "2025-10-01", "2025-10-02", "2025-10-03", "2025-10-06",
    "2025-10-07", "2025-10-08",
}

HARD_CODED_HOLIDAYS_2026 = {
    "2026-01-01", "2026-01-02",
    "2026-02-17", "2026-02-18", "2026-02-19", "2026-02-20",
    "2026-02-24", "2026-02-25",
    "2026-04-04", "2026-04-06",
    "2026-05-01", "2026-05-04", "2026-05-05",
    "2026-06-19",
    "2026-09-25", "2026-09-27",
    "2026-10-01", "2026-10-02", "2026-10-06", "2026-10-07", "2026-10-08",
}

ALL_HOLIDAYS = (HARD_CODED_HOLIDAYS_2024 | HARD_CODED_HOLIDAYS_2025
                | HARD_CODED_HOLIDAYS_2026)


def is_trading_day(date_str: str) -> bool:
    """判断 A 股交易日。"""
    from datetime import datetime
    try:
        d = datetime.strptime(date_str[:10], "%Y-%m-%d")
    except (ValueError, TypeError):
        return False
    if d.weekday() >= 5:
        return False
    return date_str[:10] not in ALL_HOLIDAYS


def filter_trading_days(bars: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """过滤 K 线列表，只保留交易日。"""
    return [b for b in bars if is_trading_day(b.get("date", ""))]
