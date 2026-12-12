"""bar 粒度约定（P2 Task1）。

bar 保持 dict 不被 dataclass 化；本模块只提供粒度校验与时间键解析。
"""
import re
from typing import Any, Final

VALID_GRANULARITIES: Final[tuple[str, ...]] = (
    "1d", "5m", "15m", "30m", "60m")

_BAR_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}(:\d{2})?$")


def normalize_bar_datetime(value: Any) -> str:
    """分钟 bar 的 datetime 键统一为 "YYYY-MM-DD HH:MM"（截掉秒）。

    非 "YYYY-MM-DD HH:MM[:SS]" 形态 raise ValueError（fail-fast）。
    """
    s = str(value or "").strip()
    if not _BAR_DATETIME_RE.match(s):
        raise ValueError(f"非法的分钟 bar datetime: {value!r}")
    return s[:16]


def validate_granularity(g: Any) -> str:
    g_str = str(g or "1d")
    if g_str not in VALID_GRANULARITIES:
        raise ValueError(
            f"不支持的 granularity: {g_str!r}（允许 {VALID_GRANULARITIES}）")
    return g_str


def is_intraday(granularity: str) -> bool:
    return validate_granularity(granularity) != "1d"


def bar_time(bar: dict[str, Any], granularity: str = "1d") -> str:
    """bar 的时间键：日线取 date；分钟取 datetime（缺失即 KeyError，fail-fast）。"""
    if is_intraday(granularity):
        return str(bar["datetime"])
    return str(bar["date"])
