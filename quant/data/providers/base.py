"""Shared provider contracts and runtime primitives."""

from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar, cast

from .._envfile import load_env_file as _load_env_file

_load_env_file()
log = logging.getLogger("quant.data.provider")


def _now_iso() -> str:
    from datetime import datetime
    return datetime.now().isoformat(timespec="seconds")


_T = TypeVar("_T")


class _Clock(Protocol):
    def monotonic(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...


def _dataframe_records(df: Any) -> list[dict[str, Any]]:
    if df is None or len(df) == 0:
        return []
    return list(df.to_dict("records"))


def _run_with_timeout(
    func: Callable[..., _T],
    timeout_sec: float,
    provider_name: str,
    *args: object,
    **kwargs: object,
) -> _T:
    result: dict[str, object] = {}
    done = threading.Event()

    def worker() -> None:
        try:
            result["value"] = func(*args, **kwargs)
        except BaseException as exc:
            result["error"] = exc
        finally:
            done.set()

    threading.Thread(target=worker, daemon=True).start()
    if not done.wait(timeout_sec):
        raise TimeoutError(f"{provider_name} request exceeded {timeout_sec}s")
    if "error" in result:
        error = result["error"]
        if isinstance(error, BaseException):
            raise error
        raise RuntimeError(f"{provider_name} returned an invalid error")
    return cast("_T", result["value"])


# ── Provider Record ────────────────────────────────────────────────────────────

@dataclass
class ProviderRequest:
    """Provider 每次取数的元数据记录。"""
    provider_id: str
    provider_version: str
    request_time: str           # ISO8601，请求发出时间
    response_time: str          # ISO8601，响应到达时间
    coverage: str              # 如 "sh600519 2018-01-01~2018-12-31"
    source: str                # 数据源标识（tencent / csv / wind / tushare）
    records: int = 0           # 返回记录数


# ── Provider Protocol ───────────────────────────────────────────────────────────

@dataclass
class ProviderResult:
    """Provider 返回结果。"""
    bars: list[dict[str, Any]]
    request: ProviderRequest


class DataProvider(ABC):
    """数据提供者抽象接口。"""

    # Adjustment method this provider produces (qfq/hfq/none).
    # DataFeed validates all active providers use the same value to
    # prevent price discontinuities when falling back between providers.
    adjust: str = "qfq"

    @staticmethod
    def _compat_time() -> _Clock:
        """Read the compatibility facade clock to preserve old monkeypatch semantics."""
        from quant.data import provider
        return cast("_Clock", provider.time)

    def __init__(self, min_interval_sec: float = 0.0):
        self.min_interval_sec = float(min_interval_sec)
        self.throttled_count = 0
        self._last_request_at: float | None = None

    def _throttle(self) -> None:
        """按 min_interval_sec 限速（P1 Task 5）。"""
        if self.min_interval_sec <= 0:
            return
        clock = self._compat_time()
        now = clock.monotonic()
        if self._last_request_at is not None:
            elapsed = now - self._last_request_at
            if elapsed < self.min_interval_sec:
                clock.sleep(self.min_interval_sec - elapsed)
                self.throttled_count += 1
        self._last_request_at = clock.monotonic()

    @property
    @abstractmethod
    def provider_id(self) -> str:
        """Provider 唯一标识。"""
        ...

    @property
    def provider_version(self) -> str:
        """Provider 版本。"""
        return "1.0.0"

    @abstractmethod
    def fetch(self, code: str, start: str, end: str, *,
              period: str = "1d") -> ProviderResult:
        """获取 K 线数据。period 为 bar 粒度（P2 Task1），默认 "1d" 行为不变。"""
        ...

    def close(self) -> None:
        """清理资源（可覆盖）。"""

    def is_available(self) -> bool:
        """Provider 是否可用（默认 True，子类可覆盖用于依赖检查）。"""
        return True
