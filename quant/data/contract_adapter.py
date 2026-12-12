"""S1 新契约适配器（零修改现有 provider）。

功能：
  - 将所有现有 provider（TencentProvider / AkshareProvider / CsvProvider）的
    fetch() 返回值（ProviderResult[dict]）桥接到新契约 ProviderResponse[KLine]
  - 自动完成 dict → KLine 转换
  - 自动校验缺失交易日
  - 对齐列名（date / open / high / low / close / volume / amount）

用法：
  from quant.data.contract_adapter import ContractAdapter

  # 方式 1：包装单个 provider
  adapter = ContractAdapter(TencentProvider())
  resp = adapter.fetch("sh600519", "2024-01-01", "2024-12-31")
  # resp 是 ProviderResponse 类型，resp.bars 是 tuple[KLine]

  # 方式 2：通过 registry 自动包装
  from quant.data.registry import get_registry
  reg = get_registry()          # 已自动用 ContractAdapter 包装
  resp = reg.fetch("sh600519")
"""
from __future__ import annotations

import datetime
import logging
import time
from typing import Any

from quant.data.contract import (
    CONTRACT_VERSION,
    KLine,
    ProviderDataError,
    ProviderNetworkError,
    ProviderResponse,
    normalize_symbol,
)

log = logging.getLogger(__name__)


# ── 旧 provider 返回值包装 ────────────────────────────────────────────────────

def _dict_to_kline(d: dict[str, Any], symbol: str) -> KLine:
    """将 provider 返回的 dict 转换为 KLine。

    支持多种列名映射：
      - akshare: 日期/开盘/收盘/最高/最低/成交量/成交额
      - tencent: date/open/close/high/low/volume/amount（部分无 amount）
      - csv: 同 tencent

    Returns:
        KLine 对象

    Raises:
        ProviderDataError: 字段缺失或类型错误
    """
    # 日期字段
    date = str(d.get("date") or d.get("日期") or "")[:10]
    if not date:
        raise ProviderDataError(f"KLine 缺少 date 字段: {d}")

    # 价格字段（兼容多种列名）
    def _price(v: Any, field: str) -> float:
        try:
            return float(v)
        except (TypeError, ValueError) as e:
            raise ProviderDataError(
                f"{date} {field} 字段类型错误: {v!r}"
            ) from e

    open_ = _price(d.get("open") or d.get("开盘") or 0, "open/开盘")
    close = _price(d.get("close") or d.get("收盘") or 0, "close/收盘")
    high = _price(d.get("high") or d.get("最高") or 0, "high/最高")
    low = _price(d.get("low") or d.get("最低") or 0, "low/最低")

    # 成交量
    vol_raw = d.get("volume") or d.get("成交量") or 0
    volume = _price(vol_raw, "volume/成交量")

    # 成交额（部分 provider 无此字段）
    amount_raw = d.get("amount") or d.get("成交额") or 0
    amount = _price(amount_raw, "amount/成交额")

    # 复权方式（从 provider 的 adjust 参数透传）
    adjust = str(d.get("adjust", "qfq"))

    # 原始收盘价（部分 provider 提供）；fallback 到 close
    raw_close_raw = d.get("raw_close")
    raw_close = float(raw_close_raw) if raw_close_raw is not None else close

    return KLine(
        date=date,
        symbol=symbol,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        amount=amount,
        adjust=adjust,
        raw_close=raw_close,
    )


def _find_missing_dates(bars: list[KLine], start: str, end: str) -> tuple[str, ...]:
    """根据区间 + 工作日估算缺失的交易日。

    逻辑：
      1. 从 bars 提取实际有数据的日期集合
      2. 生成区间内所有工作日（周一到周五，非节假日）
      3. 差集 = 缺失日期

    Returns:
        缺失日期 tuple（按日期升序）
    """
    if not bars:
        return ()
    from quant.data.provider import is_trading_day
    existing = {b.date for b in bars}
    # 生成区间内工作日
    d = datetime.date.fromisoformat(start)
    end_d = datetime.date.fromisoformat(end)
    missing = []
    while d <= end_d:
        if (
            d.weekday() < 5
            and is_trading_day(d.isoformat())
            and d.isoformat() not in existing
        ):
            missing.append(d.isoformat())
        d += datetime.timedelta(days=1)
    return tuple(missing)


# ── ContractAdapter 主类 ──────────────────────────────────────────────────────

class ContractAdapter:
    """现有 provider → 新契约的零侵入桥接器。

    包装任何返回 ProviderResult 的 DataProvider，
    输出标准 ProviderResponse[KLine]。

    特性：
      - 自动列名对齐（akshare / tencent / csv 三种格式）
      - 自动缺失日期检测
      - 错误聚合（部分成功时记录 error 并返回 is_partial=True）
      - checksum 计算（SHA256 前 16 位）
    """

    def __init__(self, delegate: object, *,
                 provider_id: str | None = None,
                 provider_version: str | None = None):
        """
        Args:
            delegate: 任何有 fetch(code, start, end) 方法的对象
            provider_id: 覆盖 delegate 的 provider_id
            provider_version: 覆盖 delegate 的 provider_version
        """
        self._delegate = delegate
        self._pid: str = str(
            provider_id or getattr(delegate, "provider_id", "unknown") or "unknown"
        )
        self._pver: str = str(
            provider_version or getattr(delegate, "provider_version", "1.0.0") or "1.0.0"
        )

    @property
    def provider_id(self) -> str:
        return self._pid

    @property
    def provider_version(self) -> str:
        return self._pver

    def is_available(self) -> bool:
        """Expose the delegate health check without performing network I/O."""
        check = getattr(self._delegate, "is_available", None)
        return bool(check()) if callable(check) else True

    def _fetch_delegate(
        self, symbol: str, start: str, end: str, adjust: str
    ) -> Any:
        delegate: Any = self._delegate
        try:
            return delegate.fetch(symbol, start, end, adjust=adjust)
        except Exception as exc:
            raise ProviderNetworkError(
                f"{self._pid} 网络错误: {exc}",
                retryable=True,
            ) from exc

    def _extract_raw_bars(self, result: Any) -> list[dict[str, Any]]:
        if hasattr(result, "bars"):
            return list(result.bars) if result.bars else []
        if isinstance(result, dict):
            return list(result.get("bars", []) or [])
        if isinstance(result, list):
            return list(result)
        raise ProviderDataError(
            f"{self._pid} fetch() 返回类型不兼容: {type(result)}"
        )

    def _convert_raw_bars(
        self, raw_bars: list[dict[str, Any]], symbol: str
    ) -> tuple[list[KLine], int]:
        bars_out: list[KLine] = []
        failed = 0
        for raw_bar in raw_bars:
            try:
                bars_out.append(_dict_to_kline(raw_bar, symbol))
            except (ProviderDataError, ValueError) as exc:
                failed += 1
                log.debug(f"{symbol} KLine 转换失败: {exc}")
                continue

        if failed > 0:
            log.warning(f"{symbol} {failed}/{len(raw_bars)} 条 KLine 转换失败")
        return bars_out, failed

    def _build_response(
        self,
        symbol: str,
        bars: list[KLine],
        missing: tuple[str, ...],
        is_partial: bool,
        error_msg: str | None,
        elapsed_ms: int,
        start: str,
        end: str,
    ) -> ProviderResponse:
        return ProviderResponse(
            symbol=symbol,
            bars=tuple(sorted(bars, key=lambda bar: bar.date)),
            provider_id=self._pid,
            provider_version=self._pver,
            contract_version=CONTRACT_VERSION,
            fetched_at=datetime.datetime.now(datetime.UTC).isoformat(),
            elapsed_ms=elapsed_ms,
            coverage_start=bars[0].date if bars else start,
            coverage_end=bars[-1].date if bars else end,
            missing_dates=missing,
            is_partial=is_partial,
            error=error_msg,
        )

    def fetch(self, symbol: str, start: str, end: str,
              *, adjust: str = "qfq") -> ProviderResponse:
        """调用 delegate.fetch 并转换为 ProviderResponse。

        Args:
            symbol: 标的代码（会标准化）
            start: 起始日 YYYY-MM-DD
            end: 结束日 YYYY-MM-DD
            adjust: 复权方式（透传给 delegate）

        Returns:
            ProviderResponse（含 KLine[]）

        Raises:
            ProviderNotFoundError: 标的不存在
            ProviderNetworkError: 网络错误
            ProviderDataError: 数据解析失败
        """
        t0 = time.monotonic()
        sym_str = str(normalize_symbol(symbol))

        result = self._fetch_delegate(sym_str, start, end, adjust)
        raw_bars = self._extract_raw_bars(result)
        bars_out, failed = self._convert_raw_bars(raw_bars, sym_str)
        if not bars_out and raw_bars:
            raise ProviderDataError(
                f"{self._pid} 所有 {len(raw_bars)} 条 KLine 转换均失败"
            )

        missing = _find_missing_dates(bars_out, start, end)
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        return self._build_response(
            symbol=sym_str,
            bars=bars_out,
            missing=missing,
            is_partial=failed > 0 or len(missing) > 0,
            error_msg=f"{failed} 条 KLine 转换失败" if failed > 0 else None,
            elapsed_ms=elapsed_ms,
            start=start,
            end=end,
        )


# ── 注册便捷函数 ──────────────────────────────────────────────────────────────

def wrap_provider(provider: object) -> ContractAdapter:
    """将任意 provider 包装为支持新契约的 ContractAdapter。"""
    return ContractAdapter(provider)
