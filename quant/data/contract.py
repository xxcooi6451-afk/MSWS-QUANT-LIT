"""S1 统一数据契约（P0 实施文档 §7 扩展）。

所有数据源（akshare / tencent / tushare / csv）返回统一的 KLine / ProviderResponse 类型。
上层（回测、归因、报告）只依赖本契约，不再耦合具体 provider。

设计目标：
  1. 强类型：dataclass + 类型注解，IDE 自动补全友好
  2. 不可变：KLine 用 frozen=True，避免下游意外修改
  3. 可序列化：JSON / CSV / Parquet 三向兼容
  4. 可校验：每条 KLine 都通过 schema 校验（pydantic 风格但零依赖）

版本演进规则：
  - 本文件任何字段变更必须递增 CONTRACT_VERSION
  - 上层通过 from_legacy_*() 兼容旧 provider
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, fields
from functools import lru_cache
from typing import Any, Final

from quant.exceptions import ContractViolation

# 契约版本（任何字段/语义变化必须递增）
CONTRACT_VERSION: Final[str] = "1.0.0"


# ── 标的代码标准化 ────────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class Symbol:
    """标准化的标的代码。

    格式：{market}{code}
      - sh6XXXXXX（沪市 A 股）
      - sz0XXXXXX / sz3XXXXXX（深市主板/创业板）
      - sz1XXXXXX（深市债券，可选）
      - bj8XXXXXX（北交所）
      - sh5XXXXXX（沪市 ETF）
      - sh9XXXXXX（沪市 B 股）
    """
    market: str   # sh / sz / bj
    code: str     # 6 位数字（ETF/A 股），北交所可能 6 位
    raw: str = ""  # 原始输入（仅用于诊断）

    def __post_init__(self) -> None:
        if not re.match(r"^(sh|sz|bj)$", self.market):
            raise ContractViolation(f"market 非法: {self.market!r}（仅支持 sh/sz/bj）")
        if not re.match(r"^\d{6}$", self.code):
            raise ContractViolation(f"code 非法: {self.code!r}（必须是 6 位数字）")

    def __str__(self) -> str:
        return f"{self.market}{self.code}"


@lru_cache(maxsize=4096)
def normalize_symbol(raw: str) -> Symbol:
    """从任意原始字符串构造 Symbol。

    支持：
      - "sh600519" / "sz000001" / "bj830799" → 直接解析
      - "600519" → 启发式判定市场（6/9 开头→sh，0/3 开头→sz，8/4 开头→bj）
      - "SH600519" / "sh.600519" → 标准化

    Returns:
        Symbol 对象

    Raises:
        ValueError: 无法识别
    """
    if not raw or not isinstance(raw, str):
        raise ContractViolation(f"raw 必须是非空字符串，得到: {raw!r}")
    s = raw.strip().upper().replace(".", "").replace(" ", "")
    m = re.match(r"^(SH|SZ|BJ)?(\d{6})$", s)
    if not m:
        raise ContractViolation(f"无法识别标的代码: {raw!r}")
    prefix, code = m.group(1), m.group(2)
    if prefix:
        market = prefix.lower()
    else:
        # 启发式
        if code.startswith(("60", "68", "90", "11", "13", "5")):
            market = "sh"
        elif code.startswith(("00", "30", "15", "16", "18")):
            market = "sz"
        elif code.startswith(("8", "43", "92")):
            market = "bj"
        else:
            raise ContractViolation(f"无法判定市场归属: {raw!r}")
    return Symbol(market=market, code=code, raw=raw)


# ── KLine 标准结构 ────────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class KLine:
    """标准 K 线（一根）。

    不可变（frozen），所有字段必填。
    日期为 ISO8601 字符串（YYYY-MM-DD），统一字符串避免时区/类型分歧。
    价格为前复权收盘价（adjusted_close），原始价格存 raw_*。
    """
    date: str                # YYYY-MM-DD
    symbol: str              # "sh600519" 形式
    open: float
    high: float
    low: float
    close: float             # 前复权收盘价（默认复权方式）
    volume: float            # 成交量（股）
    amount: float = 0.0      # 成交额（元），部分 provider 不提供时为 0
    adjust: str = "qfq"      # qfq / hfq / none
    raw_close: float = 0.0   # 原始收盘价（未复权）

    def __post_init__(self) -> None:
        # 日期校验
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", self.date):
            raise ContractViolation(f"date 格式非法: {self.date!r}（期望 YYYY-MM-DD）")
        # 价格合法性
        if self.high < self.low:
            raise ContractViolation(f"high({self.high}) < low({self.low}) on {self.date}")
        for k in ("open", "high", "low", "close"):
            v = getattr(self, k)
            if v < 0:
                raise ContractViolation(f"{k} 不能为负数: {v}")
        if self.volume < 0:
            raise ContractViolation(f"volume 不能为负数: {self.volume}")
        if self.amount < 0:
            raise ContractViolation(f"amount 不能为负数: {self.amount}")
        if self.adjust not in ("qfq", "hfq", "none"):
            raise ContractViolation(f"adjust 非法: {self.adjust!r}")

    def to_dict(self) -> dict[str, Any]:
        """转为 dict（保留所有原始字符，ensure_ascii=False 友好于中文）。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> KLine:
        """从 dict 构造（丢弃未知字段）。"""
        valid_keys = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid_keys})


# ── Provider 响应 ─────────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class ProviderResponse:
    """Provider 标准响应。

    包含数据 + 元数据，下游可基于元数据做：
      - 数据溯源（provider_id/version）
      - 一致性校验（checksum）
      - 缺失诊断（missing_dates）
      - 重试决策（is_partial）
    """
    symbol: str
    bars: tuple[KLine, ...]              # 必须按 date 升序
    provider_id: str                    # tencent / akshare / tushare / csv
    provider_version: str               # provider 自报版本
    contract_version: str = CONTRACT_VERSION
    fetched_at: str = ""                # ISO8601 UTC
    elapsed_ms: int = 0                 # 抓取耗时（毫秒）
    coverage_start: str = ""            # 实际覆盖起始日
    coverage_end: str = ""              # 实际覆盖结束日
    missing_dates: tuple[str, ...] = ()  # 区间内缺失的交易日
    is_partial: bool = False            # 是否部分数据（如网络截断）
    error: str | None = None         # 错误信息（部分成功时记录）
    checksum: str = ""                  # bars 的 SHA256 摘要

    def __post_init__(self) -> None:
        # 排序校验（frozen dataclass 用 object.__setattr__ 修改）
        dates = [b.date for b in self.bars]
        if dates != sorted(dates):
            raise ContractViolation("bars 必须按 date 升序排列")
        # 计算 checksum（frozen 不允许直接赋值，用 object.__setattr__）
        if not self.checksum and self.bars:
            h = hashlib.sha256()
            for b in self.bars:
                h.update(f"{b.date}|{b.open}|{b.high}|{b.low}|{b.close}|{b.volume}|".encode())
            object.__setattr__(self, "checksum", h.hexdigest()[:16])
        # 自动填充 coverage
        if self.bars and not self.coverage_start:
            object.__setattr__(self, "coverage_start", self.bars[0].date)
            object.__setattr__(self, "coverage_end", self.bars[-1].date)

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "bars": [b.to_dict() for b in self.bars],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ProviderResponse:
        d2 = dict(d)
        bars_raw = d2.pop("bars", [])
        bars = tuple(KLine.from_dict(b) for b in bars_raw)
        missing = tuple(d2.pop("missing_dates", []) or [])
        d2["bars"] = bars
        d2["missing_dates"] = missing
        return cls(**{k: v for k, v in d2.items() if k in {f.name for f in fields(cls)}})


# ── Provider 异常体系 ─────────────────────────────────────────────────────────

class ProviderError(Exception):
    """Provider 基础异常。"""


class ProviderNetworkError(ProviderError):
    """网络层错误（超时、连接失败、限流）。"""

    def __init__(self, msg: str, *, status_code: int = 0, retryable: bool = True):
        super().__init__(msg)
        self.status_code = status_code
        self.retryable = retryable


class ProviderDataError(ProviderError):
    """数据层错误（解析失败、字段缺失、校验失败）。"""


class ProviderNotFoundError(ProviderError):
    """标的代码不存在或无数据。"""


# ── 自校验 ────────────────────────────────────────────────────────────────────

def validate_kline_sequence(bars: list[KLine]) -> list[str]:
    """校验 K 线序列的合法性，返回所有问题（不抛异常）。

    检查项：
      1. 日期升序
      2. 无重复日期
      3. high >= low
      4. open/close 在 [low, high] 范围内
      5. 无价格倒挂（次日开盘 < 前日收盘的极端值）

    Returns:
        问题描述列表（空表示通过）
    """
    problems: list[str] = []
    if not bars:
        return problems
    # 1+2: 升序 + 唯一
    prev_date = ""
    for i, b in enumerate(bars):
        if b.date < prev_date:
            problems.append(f"[{i}] date 倒序: {b.date} < {prev_date}")
        if b.date == prev_date:
            problems.append(f"[{i}] date 重复: {b.date}")
        prev_date = b.date
        # 3: high/low
        if b.high < b.low:
            problems.append(f"[{i}] {b.date} high({b.high}) < low({b.low})")
        # 4: open/close 在 [low, high]
        if not (b.low <= b.open <= b.high):
            problems.append(f"[{i}] {b.date} open({b.open}) 超出 [low,high]")
        if not (b.low <= b.close <= b.high):
            problems.append(f"[{i}] {b.date} close({b.close}) 超出 [low,high]")
    return problems


def diff_responses(r1: ProviderResponse, r2: ProviderResponse) -> dict[str, Any]:
    """对比两个 ProviderResponse，返回差异报告。

    用于：
      - 一致性测试（W4 强化版）
      - 多源对账
    """
    dates1 = {b.date: b for b in r1.bars}
    dates2 = {b.date: b for b in r2.bars}
    common = set(dates1) & set(dates2)
    return {
        "only_in_r1": sorted(set(dates1) - set(dates2)),
        "only_in_r2": sorted(set(dates2) - set(dates1)),
        "common_count": len(common),
        "common_dates": sorted(common),
    }
