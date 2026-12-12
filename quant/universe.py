"""IFC-R3 §3.2 / P0-04 §4：Universe 规则版引擎。

P0 唯一成分来源：security 表 + 显式排除名单。
输入数据固化在 snapshot 的 meta/security.csv，
禁止用当前股票列表回推历史（IFC §3.3 Survivorship）。

universe_member 表（P0 文档 §3.1）P0 仅建不填——
规则版引擎是 P0 唯一成分来源，member 表留给 P1 导入外部指数成分。

性能说明：
  P0 单标的（~200 bars）O(N×days) 遍历足够快（~500 次比较）。
  扩至沪深全市场（5000 股 × 243 天 = 120 万次）建议改为：
    1. securities 按 listing_date 升序分组，用 bisect 区间查询代替全量遍历
    2. 或预建 "listing_date → [codes]" 索引（区间索引）
  扩市场前务必补 O(ln N) 版本并通过 test_universe_performance_benchmark。
"""
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from .common.errors import SurvivorshipViolation


@dataclass(frozen=True)
class Security:
    """证券生命周期记录（IFC §3.2 SecurityMaster 子集）。"""
    code: str
    listing_date: str                                      # YYYY-MM-DD（裸字符串在此层 OK）
    delisting_date: str | None = None    # None = 当前仍上市
    name: str = ""


class SecurityStatus(StrEnum):
    """SecurityMaster 状态枚举（任务书 §5 F08 / IFC §3.2）。
    - ACTIVE：上市中、当前可交易
    - SUSPENDED / DELISTED / NOT_LISTED / DATA_MISSING / UNKNOWN

    注意：日线缺 bar ≠ 停牌（SUSPENDED），由 ExecutionEngine 判定；
    Universe 层只允许把"应上市但无数据"标为 DATA_MISSING，
    不得把 DATA_MISSING 当 SUSPENDED 回写 SecurityMaster。
    """
    ACTIVE = "ACTIVE"
    SUSPENDED = "SUSPENDED"
    DELISTED = "DELISTED"
    NOT_LISTED = "NOT_LISTED"
    DATA_MISSING = "DATA_MISSING"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class UniverseVersion:
    """Universe 版本元数据（任务书 §5 F08）。"""
    universe_id: str
    universe_version: str
    effective_from: str
    effective_to: str | None = None
    membership_source: str = "security_table_rules"


@dataclass(frozen=True)
class UniverseMembership:
    """Universe 成员资格元数据（IFC §3.2）。"""
    universe_id: str
    universe_version: str
    effective_date: str
    remove_date: str | None = None


@dataclass(frozen=True)
class UniverseView:
    """某 trading_date 上的宇宙视图。"""
    trading_date: str
    members: list[str]


class UniverseViolation(SurvivorshipViolation):
    """Universe 违反 Survivorship / 时间语义时抛出（不可降级）。"""


class UniverseEngine:
    """规则版 Universe 引擎（P0-04 §4）。

    入参：security 表 + 显式排除名单 + universe_id/version。
    接口：get_members(trading_date) ——
    返回该 trading_date 当下应纳入回测的成分股代码列表。
    """

    def __init__(self,
                 securities: Iterable[Security],
                 *,
                 universe_id: str = "A_SH_DEFAULT",
                 universe_version: str = "1",
                 universe_effective_from: str = "0000-01-01",
                 excluded_codes: Iterable[str] = (),
                 min_listing_days: int = 0):
        if not universe_version or not str(universe_version).strip():
            # F25：UniverseVersion 缺失 → FAIL（不可降级为 UNKNOWN 后继续跑）
            raise UniverseViolation(
                f"universe_version 缺失（universe_id={universe_id}）："
                "BacktestRun 必须携带确定宇宙版本"
            )
        # 排序固化索引：按 listing_date 升序，便于二分/范围扫描
        self._securities = sorted(securities, key=lambda s: s.code)
        self.universe_id = universe_id
        self.universe_version = universe_version
        self._excluded = set(excluded_codes)
        self._min_listing_days = min_listing_days
        self._version_info = UniverseVersion(
            universe_id=universe_id,
            universe_version=universe_version,
            effective_from=universe_effective_from,
            effective_to=None,
        )

    @property
    def version_info(self) -> UniverseVersion:
        """当前引擎锁定的 UniverseVersion 元数据。"""
        return self._version_info

    def get_members(self, *,
                    as_of: str,
                    universe_version: str | None = None) -> tuple[str, ...]:
        """返回 as_of 当日应纳入的成分股代码元组（任务书 §5 F08 签名）。

        参数语义：as_of 为 YYYY-MM-DD 字符串（trading_date），禁止混用裸 date。
        universe_version 传 None → 使用引擎锁定的版本；显式传且与锁定版本
        不同 → UniverseViolation（版本错配即 FAIL，防止用未来成分回放历史）。

        过滤规则（IFC §3.2 / P0-04 §4）：
          1. listing_date <= as_of（已上市）
          2. delisting_date 为空 或 delisting_date > as_of（未退市）
          3. 不在显式排除名单
          4. 已上市满 min_listing_days（可选，默认 0）
        """
        if universe_version is not None and universe_version != self.universe_version:
            raise UniverseViolation(
                f"universe_version 错配：请求 {universe_version} ≠ "
                f"引擎锁定 {self.universe_version}（禁止跨版本回放）"
            )
        out = []
        for s in self._securities:
            if s.code in self._excluded:
                continue
            if s.listing_date > as_of:
                continue                                                  # 1. 未上市
            if s.delisting_date is not None and s.delisting_date <= as_of:
                continue                                                  # 2. 已退市
            # 3. min_listing_days 检查（粗略按日计算）
            if self._min_listing_days > 0:
                days = _days_between(s.listing_date, as_of)
                if days < self._min_listing_days:
                    continue
            out.append(s.code)
        return tuple(out)

    def get_status(self, code: str, as_of: str,
                   *, data_available: bool | None = None) -> SecurityStatus:
        """查询某 code 在 as_of 的状态（IFC §3.2 SecurityMaster，任务书 §5 F08）。

        data_available=None → 仅按生命周期推断；
        data_available=False 且生命周期正常 → DATA_MISSING（绝不回标 SUSPENDED）。
        """
        for s in self._securities:
            if s.code != code:
                continue
            if s.listing_date > as_of:
                return SecurityStatus.NOT_LISTED
            if s.delisting_date is not None and s.delisting_date <= as_of:
                return SecurityStatus.DELISTED
            if data_available is False:
                return SecurityStatus.DATA_MISSING
            return SecurityStatus.ACTIVE
        return SecurityStatus.UNKNOWN


def _days_between(start: str, end: str) -> int:
    """粗略日数差（YYYY-MM-DD 字符串），用于 min_listing_days。"""
    from datetime import date
    s = date.fromisoformat(start)
    e = date.fromisoformat(end)
    return (e - s).days
