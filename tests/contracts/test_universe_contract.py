"""IFC-R3 §3.2 / §3.3 / §1.3 + V2.1-P0 F08/F25：Universe 规则版引擎契约。

- get_members 时间参数必须语义明确（as_of / trading_date），禁止混用裸 date
- 今日成分回推历史 → 硬 FAIL（Survivorship 守卫）
- Universe 仅读快照（IFC §10）：不支持 mutate
- PR-06 F25：退市历史可回放 / 当前 Universe 不进历史 / DATA_MISSING≠SUSPENDED /
  UniverseVersion 缺失→UNKNOWN/FAIL / universe_version 必须入 BacktestRun
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from quant.universe import (
    Security,
    SecurityStatus,
    UniverseEngine,
    UniverseVersion,
    UniverseViolation,
)

SECURITIES = [
    Security(code="A", listing_date="2010-01-01", delisting_date="2018-06-30"),
    Security(code="B", listing_date="2010-01-01", delisting_date=None),
    Security(code="C", listing_date="2019-02-01", delisting_date=None),
    Security(code="D", listing_date="2010-01-01", delisting_date=None),
]


class TestUniverseRuleEngineBasics:
    """规则版 Universe 引擎：基础过滤。"""

    def test_delisted_filtered(self):
        """2018-06-30 退市的 A 在 2018-12-31 查询时不应出现。"""
        eng = UniverseEngine(SECURITIES, universe_id="A_SH", universe_version="1")
        members = eng.get_members(as_of="2018-12-31")
        assert "A" not in members
        assert "B" in members
        assert "C" not in members        # C 2019-02-01 才上市
        assert "D" in members

    def test_not_yet_listed_filtered(self):
        """2018-01-01 时 C（2019-02-01 上市）不可见。"""
        eng = UniverseEngine(SECURITIES)
        members = eng.get_members(as_of="2018-01-01")
        assert "C" not in members
        assert "A" in members             # A 当时未退市
        assert "B" in members

    def test_becomes_listed_after_listing_date(self):
        """2019-03-01 时 C 已上市，应出现。"""
        eng = UniverseEngine(SECURITIES)
        members = eng.get_members(as_of="2019-03-01")
        assert "C" in members
        assert "A" not in members         # 早已退市

    def test_explicit_exclusion(self):
        """显式排除名单优先于其它规则。"""
        eng = UniverseEngine(SECURITIES, excluded_codes=["D"])
        members = eng.get_members(as_of="2018-05-01")
        assert "D" not in members
        assert "A" in members             # A 还没退市

    def test_min_listing_days(self):
        """min_listing_days 过滤新股。"""
        eng = UniverseEngine(SECURITIES, min_listing_days=365)
        members_new = eng.get_members(as_of="2019-03-15")  # C 刚上市 ~12 天
        assert "C" not in members_new

    def test_listing_date_inclusive(self):
        """listing_date 当日即视为已上市。"""
        eng = UniverseEngine(SECURITIES)
        # C 在 2019-02-01 上市
        members_day0 = eng.get_members(as_of="2019-02-01")
        assert "C" in members_day0

    def test_delisting_date_inclusive(self):
        """delisting_date 当日即视为已退市。"""
        eng = UniverseEngine(SECURITIES)
        members = eng.get_members(as_of="2018-06-30")   # A 退市当天
        assert "A" not in members


class TestUniverseSemantics:
    """时间语义（IFC §1.3）：as_of 字符串明确语义。"""

    def test_as_of_typed_string(self):
        """get_members 接受 as_of 字符串且返回 tuple（锁定不可变返回物）。"""
        eng = UniverseEngine(SECURITIES)
        members = eng.get_members(as_of="2018-05-01")
        assert isinstance(members, tuple)

    def test_deterministic_for_same_date(self):
        """相同 as_of → 相同结果（幂等）。"""
        eng = UniverseEngine(SECURITIES)
        m1 = eng.get_members(as_of="2018-05-01")
        m2 = eng.get_members(as_of="2018-05-01")
        assert m1 == m2


class TestUniverseStatus:
    """SecurityMaster 状态查询（IFC §3.2），SecurityStatus 为 str Enum。"""

    def test_active_status(self):
        eng = UniverseEngine(SECURITIES)
        assert eng.get_status("B", "2018-05-01") == SecurityStatus.ACTIVE
        assert eng.get_status("B", "2018-05-01") == "ACTIVE"  # str Enum 兼容比较

    def test_delisted_status(self):
        eng = UniverseEngine(SECURITIES)
        assert eng.get_status("A", "2018-12-31") == SecurityStatus.DELISTED

    def test_not_yet_listed_status(self):
        eng = UniverseEngine(SECURITIES)
        assert eng.get_status("C", "2018-05-01") == SecurityStatus.NOT_LISTED

    def test_unknown_code(self):
        eng = UniverseEngine(SECURITIES)
        assert eng.get_status("ZZZZ", "2018-05-01") == SecurityStatus.UNKNOWN

    def test_status_pure_read(self):
        """get_status 是纯函数，不写入任何状态。"""
        eng = UniverseEngine(SECURITIES)
        for code in ("A", "B", "C", "D"):
            for date in ("2017-01-01", "2018-06-29", "2018-06-30",
                         "2019-03-01", "2020-01-01"):
                eng.get_status(code, date)
        assert eng.get_status("B", "2018-05-01") == SecurityStatus.ACTIVE


class TestUniverseSurvivorshipGuard:
    """Survivorship 防偷渡（IFC §3.3）。"""

    def test_current_snapshot_does_not_imply_historical_membership(self):
        """当前 ACTIVE 列表（B, D）不隐含它们在整个 2018 年都在。"""
        eng = UniverseEngine(SECURITIES)
        current_active = eng.get_members(as_of="2020-01-01")
        assert set(current_active) == {"B", "C", "D"}

        historical = eng.get_members(as_of="2018-05-01")
        assert "A" in historical

    def test_engine_carries_historical_metadata(self):
        """引擎构造时锁定 security 表快照。"""
        eng = UniverseEngine(SECURITIES)
        m_early = eng.get_members(as_of="2018-05-01")
        m_late = eng.get_members(as_of="2019-03-01")
        assert "A" in m_early
        assert "A" not in m_late


# ── PR-06 F25：五用契约 ─────────────────────────────────────────────────────

class TestUniverseF25:
    """任务书 §17 F25：退市历史可回放 / 当前 Universe 不进历史 /
    DATA_MISSING≠SUSPENDED / UniverseVersion 缺失→UNKNOWN/FAIL /
    universe_version 必须入 BacktestRun。"""

    def test_delisted_replayable_in_history(self):
        """退市股在历史 as_of 可回放：A 在退市前各时点均可见、退市后消失。"""
        eng = UniverseEngine(SECURITIES, universe_version="1")
        assert "A" in eng.get_members(as_of="2018-05-01")
        assert "A" not in eng.get_members(as_of="2018-06-30")
        assert "A" not in eng.get_members(as_of="2018-12-31")

    def test_current_universe_never_leaks_into_history(self):
        """当前成分 C 不得出现在其上市日之前的历史回放中。"""
        eng = UniverseEngine(SECURITIES)
        current = set(eng.get_members(as_of="2026-01-01"))
        assert "C" in current                     # C 在"当前"确为成员
        history = eng.get_members(as_of="2018-05-01")
        assert "C" not in history                 # 但历史回放不可见

    def test_data_missing_is_not_suspended(self):
        """缺数据 → DATA_MISSING，绝不自动推断为 SUSPENDED。"""
        eng = UniverseEngine(SECURITIES)
        assert eng.get_status("B", "2018-05-01", data_available=False) is SecurityStatus.DATA_MISSING
        assert eng.get_status("B", "2018-05-01", data_available=False) is not SecurityStatus.SUSPENDED
        # 不传 data_available 时不凭空造出 SUSPENDED
        assert eng.get_status("B", "2018-05-01") is SecurityStatus.ACTIVE
        assert eng.get_status("B", "2018-05-01") is not SecurityStatus.SUSPENDED

    def test_missing_universe_version_fails(self):
        """UniverseVersion 缺失 → 构造即 FAIL（UniverseViolation）。"""
        with pytest.raises(UniverseViolation, match="universe_version 缺失"):
            UniverseEngine(SECURITIES, universe_version="")
        with pytest.raises(UniverseViolation, match="universe_version 缺失"):
            UniverseEngine(SECURITIES, universe_version="   ")
        # 未知 code → UNKNOWN（与 FAIL 区分）
        eng = UniverseEngine(SECURITIES, universe_version="1")
        assert eng.get_status("NOPE", "2018-05-01") is SecurityStatus.UNKNOWN

    def test_universe_version_mismatch_fails(self):
        """显式请求其它版本 → FAIL（禁止跨版本回放）。"""
        eng = UniverseEngine(SECURITIES, universe_version="1")
        assert "B" in eng.get_members(as_of="2018-05-01")
        with pytest.raises(UniverseViolation, match="universe_version 错配"):
            eng.get_members(as_of="2018-05-01", universe_version="2")

    def test_universe_version_recorded_in_backtest_run(self):
        """universe_version 必须入 BacktestRunRecord（字段存在且可携带）。"""
        from quant.store import BacktestRunRecord  # noqa: E402

        eng = UniverseEngine(SECURITIES, universe_id="A_SH", universe_version="42")
        assert eng.version_info == UniverseVersion(
            universe_id="A_SH", universe_version="42",
            effective_from="0000-01-01", effective_to=None)
        rec = BacktestRunRecord(run_id="t1", universe_version=eng.universe_version)
        assert rec.universe_version == "42"
