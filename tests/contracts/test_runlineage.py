"""IFC-R3 §3.13：RunLineage 结构化血缘契约。

12 字段表 + BacktestContext 集成 + Legacy/V2 兼容矩阵。
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from quant.context import BacktestContext
from quant.lineage import RunLineage, empty_lineage
from quant.policies import CostPolicy, ExecutionPolicy

# ── 12 字段完整性 ─────────────────────────────────────────────────────────────

REQUIRED_FIELDS = {
    "run_id",
    "parent_run_id",
    "snapshot_id",
    "universe_id",
    "universe_version",
    "strategy_id",
    "strategy_version",
    "factor_run_id",
    "experiment_id",
    "hypothesis_id",
    "code_commit",
    "created_at",
}


class TestRunLineageSchema:
    """RunLineage 必须含 IFC §3.13 的全部字段。"""

    def test_all_required_fields_present(self):
        lineage = empty_lineage("BT-20260101-0001")
        assert REQUIRED_FIELDS.issubset(set(lineage.__dataclass_fields__)), (
            f"RunLineage 缺字段: "
            f"{REQUIRED_FIELDS - set(lineage.__dataclass_fields__)}"
        )

    def test_frozen_immutable(self):
        """RunLineage 是 frozen dataclass，禁止运行时修改。"""
        lineage = empty_lineage("BT-001")
        with pytest.raises(Exception):
            lineage.run_id = "BT-002"

    def test_minimal_construction(self):
        """仅传 run_id 即可构造（empty_lineage 工厂函数）；created_at 自动填充。"""
        lineage = empty_lineage("BT-MIN")
        assert lineage.run_id == "BT-MIN"
        assert lineage.created_at is not None
        assert len(lineage.created_at) > 0
        assert lineage.parent_run_id is None
        assert lineage.snapshot_id == "LEGACY-ARCHIVE"
        assert lineage.factor_run_id is None
        assert lineage.experiment_id is None
        assert lineage.hypothesis_id is None

    def test_empty_lineage_factory(self):
        """empty_lineage 工厂函数：run_id 必填，其余默认。"""
        lineage = empty_lineage("BT-FACTORY")
        assert lineage.run_id == "BT-FACTORY"
        assert lineage.created_at is not None
        assert lineage.parent_run_id is None

    def test_created_at_mandatory(self):
        """created_at 是显式必填字段（无默认值工厂），避免语义歧义。"""
        # 直接构造需显式传入 created_at
        lineage = RunLineage(run_id="BT-EXPLICIT", created_at="2026-01-01T00:00:00+08:00")
        assert lineage.created_at == "2026-01-01T00:00:00+08:00"


class TestRunLineageLegacyProfile:
    """Legacy run → Lineage 默认值（占位语义）。"""

    def test_legacy_snapshot_marker(self):
        """Legacy snapshot_id 标 LEGACY-ARCHIVE，不与 V2 SNAP- 冲突。"""
        lineage = RunLineage(run_id="legacy_001", created_at="2018-01-01T00:00:00+08:00")
        assert lineage.snapshot_id == "LEGACY-ARCHIVE"
        assert lineage.universe_id == "LEGACY-ARCHIVE"
        assert lineage.universe_version == "UNKNOWN"
        assert lineage.code_commit == "N/A"

    def test_legacy_has_no_experiment_metadata(self):
        """Legacy 时代无 experiment/hypothesis 概念，字段统一 None。"""
        lineage = RunLineage(run_id="legacy_002", created_at="2018-01-01T00:00:00+08:00")
        assert lineage.factor_run_id is None
        assert lineage.experiment_id is None
        assert lineage.hypothesis_id is None


class TestRunLineageV2Profile:
    """V2 run → Lineage 全部填真实值。"""

    def test_v2_real_snapshot(self):
        lineage = RunLineage(
            run_id="BT-20260101-0001",
            created_at="2026-01-01T12:00:00+08:00",
            parent_run_id=None,
            snapshot_id="SNAP-20260101-001",
            universe_id="A_SH",
            universe_version="2026-Q1",
            strategy_id="ma_cross",
            strategy_version="1.0.0",
            factor_run_id=None,
            experiment_id=None,
            hypothesis_id=None,
            code_commit="abc1234",
        )
        assert lineage.snapshot_id.startswith("SNAP-")
        assert lineage.code_commit != "N/A"

    def test_v2_with_experiment_tree(self):
        """派生 run 有 parent_run_id（P1+ 实验树场景）。"""
        lineage = RunLineage(
            run_id="BT-CHILD",
            created_at="2026-01-02T12:00:00+08:00",
            parent_run_id="BT-PARENT",
            snapshot_id="SNAP-20260101-001",
            universe_id="A_SH",
            universe_version="2026-Q1",
            strategy_id="ma_cross",
            strategy_version="1.0.1",
            experiment_id="EXP-001",
            hypothesis_id="HYP-042",
        )
        assert lineage.parent_run_id == "BT-PARENT"
        assert lineage.experiment_id == "EXP-001"
        assert lineage.hypothesis_id == "HYP-042"


# ── BacktestContext 集成 ─────────────────────────────────────────────────────

class TestBacktestContextHasLineage:
    """BacktestContext 必须包含 lineage 字段（IFC §4 白名单）。"""

    def test_context_accepts_lineage_field(self):
        lineage = RunLineage(
            run_id="BT-CONTEXT",
            created_at="2026-01-01T12:00:00+08:00",
            snapshot_id="SNAP-20260101-001",
            strategy_id="ma_cross",
        )
        cost = CostPolicy(fee_rate=0.0003, slippage_rate=0.001)
        exe = ExecutionPolicy(timing="next_open", delay_bars=1, max_wait_bars=10)
        ctx = BacktestContext(
            run_id="BT-CONTEXT",
            strategy_id="ma_cross",
            strategy_version="1.0.0",
            snapshot_id="SNAP-20260101-001",
            universe_id="A_SH",
            universe_version="2026-Q1",
            calendar_id="CN_A",
            timezone="Asia/Shanghai",
            start_date="2026-01-01",
            end_date="2026-12-31",
            execution_policy=exe,
            cost_policy=cost,
            random_seed=0,
            simulation_time="2026-01-01T15:00:00",
            data=None,
            lineage=lineage,
        )
        assert ctx.lineage == lineage
        assert ctx.lineage.run_id == "BT-CONTEXT"
        assert ctx.lineage.snapshot_id == "SNAP-20260101-001"

    def test_context_lineage_preserved_immutable(self):
        """BacktestContext frozen → lineage 不可被外部重写。"""
        lineage = RunLineage(run_id="BT-X", created_at="2026-01-01T12:00:00+08:00")
        cost = CostPolicy(fee_rate=0.0003, slippage_rate=0.001)
        exe = ExecutionPolicy(timing="next_open", delay_bars=1, max_wait_bars=10)
        ctx = BacktestContext(
            run_id="BT-X",
            strategy_id="ma",
            strategy_version="1",
            snapshot_id="SNAP",
            universe_id="A",
            universe_version="v1",
            calendar_id="CN_A",
            timezone="Asia/Shanghai",
            start_date="2026-01-01",
            end_date="2026-12-31",
            execution_policy=exe,
            cost_policy=cost,
            random_seed=0,
            simulation_time="2026-01-01T15:00:00",
            data=None,
            lineage=lineage,
        )
        with pytest.raises(Exception):
            ctx.lineage = RunLineage(run_id="BT-Y")
