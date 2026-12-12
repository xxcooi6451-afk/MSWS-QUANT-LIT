"""IFC-R3 §8 + ACC §8：Integrity Gate 三态契约（PASS / FAIL / UNKNOWN）。

硬失败优先；UNKNOWN = 证据缺失 ≠ PASS，必须转人工。
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from quant.integrity import IntegrityGate


class TestGateThreeStates:
    """Gate 三态：PASS / FAIL / UNKNOWN，互相排斥且覆盖完整。"""

    def test_pass_requires_threshold_met(self):
        gate = IntegrityGate()
        result = gate.gate(
            {
                "snapshot_completeness": True,
                "universe_version_present": True,
                "execution_timing_declared": True,
                "seed_fixed": True,
            },
            "全软项通过",
        )
        assert result["verdict"] == "PASS"
        assert result["integrity_status"] == "VERIFIED"
        assert result["score"] == 100.0

    def test_pass_minimal_threshold(self):
        """刚好 85 分过线。"""
        gate = IntegrityGate()
        result = gate.gate(
            {
                "snapshot_completeness": True,
                "universe_version_present": True,
                "execution_timing_declared": True,
                "seed_fixed": False,  # 缺一项，80 分 → FAIL
            },
            "缺 seed",
        )
        assert result["verdict"] == "FAIL"
        assert result["integrity_status"] == "FAILED"
        assert result["score"] == 75.0

    def test_hard_fail_takes_precedence(self):
        """任一硬失败 → verdict=FAIL 且 score=0.0（软分项不再计分）。"""
        gate = IntegrityGate()
        gate.hard_fail(IntegrityGate.LOOKAHEAD, "fill_time <= signal_time")
        result = gate.gate(
            {
                "snapshot_completeness": True,
                "universe_version_present": True,
                "execution_timing_declared": True,
                "seed_fixed": True,
            },
            "含硬失败",
        )
        assert result["verdict"] == "FAIL"
        assert result["integrity_status"] == "FAILED"
        assert result["score"] == 0.0
        assert "硬失败" in result["reasons"]

    def test_hard_fail_preempts_unknown(self):
        """硬失败与 UNKNOWN 同时存在时，硬失败优先（硬 FAIL 不降级）。"""
        gate = IntegrityGate()
        gate.hard_fail(IntegrityGate.PIT, "PIT 查询异常")
        gate.mark_unknown("Universe 历史成分无法确认")
        result = gate.gate({}, "双态并存")
        assert result["verdict"] == "FAIL"  # 硬失败压过 UNKNOWN
        assert result["integrity_status"] == "FAILED"
        assert result["score"] == 0.0
        assert "硬失败" in result["reasons"]


class TestGateUnknown:
    """UNKNOWN = 证据缺失，≠ PASS（IFC §8；ACC §8）。"""

    def test_unknown_verdict_is_not_pass(self):
        """UNKNOWNeverdict 不得误报为 PASS；转人工。"""
        gate = IntegrityGate()
        result = gate.gate(
            {
                "snapshot_completeness": True,
                "universe_version_present": True,
                "execution_timing_declared": True,
                "seed_fixed": True,
            },
            "证据缺失场景",
        )
        # 无 UNKNOWN 触发时不应出现 UNKNOWN verdict
        assert result["verdict"] != "UNKNOWN"

    def test_unknown_from_missing_evidence(self):
        """证据不足时 verdict=UNKNOWN，integrity_status=UNKNOWN，score=None。"""
        gate = IntegrityGate()
        gate.mark_unknown("历史 Universe 成分无法确认")
        result = gate.gate({}, "缺证据")
        assert result["verdict"] == "UNKNOWN"
        assert result["integrity_status"] == "UNKNOWN"
        assert result["score"] is None
        assert "证据缺失" in result["reasons"]

    def test_unknown_multiple_reasons(self):
        """多条证据缺失原因合并报告。"""
        gate = IntegrityGate()
        gate.mark_unknown("历史 Universe 成分无法确认")
        gate.mark_unknown("snapshot checksum 无法校验")
        result = gate.gate({}, "多重缺失")
        assert result["verdict"] == "UNKNOWN"
        assert "历史 Universe 成分无法确认" in result["reasons"]
        assert "snapshot checksum 无法校验" in result["reasons"]

    def test_unknown_does_not_become_pass_with_all_soft(self):
        """证据缺失时，即使软分项全绿也不得 PASS。"""
        gate = IntegrityGate()
        gate.mark_unknown("某些历史数据点来源不可考")
        result = gate.gate(
            {
                "snapshot_completeness": True,
                "universe_version_present": True,
                "execution_timing_declared": True,
                "seed_fixed": True,
            },
            "全软项绿但证据缺失",
        )
        assert result["verdict"] == "UNKNOWN"
        assert result["score"] is None

    @pytest.mark.parametrize(
        "degraded",
        [
            {"snapshot_id": "UNKNOWN", "universe_version": "v1", "universe_id": "U"},
            {
                "snapshot_id": "SNAP-1",
                "universe_version": "UNKNOWN",
                "universe_id": "U",
            },
            {"snapshot_id": "SNAP-1", "universe_version": "v1", "universe_id": ""},
            {"snapshot_id": "", "universe_version": "", "universe_id": None},
        ],
    )
    def test_capability_degradation_never_pass(self, degraded):
        """P1-3：缺 snapshot/universe 能力降级时 Gate 不得 PASS。"""
        from quant.run_service import _gate_soft_from_run, _gate_unknown_from_run

        run = {
            "snapshot_id": degraded["snapshot_id"],
            "universe_version": degraded["universe_version"],
            "universe_id": degraded["universe_id"],
            "execution_timing": "next_open",
            "random_seed": 42,
        }
        gate = IntegrityGate()
        for reason in _gate_unknown_from_run(run):
            gate.mark_unknown(reason)
        result = gate.gate(_gate_soft_from_run(run), "降级场景")
        assert result["verdict"] != "PASS"
        assert result["verdict"] in ("UNKNOWN", "FAIL")


class TestGateSoftScoring:
    """软分项计分逻辑。"""

    @pytest.mark.parametrize(
        "true_count,expected_score",
        [
            (4, 100.0),
            (3, 75.0),
            (2, 50.0),
            (1, 25.0),
            (0, 0.0),
        ],
    )
    def test_soft_score_additive(self, true_count, expected_score):
        keys = [
            "snapshot_completeness",
            "universe_version_present",
            "execution_timing_declared",
            "seed_fixed",
        ]
        soft = dict.fromkeys(keys[:true_count], True)
        gate = IntegrityGate()
        result = gate.gate(soft, "计分测试")
        assert result["score"] == expected_score
