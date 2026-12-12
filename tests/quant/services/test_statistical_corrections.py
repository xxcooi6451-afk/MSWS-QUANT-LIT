"""B 栈统计校正已收敛到 gp_v2：验证等价性与 BH 语义修复。

背景：B 原实现自带 BH/Bonferroni/Holm（见 GP_DUPLICATION_AUDIT_2026），
其中 BH 是逐步下降且首个不满足即停止，并非 step-up 口径，会漏拒真阳性。
现统一委托 gp_v2 的 MultipleTestingCorrector，本文件锁定等价性与修复结果。
"""
from __future__ import annotations

import numpy as np
import pytest

from quant.factors.mining.gp_v2.statistics.multiple_testing import (
    CorrectionMethod,
    MultipleTestingCorrector,
)
from quant.services.advanced_mining import statistical_corrections as sc

P_VALUES = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]


def _gp_v2(p_values, method, alpha=0.05):
    result = MultipleTestingCorrector(alpha).correct(
        np.asarray(p_values, dtype=float), method)
    return [bool(x) for x in result.rejected]


class TestEquivalenceWithGpV2:
    def test_bh_matches_gp_v2(self):
        got, _ = sc.benjamini_hochberg_fdr(P_VALUES, 0.05)
        assert got == _gp_v2(P_VALUES, CorrectionMethod.BH_FDR)

    def test_bonferroni_matches_gp_v2(self):
        got, _ = sc.bonferroni_correction(P_VALUES, 0.05)
        assert got == _gp_v2(P_VALUES, CorrectionMethod.BONFERRONI)

    def test_holm_matches_gp_v2(self):
        got, _ = sc.holm_bonferroni_correction(P_VALUES, 0.05)
        assert got == _gp_v2(P_VALUES, CorrectionMethod.HOLM)

    def test_method_aliases_agree(self):
        a, _ = sc.apply_multiple_testing_correction(P_VALUES, "fdr_bh")
        b, _ = sc.apply_multiple_testing_correction(P_VALUES, "bh_fdr")
        assert a == b


class TestBhSemanticsFix:
    def test_step_up_rejects_all_when_largest_passes(self):
        # 真 BH：最大 p 满足 k*alpha/n 时前面全部拒绝；
        # 旧 step-down 实现在此只拒绝 1 个。
        p = [0.001, 0.04, 0.045]
        rejected, _ = sc.benjamini_hochberg_fdr(p, 0.05)
        assert rejected == [True, True, True]

    def test_none_rejected_when_smallest_fails(self):
        rejected, threshold = sc.benjamini_hochberg_fdr([0.5, 0.6, 0.7], 0.05)
        assert rejected == [False, False, False]
        assert threshold == pytest.approx(0.05)

    def test_threshold_is_largest_rejected_p(self):
        rejected, threshold = sc.benjamini_hochberg_fdr([0.001, 0.002], 0.05)
        assert rejected == [True, True]
        assert threshold == pytest.approx(0.002)


class TestBonferroniHolmBasics:
    def test_bonferroni_scales_alpha_by_n(self):
        rejected, _ = sc.bonferroni_correction([0.01, 0.02, 0.03], 0.05)
        assert rejected == [True, False, False]

    def test_holm_is_less_conservative_than_bonferroni(self):
        p = [0.006, 0.012, 0.019, 0.04]
        bonf, _ = sc.bonferroni_correction(p, 0.05)
        holm, _ = sc.holm_bonferroni_correction(p, 0.05)
        assert sum(holm) >= sum(bonf)


class TestEdgeCases:
    def test_empty_returns_alpha(self):
        assert sc.apply_multiple_testing_correction([], "fdr_bh", 0.05) == ([], 0.05)

    def test_none_returns_alpha(self):
        assert sc.benjamini_hochberg_fdr(None, 0.1) == ([], 0.1)

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError, match="Unknown correction method"):
            sc.apply_multiple_testing_correction([0.01], "nope")

    def test_rejected_length_matches_input(self):
        rejected, _ = sc.apply_multiple_testing_correction(P_VALUES)
        assert len(rejected) == len(P_VALUES)
