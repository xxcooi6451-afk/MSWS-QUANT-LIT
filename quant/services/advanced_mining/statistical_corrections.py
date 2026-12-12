"""Statistical Corrections for Multiple Testing (FDR, Bonferroni, Holm).

自 2026-11-10 起本模块不再自带算法实现，统一委托给
``gp_v2.statistics.multiple_testing.MultipleTestingCorrector``，避免服务层与
主挖掘栈各持一套统计校正继续分叉（见 docs/audit/GP_DUPLICATION_AUDIT_2026.md）。

顺带修正一处统计口径错误：原 BH-FDR 实现是"按 p 升序逐步下降、首个不满足
即 break"，这是 step-down 而非 Benjamini-Hochberg 的 step-up 口径，会漏拒
真阳性；现由 gp_v2 的正确实现接管（含 adjusted p-value 的单调性修正）。

对外 API 与返回结构 ``(rejected: list[bool], threshold: float)`` 保持不变；
``threshold`` 语义为"本次实际被拒绝的 p 值上界"（无拒绝时回退为 alpha）。
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from quant.factors.mining.gp_v2.statistics.multiple_testing import (
    CorrectionMethod,
    MultipleTestingCorrector,
)

# 本模块方法名 → gp_v2 枚举（两边命名不同：fdr_bh vs bh_fdr）
_METHOD_MAP: dict[str, CorrectionMethod] = {
    "fdr_bh": CorrectionMethod.BH_FDR,
    "bh_fdr": CorrectionMethod.BH_FDR,
    "bonferroni": CorrectionMethod.BONFERRONI,
    "holm": CorrectionMethod.HOLM,
}


def _correct(
    p_values: Sequence[float] | None, method: str, alpha: float
) -> tuple[list[bool], float]:
    """统一入口：委托 gp_v2 校正器，返回 (rejected, threshold)。"""
    if p_values is None or len(p_values) == 0:
        return [], float(alpha)
    mapped = _METHOD_MAP.get(str(method).lower())
    if mapped is None:
        raise ValueError(f"Unknown correction method: {method}")
    values = [float(p) for p in p_values]
    result = MultipleTestingCorrector(alpha).correct(np.asarray(values), mapped)
    rejected = [bool(flag) for flag in result.rejected]
    rejected_p = [
        p for p, is_rejected in zip(values, rejected, strict=True) if is_rejected
    ]
    threshold = max(rejected_p) if rejected_p else float(alpha)
    return rejected, float(threshold)


def benjamini_hochberg_fdr(
    p_values: Sequence[float] | None, alpha: float = 0.05
) -> tuple[list[bool], float]:
    """Benjamini-Hochberg FDR（step-up）。

    Returns:
        (rejected: list of bool, threshold: float)
    """
    return _correct(p_values, "fdr_bh", alpha)


def bonferroni_correction(
    p_values: Sequence[float] | None, alpha: float = 0.05
) -> tuple[list[bool], float]:
    """Bonferroni correction。

    Returns:
        (rejected: list of bool, threshold: float)
    """
    return _correct(p_values, "bonferroni", alpha)


def holm_bonferroni_correction(
    p_values: Sequence[float] | None, alpha: float = 0.05
) -> tuple[list[bool], float]:
    """Holm-Bonferroni step-down correction。

    Returns:
        (rejected: list of bool, threshold: float)
    """
    return _correct(p_values, "holm", alpha)


def apply_multiple_testing_correction(
    p_values: Sequence[float] | None,
    method: str = "fdr_bh",
    alpha: float = 0.05,
) -> tuple[list[bool], float]:
    """按方法名应用多重检验校正。

    Args:
        p_values: 因子显著性检验得到的 p 值列表。
        method: ``fdr_bh`` / ``bh_fdr`` / ``bonferroni`` / ``holm``。
        alpha: 显著性水平。

    Returns:
        (rejected: list of bool, threshold: float)
    """
    return _correct(p_values, method, alpha)


__all__ = [
    "apply_multiple_testing_correction",
    "benjamini_hochberg_fdr",
    "bonferroni_correction",
    "holm_bonferroni_correction",
]
