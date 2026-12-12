"""阿尔法库本地接入适配（quant.factors.zoo_library）。

把 vendored 的官方四 zoo（见 quant.factors_zoo）封装成可供本项目因子层消费的
`compute(alpha_id, panel) -> DataFrame` 入口，并保留元数据索引。零网络请求。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from quant.factors_zoo import (
    compute_alpha,
    count_alphas,
    find_alpha,
    iter_alphas,
    list_alphas,
)

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "compute_alpha",
    "count_alphas",
    "find_alpha",
    "iter_alphas",
    "list_alphas",
    "zoo_names",
]

zoo_names: list[str] = ["academic", "alpha101", "gtja191", "qlib158"]


def get_meta(alpha_id: str) -> dict[str, Any]:
    """按 id 取 `__alpha_meta__`；未命中抛 KeyError。"""
    entry = find_alpha(alpha_id)
    if entry is None:
        raise KeyError(f"alpha not found: {alpha_id!r}")
    meta = entry.get("meta")
    if not isinstance(meta, dict):
        meta = {}
    return meta


def compute(alpha_id: str, panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """对给定 panel（{列: 宽表}）执行单个 alpha，返回因子值宽表。"""
    return compute_alpha(alpha_id, panel)
