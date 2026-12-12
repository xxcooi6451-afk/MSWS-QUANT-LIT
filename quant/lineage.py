"""IFC-R3 §3.13：RunLineage —— 回测运行的结构化血缘（不是散 ID）。

12 字段全列：parent_run_id / snapshot_id / universe_id / universe_version /
strategy_id / strategy_version / factor_run_id / experiment_id / hypothesis_id /
code_commit + run_id 自身 + created_at（注记）。
"""
from dataclasses import dataclass

from .db import now_shanghai  # 统一 Asia/Shanghai 时区


@dataclass(frozen=True)
class RunLineage:
    """结构化回测血缘。

    - parent_run_id：实验树（参数修改 / OOS 派生）
    - factor_run_id：上游因子回测（P1+ 才有）
    - experiment_id / hypothesis_id：研究/实验链路
    - created_at：显式传入（避免模块导入时间 vs 构造时间的歧义）

    Legacy run 所有这些字段统一为 None / 占位符（P0 范围内）。
    """
    run_id: str
    created_at: str                                           # ← 显式必填，无默认值
    parent_run_id: str | None = None
    snapshot_id: str = "LEGACY-ARCHIVE"
    universe_id: str = "LEGACY-ARCHIVE"
    universe_version: str = "UNKNOWN"
    strategy_id: str = "UNKNOWN"
    strategy_version: str = "legacy-v1"
    factor_run_id: str | None = None
    experiment_id: str | None = None
    hypothesis_id: str | None = None
    code_commit: str = "N/A"


def empty_lineage(run_id: str, *, created_at: str | None = None, **overrides) -> RunLineage:
    """构造 lineage。

    - run_id 必填
    - created_at 默认使用 now_shanghai()，显式传入可覆盖（用于从现有记录重建）
    - overrides 覆盖其他字段默认值
    """
    kwargs = {"run_id": run_id, "created_at": created_at or now_shanghai()}
    kwargs.update(overrides)
    return RunLineage(**kwargs)
