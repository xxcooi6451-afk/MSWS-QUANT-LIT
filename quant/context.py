"""F09 BacktestContext：回测核心上下文（frozen）。

命名裁决：任务书字段 data_snapshot_id/start_time/end_time 在仓库中沿用
snapshot_id / start_date / end_date 兼容名（test_context_contract 白名单
与既有调用方一致），语义等价：start_date/end_date 承载起止时点，
核心对象禁止出现裸 `date` 字段（test_semantic_freeze 强制）。
"""
from dataclasses import dataclass

from .lineage import RunLineage
from .policies import CostPolicy, ExecutionPolicy, PriceLimitPolicy


@dataclass(frozen=True)
class BacktestContext:
    run_id: str
    strategy_id: str
    strategy_version: str
    snapshot_id: str
    universe_id: str
    universe_version: str
    calendar_id: str
    timezone: str
    start_date: str
    end_date: str
    execution_policy: ExecutionPolicy
    cost_policy: CostPolicy
    random_seed: int
    simulation_time: str
    data: object
    lineage: RunLineage  # IFC-R3 §3.13：结构化运行血缘
    price_limit_policy: PriceLimitPolicy | None = None
