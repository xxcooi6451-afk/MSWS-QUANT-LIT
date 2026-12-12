"""UMP 主裁接入组合引擎风控链（作为 ``RiskPlugin``）。

引擎的 ``RiskContext`` 只带当前 bar，因此特征在回测前用
:func:`quant.ump.dataset.build_feature_table` 预计算，插件按
``(security_id, date)`` 查表裁决。缺失特征时放行（fail-open）——裁判是
增益层，不承担兜底风控（兜底由 PositionCap/DrawdownGate 负责）。
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from quant.portfolio.risk import (
    OrderIntent,
    RiskContext,
    RiskDecision,
    RiskPlugin,
)

if TYPE_CHECKING:
    from .main import UmpMain


class UmpRiskPlugin(RiskPlugin):
    """把训练好的主裁挂到风控链上。"""

    name = "ump_main"

    def __init__(self, model: UmpMain,
                 feature_table: Mapping[tuple[str, str], Mapping[str, float]]):
        self.model = model
        self.feature_table = dict(feature_table)
        self.checked = 0
        self.blocked = 0

    def evaluate(self, ctx: RiskContext, order: OrderIntent) -> RiskDecision:
        # I-R1：卖出永不阻断
        if order.side != "buy":
            return self._allow()
        features = self.feature_table.get((order.security_id, order.date))
        if features is None:
            return self._allow()
        self.checked += 1
        decision = self.model.decide(features)
        if decision.block:
            self.blocked += 1
            return self._block(decision.reason)
        return self._allow()

    def reset(self) -> None:
        """换日重置计数（模型本身无状态）。"""
        self.checked = 0
        self.blocked = 0

    def validate(self) -> None:
        if self.model is None:
            from quant.exceptions import ConfigurationError

            raise ConfigurationError("UmpRiskPlugin 需要已训练的主裁模型")
        if not self.model.feature_names:
            from quant.exceptions import ConfigurationError

            raise ConfigurationError("主裁模型缺少 feature_names，请先 fit 或 load")


__all__ = ["UmpRiskPlugin"]
