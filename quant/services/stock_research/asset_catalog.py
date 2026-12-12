"""SIRE 最小资产目录（浪 1：仅登记 10 项，禁止全库扫盲）。"""
from __future__ import annotations

from typing import Any

DEFINITION_VERSION = "sire_asset_catalog_v1"

# 每项：symbol_scope / 频率 / 单位 / 质量规则 / definition_version
ASSET_CATALOG: dict[str, dict[str, Any]] = {
    "bars.daily": {
        "asset_id": "bars.daily",
        "producer": "stockdb | tdx | tencent",
        "research_use": "价格结构",
        "symbol_scope": "single",
        "frequency": "1d",
        "unit": "CNY/share",
        "quality_rule": "status=ok 且 bars>=20 方可进入 COMPLETED 价格事实",
        "definition_version": DEFINITION_VERSION,
    },
    "snapshot.price": {
        "asset_id": "snapshot.price",
        "producer": "market_analyst.extras",
        "research_use": "现价/MA/量比",
        "symbol_scope": "single",
        "frequency": "1d",
        "unit": "mixed",
        "quality_rule": "current/ma20 缺失 → 价格事实降级",
        "definition_version": DEFINITION_VERSION,
    },
    "fundamentals.basic": {
        "asset_id": "fundamentals.basic",
        "producer": "research_context.fundamentals",
        "research_use": "PE/PB 等",
        "symbol_scope": "single",
        "frequency": "report",
        "unit": "ratio",
        "quality_rule": "status=ok 才暴露 pe/pb/roe",
        "definition_version": DEFINITION_VERSION,
    },
    "valuation.summary": {
        "asset_id": "valuation.summary",
        "producer": "quant.valuation | fundamentals.fallback",
        "research_use": "估值位置",
        "symbol_scope": "single",
        "frequency": "on_demand",
        "unit": "mixed",
        "quality_rule": "无可用估值 → data_gaps 显式「估值缺失」",
        "definition_version": DEFINITION_VERSION,
    },
    "capital.main_force": {
        "asset_id": "capital.main_force",
        "producer": "main_force_behavior",
        "research_use": "行为标签+证据",
        "symbol_scope": "single",
        "frequency": "multi_tf",
        "unit": "label",
        "quality_rule": "强制 intent_flag=NOT_REAL_INTENT；资金流≠真实持仓",
        "definition_version": DEFINITION_VERSION,
    },
    "theme.role": {
        "asset_id": "theme.role",
        "producer": "theme_ctx / theme_structure",
        "research_use": "市场角色",
        "symbol_scope": "single",
        "frequency": "daily",
        "unit": "label",
        "quality_rule": "无 theme → skip_reason=NOT_APPLICABLE",
        "definition_version": DEFINITION_VERSION,
    },
    "theme.lifecycle": {
        "asset_id": "theme.lifecycle",
        "producer": "theme_*",
        "research_use": "生命周期（可 NA）",
        "symbol_scope": "theme",
        "frequency": "daily",
        "unit": "label",
        "quality_rule": "缺失允许 NA，不得伪造阶段",
        "definition_version": DEFINITION_VERSION,
    },
    "news.events": {
        "asset_id": "news.events",
        "producer": "NewsAnalyst 输入",
        "research_use": "事件压力",
        "symbol_scope": "single",
        "frequency": "event",
        "unit": "count",
        "quality_rule": "status!=ok → 事件轨 not_ready",
        "definition_version": DEFINITION_VERSION,
    },
    "macro.context": {
        "asset_id": "macro.context",
        "producer": "MacroAnalyst 输入",
        "research_use": "宏观背景",
        "symbol_scope": "market",
        "frequency": "daily",
        "unit": "mixed",
        "quality_rule": "status!=ok → 宏观轨降权",
        "definition_version": DEFINITION_VERSION,
    },
    "quality.coverage": {
        "asset_id": "quality.coverage",
        "producer": "data_quality",
        "research_use": "覆盖与缺口",
        "symbol_scope": "single",
        "frequency": "per_run",
        "unit": "status",
        "quality_rule": "必须透出各源 status/error",
        "definition_version": DEFINITION_VERSION,
    },
    "factors.snapshot": {
        "asset_id": "factors.snapshot",
        "producer": "research_context.factors",
        "research_use": "已算因子截面（只读）",
        "symbol_scope": "single",
        "frequency": "on_demand",
        "unit": "score",
        "quality_rule": "无截面 → skip quant_ml；禁止当交易指令或概率",
        "definition_version": DEFINITION_VERSION,
    },
}


def list_assets() -> list[dict[str, Any]]:
    return [dict(ASSET_CATALOG[k]) for k in sorted(ASSET_CATALOG)]


def get_asset(asset_id: str) -> dict[str, Any] | None:
    item = ASSET_CATALOG.get(str(asset_id or "").strip())
    return dict(item) if item else None


__all__ = [
    "ASSET_CATALOG",
    "DEFINITION_VERSION",
    "get_asset",
    "list_assets",
]
