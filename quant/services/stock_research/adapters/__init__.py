"""SIRE 能力适配器（只读投影，不重算交易语义）。"""
from __future__ import annotations

from quant.services.stock_research.adapters.main_force import project_main_force
from quant.services.stock_research.adapters.quant_ml import project_quant_ml
from quant.services.stock_research.adapters.valuation import project_valuation

__all__ = ["project_main_force", "project_quant_ml", "project_valuation"]
