"""SIRE 装配层：证据投影 / 路由 / 假说 / 深研（禁止膨胀为平行研究引擎）。"""
from __future__ import annotations

from quant.services.stock_research.asset_catalog import (
    ASSET_CATALOG,
    list_assets,
)
from quant.services.stock_research.dossier_card import attach_dossier_card
from quant.services.stock_research.enrich_verdict import enrich_final_verdict
from quant.services.stock_research.evidence_projection import (
    bundle_summary,
    collect_stock_evidence,
)
from quant.services.stock_research.flags import flag_snapshot, sire_flag
from quant.services.stock_research.modes import mode_policy, normalize_mode
from quant.services.stock_research.quality import (
    compute_research_quality,
    export_research_json,
    export_research_markdown,
)
from quant.services.stock_research.routing import (
    fill_adapter_role_cards,
    profile_stock,
    route_research,
)
from quant.services.stock_research.stock_hypothesis import (
    draft_stock_hypothesis,
    reconcile_stock_hypothesis,
)

__all__ = [
    "ASSET_CATALOG",
    "attach_dossier_card",
    "bundle_summary",
    "collect_stock_evidence",
    "compute_research_quality",
    "draft_stock_hypothesis",
    "enrich_final_verdict",
    "export_research_json",
    "export_research_markdown",
    "fill_adapter_role_cards",
    "flag_snapshot",
    "list_assets",
    "mode_policy",
    "normalize_mode",
    "profile_stock",
    "reconcile_stock_hypothesis",
    "route_research",
    "sire_flag",
]
