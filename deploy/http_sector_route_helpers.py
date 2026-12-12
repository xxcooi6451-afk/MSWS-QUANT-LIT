"""Research and factor route table used by the GET sector dispatcher."""

from __future__ import annotations

_ROUTES = {
    "/api/research": "_handle_research",
    "/api/research/task": "_handle_research_task",
    "/api/research/export": "_handle_research_export",
    "/api/research/hypotheses": "_handle_research_hypotheses",
    "/api/research/dailyboard": "_handle_research_dailyboard",
    "/api/research/dailyboard/universe": "_handle_research_dailyboard_universe",
    "/api/research/ui_labels": "_handle_research_ui_labels",
    "/api/factors": "_handle_factor_list",
    "/api/factors/detail": "_handle_factor_detail",
    "/api/factors/ranking": "_handle_factor_ranking",
    "/api/factors/correlation": "_handle_factor_correlation",
    "/api/factors/leaderboard": "_handle_factor_leaderboard",
    "/api/factors/tear_sheet": "_handle_factor_tear_sheet",
    "/api/factors/extended_metrics": "_handle_extended_metrics",
    "/api/factors/purged_cv": "_handle_purged_cv",
    "/api/factors/task_history": "_handle_task_history",
    "/api/factors/task_stream": "_handle_task_stream",
    "/api/factors/mine/status": "_handle_factor_mine_status",
    "/api/factors/research/run": "_handle_factor_research_run",
    "/api/factors/research/candidate": "_handle_factor_research_candidate",
    "/api/factors/library/stats": "_handle_factor_library_stats",
    "/api/factors/library/maintenance": "_handle_factor_library_maintenance",
    "/api/factors/diagnostics": "_handle_factor_diagnostics",
    "/api/factors/orthogonalize": "_handle_factor_orthogonalize",
}


def handle_factor_research_get(handler, path: str, url) -> bool:
    method_name = _ROUTES.get(path)
    if method_name is None:
        return False
    getattr(handler, method_name)(url)
    return True
