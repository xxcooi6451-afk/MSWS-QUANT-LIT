"""异步深度研究：复用 MiningTaskManager，禁止另起任务框架。"""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

from quant.services.factor_mining import (
    MiningTaskManager,
    get_default_task_manager,
)

logger = logging.getLogger(__name__)


class StockDeepResearchService:
    """单票 deep 模式异步执行（engine=research，可协作取消）。"""

    def __init__(
        self,
        *,
        task_manager: MiningTaskManager | None = None,
        worker: Callable[[Callable[[], None]], Any] | None = None,
    ) -> None:
        self.task_manager = task_manager or get_default_task_manager()
        self.worker = worker or (
            lambda cb: threading.Thread(target=cb, daemon=True).start()
        )

    def submit(
        self,
        symbol: str,
        *,
        theme_ctx: dict[str, Any] | None = None,
        mode: str = "deep",
        llm_enabled: bool = False,
        bars_fn: Callable[..., Any] | None = None,
        llm_router: Any | None = None,
        idempotency_key: str | None = None,
    ) -> str:
        params: dict[str, Any] = {
            "engine": "research",  # 启用 can_cancel
            "kind": "stock_research",
            "symbol": str(symbol),
            "mode": mode,
            "llm_enabled": bool(llm_enabled),
            "theme_ctx": dict(theme_ctx or {}),
        }
        task_id, created = self.task_manager.get_or_create_task(
            params, idempotency_key=idempotency_key,
        )
        if not created:
            return task_id

        def starter(run_task_id: str) -> None:
            self.worker(
                lambda: self._execute(
                    run_task_id,
                    bars_fn=bars_fn,
                    llm_router=llm_router if llm_enabled else None,
                )
            )

        self.task_manager.register_retry(task_id, starter)
        starter(task_id)
        return task_id

    def _execute(
        self,
        task_id: str,
        *,
        bars_fn: Callable[..., Any] | None,
        llm_router: Any | None,
    ) -> None:
        mgr = self.task_manager
        try:
            mgr.update_task(task_id, status="running", stage="research", progress=0.1)
            mgr.raise_if_cancelled(task_id)
            task = mgr.get_task(task_id)
            if task is None:
                return
            params = dict(task.input_params or {})
            symbol = str(params.get("symbol") or "")
            mode = str(params.get("mode") or "deep")
            theme_ctx = dict(params.get("theme_ctx") or {})

            if bars_fn is None:
                from deploy.http_get_routes import GetRouteMixin

                bars_fn = GetRouteMixin._load_bars_tdx_first

            from quant.services.multi_role_research import run_research_once

            mgr.update_task(task_id, progress=0.35, stage="analysts")
            mgr.raise_if_cancelled(task_id)
            payload = run_research_once(
                symbol,
                bars_fn=bars_fn,
                theme_ctx=theme_ctx,
                llm_router=llm_router,
                mode=mode,
            )
            mgr.raise_if_cancelled(task_id)
            mgr.update_task(task_id, progress=0.85, stage="quality")

            from quant.services.stock_research.quality import (
                compute_research_quality,
                export_research_markdown,
            )

            quality = compute_research_quality(payload)
            summary_md = export_research_markdown(payload)
            result = {
                "ok": bool(payload.get("ok")),
                "symbol": symbol,
                "mode": mode,
                "research": payload,
                "quality": quality,
                "summary_markdown": summary_md,
            }
            mgr.update_task(
                task_id,
                status="completed",
                progress=1.0,
                stage="completed",
                result=result,
            )
        except Exception as exc:
            # TaskCancelled 也走失败/取消语义由 manager 处理
            from quant.services.factor_mining import TaskCancelled

            if isinstance(exc, TaskCancelled):
                logger.info("stock deep research cancelled: %s", task_id)
                return
            logger.exception("stock deep research failed: %s", task_id)
            mgr.update_task(task_id, status="failed", error=str(exc), progress=1.0)

    def get(self, task_id: str) -> dict[str, Any] | None:
        task = self.task_manager.get_task(task_id)
        if task is None:
            return None
        from dataclasses import asdict

        return asdict(task)


_DEFAULT: StockDeepResearchService | None = None
_LOCK = threading.Lock()


def get_stock_deep_research_service() -> StockDeepResearchService:
    global _DEFAULT
    with _LOCK:
        if _DEFAULT is None:
            _DEFAULT = StockDeepResearchService()
        return _DEFAULT


__all__ = ["StockDeepResearchService", "get_stock_deep_research_service"]
