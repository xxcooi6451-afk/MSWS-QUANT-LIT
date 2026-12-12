"""ETF / 资金日更任务注册表（仅 ETF / 资金流向）。

新增日更策略：在本模块 ``register(...)``，由 ``scripts/run_etf_daily.py`` 统一调度。
已内置：``capital_flow_etf``（资金流向 ETF 份额日存，含深市日更）。

A 股「转换策略池」不在此表：见 ``quant.backtest.strategies.conversion_pool``。
NOT_REAL_INTENT。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger(__name__)

Runner = Callable[..., dict[str, Any]]


@dataclass(frozen=True)
class EtfDailyJob:
    """一条可日更落盘的策略/任务。"""

    id: str
    title: str
    description: str
    runner: Runner


_JOBS: dict[str, EtfDailyJob] = {}


def register(job: EtfDailyJob) -> EtfDailyJob:
    """注册日更策略；同 id 覆盖。"""
    jid = str(job.id or "").strip()
    if not jid:
        raise ValueError("EtfDailyJob.id 不能为空")
    if not callable(job.runner):
        raise ValueError(f"EtfDailyJob.runner 无效: {jid}")
    _JOBS[jid] = job
    return job


def list_jobs() -> list[EtfDailyJob]:
    return [_JOBS[k] for k in sorted(_JOBS)]


def get_job(job_id: str) -> EtfDailyJob | None:
    return _JOBS.get(str(job_id or "").strip())


def run_jobs(
    job_ids: list[str] | None = None,
    *,
    asof: str | None = None,
    force: bool = False,
    fetch_nav: bool = True,
    rebuild_snapshot: bool = True,
    sleep_s: float = 0.25,
) -> dict[str, Any]:
    """按 id 顺序跑日更；``job_ids`` 空则跑全部已注册策略。"""
    ids = [str(x).strip() for x in (job_ids or []) if str(x).strip()]
    if not ids:
        ids = [j.id for j in list_jobs()]
    results: dict[str, Any] = {}
    errors: list[str] = []
    for jid in ids:
        job = get_job(jid)
        if job is None:
            errors.append(f"unknown_job:{jid}")
            results[jid] = {"ok": False, "error": "unknown_job"}
            continue
        try:
            out = job.runner(
                asof=asof,
                force=force,
                fetch_nav=fetch_nav,
                rebuild_snapshot=rebuild_snapshot,
                sleep_s=sleep_s,
            )
            results[jid] = out if isinstance(out, dict) else {"ok": True, "raw": out}
            if not (results[jid] or {}).get("ok", True):
                errors.append(f"{jid}:failed")
        except Exception as exc:
            logger.exception("etf daily job failed: %s", jid)
            results[jid] = {"ok": False, "error": str(exc)}
            errors.append(f"{jid}:{exc}")
    ok = not errors and all((results.get(i) or {}).get("ok", False) for i in ids)
    return {
        "ok": bool(ok),
        "asof": asof,
        "jobs": ids,
        "results": results,
        "errors": errors,
        "intent_flag": "NOT_REAL_INTENT",
    }


def _run_capital_flow_etf(
    *,
    asof: str | None = None,
    force: bool = False,
    fetch_nav: bool = True,
    rebuild_snapshot: bool = True,
    sleep_s: float = 0.25,
    **_kwargs: Any,
) -> dict[str, Any]:
    from quant.analysis.capital_flow import persist_etf_day

    return persist_etf_day(
        asof=asof,
        force=force,
        fetch_nav=fetch_nav,
        rebuild_snapshot=rebuild_snapshot,
        sleep_s=sleep_s,
    )


# 内置：资金流向 · ETF 日份额（用户后续策略继续 register 到本表）
register(
    EtfDailyJob(
        id="capital_flow_etf",
        title="资金流向·ETF份额日更",
        description="沪+深当日份额/净值写入 daily/YYYYMMDD.json，并合并 etf_daily 重算净申赎",
        runner=_run_capital_flow_etf,
    )
)
