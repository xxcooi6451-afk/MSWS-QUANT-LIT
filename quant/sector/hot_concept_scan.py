"""最热概念扫描：读 concept_top 快照 → 涨停家数/连板 → 热度分排名。

这是 :mod:`quant.sector.limit_stats`（纯统计）与
:mod:`quant.sector.concept_heat`（纯评分）的**组合层**，负责文件 I/O：

    home/data/sectors/concept_top_*.json
        → 各概念涨停/跌停家数（按概念内个股快照）
        → 跨日连板高度（回看最近 N 个非空快照）
        → 净流入 + 涨停家数 + 连板高度 → 热度分排名

口径限制（必须显式说明，不能当作全市场口径）：
  - concept_top 只含**概念内 TOP20 个股**，涨停家数是该概念的**下界**；
  - 同一只股票可能属于多个概念，因此各概念家数之和**不是**全市场涨停家数。
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from quant.data.providers.calendar import is_trading_day
from quant.sector.concept_heat import (
    ConceptHeatInput,
    ConceptHeatWeights,
    HotConcept,
    rank_hot_concepts,
)
from quant.sector.limit_stats import (
    concept_limit_stats_from_items,
    is_limit_up_by_pct,
)

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SECTORS_DIR = _PROJECT_ROOT / "home" / "data" / "sectors"


@dataclass(frozen=True)
class HotConceptScan:
    """一次最热概念扫描的结果。"""

    trade_date: str
    concepts: list[HotConcept] = field(default_factory=list)
    limit_up_total: int = 0
    limit_down_total: int = 0
    scanned_files: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    status: str = "ok"
    data_quality: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trade_date": self.trade_date,
            "hot_concepts": [
                {
                    "rank": c.rank,
                    "code": c.code,
                    "name": c.name,
                    "score": c.score,
                    "net_inflow": c.net_inflow,
                    "limit_up_count": c.limit_up_count,
                    "max_streak": c.max_streak,
                }
                for c in self.concepts
            ],
            "limit_up_total": self.limit_up_total,
            "limit_down_total": self.limit_down_total,
            "scanned_files": list(self.scanned_files),
            "warnings": list(self.warnings),
            "warning_count": len(self.warnings),
            "status": self.status,
            "data_quality": dict(self.data_quality),
            "view": "legacy_concept_top20_lower_bound",
            "ranking_integration": "disabled",
            "tradeability": "not_evaluated",
            "research_only": True,
            "scope_note": (
                "涨停家数基于 concept_top 概念内 TOP20 个股快照，为下界；"
                "跨概念合计不等于全市场涨停家数；连板高度同样是下界，"
                "成分缺席不表示非涨停"
            ),
        }


def _parse_day(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value or "").strip()
    if len(text) == 8 and text.isdigit():
        return datetime.strptime(text, "%Y%m%d").date()
    return datetime.strptime(text[:10], "%Y-%m-%d").date()


def _snapshot_age_sessions(snapshot_day: date, as_of: date) -> int:
    if snapshot_day > as_of:
        return -1
    cursor = snapshot_day + timedelta(days=1)
    age = 0
    while cursor <= as_of:
        if is_trading_day(cursor.isoformat()):
            age += 1
        cursor += timedelta(days=1)
    return age


def _load_snapshots(sectors_dir: Path, lookback_files: int) -> list[tuple[str, dict]]:
    """按日期升序返回最近 ``lookback_files`` 个**非空** concept_top 快照。"""
    try:
        candidates = sorted(sectors_dir.glob("concept_top_*.json"))
    except OSError as exc:
        logger.warning("读取板块目录失败 %s: %s", sectors_dir, exc)
        return []
    loaded: list[tuple[str, dict]] = []
    for path in reversed(candidates):
        if len(loaded) >= max(1, int(lookback_files)):
            break
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("跳过无法解析的快照 %s: %s", path.name, exc)
            continue
        if isinstance(payload, dict) and payload.get("items"):
            loaded.append((path.name, payload))
    loaded.reverse()
    return loaded


def _streaks_from_snapshots(
    snapshots: list[tuple[str, dict]],
    *,
    st_symbols: set[str],
    tolerance_pp: float,
) -> dict[str, int]:
    """按概念汇总"截至最新一天"的连板高度（成分股连板的最大值）。"""
    flags: dict[tuple[str, str], list[bool]] = {}
    for _, payload in snapshots:
        for item in payload.get("items") or []:
            if not isinstance(item, dict):
                continue
            concept = str(item.get("code", ""))
            for stock in item.get("stocks") or []:
                if not isinstance(stock, dict):
                    continue
                sid = str(stock.get("code", ""))
                if not sid:
                    continue
                key = (concept, sid)
                flags.setdefault(key, []).append(
                    is_limit_up_by_pct(
                        stock.get("pct"), sid,
                        is_st=sid in st_symbols, tolerance_pp=tolerance_pp,
                    )
                )
    streaks: dict[str, int] = {}
    for (concept, _sid), series in flags.items():
        run = 0
        for flag in reversed(series):
            if not flag:
                break
            run += 1
        streaks[concept] = max(streaks.get(concept, 0), run)
    return streaks


def scan_hot_concepts(
    sectors_dir: Path | str | None = None,
    *,
    lookback_files: int = 5,
    top_k: int = 10,
    st_symbols: set[str] | None = None,
    tolerance_pp: float = 0.5,
    weights: ConceptHeatWeights | None = None,
    as_of: str | date | datetime | None = None,
    max_snapshot_age_sessions: int = 1,
    min_member_coverage: float = 0.8,
) -> HotConceptScan:
    """扫描 concept_top 快照并给出最热概念排名。"""
    root = Path(sectors_dir) if sectors_dir else DEFAULT_SECTORS_DIR
    snapshots = _load_snapshots(root, lookback_files)
    if not snapshots:
        return HotConceptScan(
            trade_date="",
            warnings=[
                f"{root} 下没有非空 concept_top_*.json 快照；"
                "请先运行 home/update_sectors.py"
            ],
            status="empty",
            data_quality={"member_coverage": 0.0, "source_timestamps": {}},
        )

    latest_name, latest = snapshots[-1]
    items = [i for i in (latest.get("items") or []) if isinstance(i, dict)]
    st = {str(s) for s in (st_symbols or set())}

    stats = concept_limit_stats_from_items(
        items, st_symbols=st, tolerance_pp=tolerance_pp)
    streaks = _streaks_from_snapshots(
        snapshots, st_symbols=st, tolerance_pp=tolerance_pp)

    inputs: list[ConceptHeatInput] = []
    warnings: list[str] = []
    fund_missing_concepts = 0
    for item in items:
        code = str(item.get("code", ""))
        per = stats.get(code, {})
        try:
            net_inflow = float(item.get("net_inflow"))
        except (TypeError, ValueError):
            fund_missing_concepts += 1
            continue
        if not math.isfinite(net_inflow):
            fund_missing_concepts += 1
            continue
        inputs.append(ConceptHeatInput(
            code=code,
            name=str(item.get("name", "")),
            net_inflow=net_inflow,
            limit_up_count=int(per.get("limit_up_count", 0)),
            max_streak=int(streaks.get(code, 0)),
        ))

    ranked = rank_hot_concepts(inputs, weights)[: max(1, int(top_k))]
    if fund_missing_concepts:
        warnings.append(
            f"{fund_missing_concepts} 个概念缺少有效资金，已排除而非按零排名"
        )
    trade_date = str(latest.get("trade_date") or latest_name[13:21])
    quality_day = _parse_day(as_of) if as_of is not None else date.today()
    try:
        snapshot_day = _parse_day(trade_date)
        age_sessions = _snapshot_age_sessions(snapshot_day, quality_day)
    except ValueError:
        snapshot_day = None
        age_sessions = -1
        warnings.append(f"快照交易日无效: {trade_date}")
    if snapshot_day is not None and snapshot_day > quality_day:
        warnings.append(f"快照交易日 {trade_date} 晚于评估日 {quality_day.isoformat()}")
    elif age_sessions > max(0, int(max_snapshot_age_sessions)):
        warnings.append(
            f"快照陈旧: {trade_date}，距评估日 {age_sessions} 个交易日"
        )

    member_total = 0
    member_valid = 0
    concepts_with_members = 0
    for item in items:
        concept_valid = 0
        for stock in item.get("stocks") or []:
            if not isinstance(stock, dict):
                continue
            member_total += 1
            try:
                pct_valid = math.isfinite(float(stock.get("pct")))
            except (TypeError, ValueError):
                pct_valid = False
            if stock.get("code") and pct_valid:
                member_valid += 1
                concept_valid += 1
        if concept_valid:
            concepts_with_members += 1
    member_coverage = member_valid / member_total if member_total else 0.0
    concept_coverage = concepts_with_members / len(items) if items else 0.0
    if member_coverage < float(min_member_coverage):
        warnings.append(
            f"成分有效覆盖率不足: {member_coverage:.1%} < {min_member_coverage:.0%}"
        )

    source_timestamps = latest.get("source_timestamps") or {}
    if not isinstance(source_timestamps, dict):
        source_timestamps = {"source": str(source_timestamps)}
    if not source_timestamps:
        warnings.append("快照缺少来源时间 source_timestamps")
    l3_count = latest.get("l3_count")
    if l3_count == 0:
        warnings.append("L3 快照为空 l3_count=0")

    if len(snapshots) < 2:
        warnings.append("只有一个可用快照，连板高度无法跨日计算（按单日计）")
    if snapshot_day is not None and snapshot_day > quality_day:
        status = "invalid"
    elif age_sessions > max(0, int(max_snapshot_age_sessions)):
        status = "stale"
    elif warnings:
        status = "degraded"
    else:
        status = "ok"

    return HotConceptScan(
        trade_date=trade_date,
        concepts=ranked,
        limit_up_total=sum(v.get("limit_up_count", 0) for v in stats.values()),
        limit_down_total=sum(v.get("limit_down_count", 0) for v in stats.values()),
        scanned_files=[name for name, _ in snapshots],
        warnings=warnings,
        status=status,
        data_quality={
            "age_sessions": age_sessions,
            "as_of": quality_day.isoformat(),
            "member_total": member_total,
            "member_valid": member_valid,
            "member_coverage": member_coverage,
            "concept_coverage": concept_coverage,
            "source_timestamps": source_timestamps,
            "l3_count": l3_count,
            "fund_missing_concepts": fund_missing_concepts,
        },
    )


__all__ = ["HotConceptScan", "scan_hot_concepts"]
