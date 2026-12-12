"""Shared result and freshness contracts for research data providers."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal

import pandas as pd

ProviderStatus = Literal["ok", "empty", "stale", "source_unavailable"]


@dataclass(frozen=True)
class ProviderResult[T]:
    """A provider payload with an explicit data-quality state."""

    status: ProviderStatus
    data: T | None = None
    observed_at: str = ""
    error: str = ""

    def metadata(self) -> dict[str, str]:
        """Return JSON-serializable quality metadata without the payload."""
        result = {"status": self.status, "observed_at": self.observed_at}
        if self.error:
            result["error"] = self.error
        return result


def records_from_payload(payload: Any) -> list[dict[str, Any]]:
    """将 AKShare 的 DataFrame 或测试记录列表统一为字典记录。"""
    if payload is None:
        return []
    if isinstance(payload, pd.DataFrame):
        return [
            {str(key): value for key, value in row.items()}
            for row in payload.to_dict("records")
        ]
    if isinstance(payload, (list, tuple)):
        return [dict(row) for row in payload]
    raise TypeError("research provider payload must be a DataFrame or records")


def parse_observed_date(value: str) -> date | None:
    """Parse common provider date forms without locale-dependent guesses."""
    raw = str(value or "").strip()
    if not raw:
        return None
    chinese_month = re.fullmatch(r"(\d{4})年(\d{1,2})月(?:份)?", raw)
    if chinese_month:
        return date(int(chinese_month[1]), int(chinese_month[2]), 1)
    normalized = raw.replace("/", "-").replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(normalized).date()
    except ValueError:
        pass
    for fmt in ("%Y%m%d", "%Y-%m", "%Y%m", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(normalized, fmt).date()
        except ValueError:
            continue
    return None


def freshness_status(
    observed_at: str,
    *,
    as_of: date,
    max_age_days: int,
) -> tuple[ProviderStatus, str]:
    """Classify whether an observation is usable at the research date."""
    observed = parse_observed_date(observed_at)
    if observed is None:
        return "stale", "missing_or_invalid_observed_at"
    if observed > as_of:
        return "stale", "observed_at_after_as_of"
    if (as_of - observed).days > max_age_days:
        return "stale", "observation_expired"
    return "ok", ""
