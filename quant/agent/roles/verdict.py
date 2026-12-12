"""角色结论的统一排布：判断 → 依据 → 角度 → 失效。标签来自数据文件。"""
from __future__ import annotations

from typing import Any

from quant.agent.research_data import label, load_labels


def zh_role(raw: str) -> str:
    s = str(raw or "").strip().lower()
    result = label("role", s, default=str(raw or "独立"))
    return result if isinstance(result, str) else str(raw or "独立")


def zh_lifecycle(raw: str) -> str:
    s = str(raw or "").strip()
    mapped = label("lifecycle", s, default="")
    if mapped and isinstance(mapped, str):
        return mapped
    mapped = label("lifecycle", s.lower(), default="")
    if mapped and isinstance(mapped, str):
        return mapped
    return s


def zh_case(raw: str) -> str:
    result = label("case", str(raw or "").strip(), default=str(raw or "趋势"))
    return result if isinstance(result, str) else str(raw or "趋势")


def zh_beta(raw: str) -> str:
    result = label("beta", str(raw or "").strip(), default=str(raw or ""))
    return result if isinstance(result, str) else str(raw or "")


def zh_event(raw: str) -> str:
    result = label("event", str(raw or "").strip(), default=str(raw or ""))
    return result if isinstance(result, str) else str(raw or "")


def _labels_map(group: str) -> dict[str, str]:
    raw = (load_labels().get(group) or {})
    return {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}


# 兼容旧导入名：启动时从数据文件装入；改 JSON 后需清 cache 或重启进程
ROLE_ZH = _labels_map("role")
LIFECYCLE_ZH = _labels_map("lifecycle")
CASE_ZH = _labels_map("case")
BETA_ZH = _labels_map("beta")
EVENT_ZH = _labels_map("event")


def format_verdict(
    *,
    judgment: str,
    evidence: str,
    angle: str,
    invalidation: str,
) -> str:
    """四段式结论；缺段则跳过。"""
    blocks = [
        ("判断", judgment),
        ("依据", evidence),
        ("角度", angle),
        ("失效", invalidation),
    ]
    lines = []
    for title, body in blocks:
        text = " ".join(str(body or "").split())
        if not text:
            continue
        lines.append(f"【{title}】{text}")
    return "\n".join(lines)


def pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.{digits}f}%"


def num(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def closes_of(bars: list[dict[str, Any]]) -> list[float]:
    out: list[float] = []
    for b in bars or []:
        try:
            c = float(b.get("close") or 0)
        except (TypeError, ValueError):
            continue
        if c > 0:
            out.append(c)
    return out


def volumes_of(bars: list[dict[str, Any]]) -> list[float]:
    out: list[float] = []
    for b in bars or []:
        raw = b.get("volume", b.get("vol"))
        try:
            v = float(raw) if raw is not None else 0.0
        except (TypeError, ValueError):
            v = 0.0
        out.append(max(0.0, v))
    return out


def window_range(closes: list[float], n: int) -> tuple[float, float, float]:
    sample = closes[-n:] if len(closes) >= n else closes
    if not sample:
        return 0.0, 0.0, 0.5
    hi, lo = max(sample), min(sample)
    cur = sample[-1]
    pos = (cur - lo) / (hi - lo) if hi > lo else 0.5
    return hi, lo, pos


def ret_n(closes: list[float], n: int) -> float | None:
    if len(closes) <= n or closes[-1 - n] <= 0:
        return None
    return closes[-1] / closes[-1 - n] - 1.0


def ma(closes: list[float], n: int) -> float | None:
    if len(closes) < n:
        return None
    return sum(closes[-n:]) / n
