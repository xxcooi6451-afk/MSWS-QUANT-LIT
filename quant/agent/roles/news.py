"""News analyst: event taxonomy + catalyst window (not just keyword sentiment)."""

from __future__ import annotations

from typing import Any

from ._templates import pick, tax, verdicts
from .base import AnalystReport, BaseAnalyst, ResearchContext
from .verdict import format_verdict, zh_case, zh_event


def _positive_words() -> set[str]:
    return {str(x) for x in (tax().get("positive_words") or [])}


def _negative_words() -> set[str]:
    return {str(x) for x in (tax().get("negative_words") or [])}


def _event_taxonomy() -> dict[str, tuple[str, ...]]:
    raw = tax().get("event_taxonomy") or {}
    out: dict[str, tuple[str, ...]] = {}
    for cat, kws in raw.items():
        if isinstance(kws, (list, tuple)):
            out[str(cat)] = tuple(str(x) for x in kws)
    return out


def _window_days() -> dict[str, int]:
    raw = tax().get("catalyst_window_days") or {}
    out: dict[str, int] = {}
    for k, v in raw.items():
        try:
            out[str(k)] = int(v)
        except (TypeError, ValueError):
            continue
    return out


def classify_event(title: str) -> str:
    """将标题归入事件类别；无法识别返回 other。"""
    t = str(title or "")
    tl = t.lower()
    for cat, kws in _event_taxonomy().items():
        for kw in kws:
            if kw.lower() in tl or kw in t:
                return cat
    return "other"


def _scan_headlines(
    news: list[dict[str, Any]],
) -> tuple[int, int, dict[str, int], list[str], list[str]]:
    positive_count = 0
    negative_count = 0
    event_counts: dict[str, int] = {}
    catalysts: list[str] = []
    risk_events: list[str] = []

    for item in news:
        title = str(item.get("title", ""))
        title_l = title.lower()
        cat = classify_event(title)
        event_counts[cat] = event_counts.get(cat, 0) + 1
        if cat != "other":
            catalysts.append(f"{cat}:{title[:40]}")
        if any(w in title_l or w in title for w in _positive_words()):
            positive_count += 1
        if any(w in title_l or w in title for w in _negative_words()):
            negative_count += 1
            risk_events.append(title[:60])
        if cat in ("litigation", "shareholder"):
            risk_events.append(f"{cat}:{title[:50]}")

    return positive_count, negative_count, event_counts, catalysts, risk_events


def _event_signals(
    event_counts: dict[str, int],
    catalysts: list[str],
) -> tuple[list[str], list[str]]:
    signals: list[str] = []
    risks: list[str] = []
    for cat, count in event_counts.items():
        if cat == "other" or count <= 0:
            continue
        signals.append(f"event_{cat}")
        has_shareholder_sale = cat == "shareholder" and "减持" in "".join(catalysts)
        if cat == "litigation" or has_shareholder_sale:
            risks.append(f"event_risk_{cat}")
    return signals, risks


def _news_confidence(
    event_counts: dict[str, int],
    case_type: str,
    signals: list[str],
) -> float:
    conf = 0.65 if case_type == "event" else 0.55
    if (
        event_counts.get("earnings")
        or event_counts.get("order")
        or event_counts.get("policy")
    ):
        conf += 0.1
    if "negative_news_sentiment" in signals:
        conf = max(0.4, conf - 0.05)
    return round(min(0.9, conf), 3)


def _news_verdict(
    *,
    total: int,
    positive_count: int,
    negative_count: int,
    sentiment_score: float,
    dominant: str,
    dominant_n: int,
    catalysts: list[str],
    case_type: str,
) -> tuple[str, str, str, str]:
    window = _window_days().get(dominant, 2)
    cat_zh = zh_event(dominant)
    tradable = dominant in ("earnings", "policy", "order", "mna") and dominant_n > 0
    v = verdicts("news")
    jmap = v.get("judgment") or {}
    amap = v.get("angle") or {}
    ctx = {"cat_zh": cat_zh, "window": window}

    if negative_count > positive_count and dominant in ("litigation", "shareholder"):
        judgment = pick(jmap, "risk_event", **ctx)
    elif tradable and sentiment_score > 0.2:
        judgment = pick(jmap, "tradable_positive", **ctx)
    elif tradable:
        judgment = pick(jmap, "tradable_mixed", **ctx)
    elif dominant == "other" or dominant_n == 0:
        judgment = pick(jmap, "noise", **ctx)
    else:
        judgment = pick(jmap, "risk_hint", **ctx)

    top = "；".join(c.split(":", 1)[-1] for c in catalysts[:3]) or "无结构化事件"
    evidence = (
        f"共{total}条：利好{positive_count}/利空{negative_count}；"
        f"主事件{cat_zh}×{dominant_n}；情绪{sentiment_score:+.2f}；"
        f"窗口{window}日；身份{zh_case(case_type)}；样本：{top}"
    )

    if case_type == "event":
        angle = pick(amap, "event_case", **ctx)
    elif dominant in amap:
        angle = pick(amap, dominant, **ctx)
    else:
        angle = pick(amap, "default", **ctx)

    invalidation = pick(
        {"x": str(v.get("invalidation") or "")}, "x", **ctx,
    )
    return judgment, evidence, angle, invalidation


class NewsAnalyst(BaseAnalyst):
    """Analyzes news via event taxonomy and sentiment."""

    role = "news"
    description = "News analyst: event taxonomy, catalyst timing, sentiment"

    def system_prompt(self) -> str:
        return (
            "你是事件驱动交易员兼新闻分析师，按「判断-依据-角度-失效」写结论。"
            "识别业绩、政策、订单、减持、诉讼等事件类别与时效，"
            "判断是否构成可交易催化剂。请用中文回答。"
        )

    def _build_llm_prompt(self, report: AnalystReport, context: ResearchContext) -> str:
        headlines = [str(n.get("title", "")) for n in context.news[:10]]
        return (
            f"标的: {context.symbol}\n"
            f"身份: {context.case}\n"
            f"近期标题:\n" + "\n".join(f"  - {h}" for h in headlines) + "\n"
            f"事件分布: {report.data.get('event_counts', {})}\n"
            f"规则情绪分: {report.data.get('sentiment_score', 'N/A')}\n\n"
            f"请用中文解读：主催化剂是什么？窗口几天？"
            f"看似利好的标题是否隐含负面含义？是否存在讽刺、淡化或误导性表述？"
            f"实际市场影响与证伪信号是什么？"
        )

    def analyze(self, context: ResearchContext) -> AnalystReport:
        if not context.news:
            return AnalystReport(
                role=self.role,
                summary="暂无新闻数据",
                confidence=0.0,
                risks=["missing_news"],
            )

        positive_count, negative_count, event_counts, catalysts, risk_events = (
            _scan_headlines(context.news)
        )

        total = max(len(context.news), 1)
        sentiment_score = (positive_count - negative_count) / total

        signals: list[str] = []
        risks: list[str] = list(dict.fromkeys(risk_events))[:5]

        if sentiment_score > 0.2:
            signals.append("positive_news_sentiment")
        elif sentiment_score < -0.2:
            signals.append("negative_news_sentiment")
        else:
            signals.append("neutral_news_sentiment")

        event_signals, event_risks = _event_signals(event_counts, catalysts)
        signals.extend(event_signals)
        risks.extend(event_risks)

        case_type = str((context.case or {}).get("case_type") or "")
        conf = _news_confidence(event_counts, case_type, signals)

        dominant = max(
            ((c, n) for c, n in event_counts.items() if c != "other"),
            key=lambda x: x[1],
            default=("other", 0),
        )
        judgment, evidence, angle, invalidation = _news_verdict(
            total=total,
            positive_count=positive_count,
            negative_count=negative_count,
            sentiment_score=sentiment_score,
            dominant=dominant[0],
            dominant_n=dominant[1],
            catalysts=catalysts,
            case_type=case_type,
        )
        summary = format_verdict(
            judgment=judgment,
            evidence=evidence,
            angle=angle,
            invalidation=invalidation,
        )

        return AnalystReport(
            role=self.role,
            summary=summary,
            confidence=conf,
            signals=signals,
            risks=risks,
            data={
                "sentiment_score": sentiment_score,
                "positive_count": positive_count,
                "negative_count": negative_count,
                "total_count": total,
                "event_counts": event_counts,
                "catalysts": catalysts[:8],
                "dominant_event": dominant[0],
                "catalyst_window_days": _window_days().get(dominant[0], 2),
                "verdict": judgment,
            },
        )
