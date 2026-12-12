"""本地意图路由（无外部 Agent 框架）。

纯文本匹配：关键词 + 可选正则，把用户消息路由到已注册工具。
只做确定性文本判断、不做任何 IO；匹配完成后由 deploy 层调用对应工具执行。

优先级：priority 越高的规则越早匹配；同一工具可注册多条规则。
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class RouteRule:
    """一条路由规则。

    tool      — 命中后路由到的工具名
    keywords  — 任意关键词命中即认为意图成立
    regex     — 可选附加正则（需同时匹配才路由，用于限定场景）
    priority  — 优先级，越大越先判定（用于消解多工具歧义）
    """
    tool: str
    keywords: tuple[str, ...]
    regex: str | None = None
    priority: int = 0

    def match(self, text: str) -> bool:
        if not any(k in text for k in self.keywords):
            return False
        return not (self.regex and not re.search(self.regex, text))


@dataclass(frozen=True)
class RouteResult:
    """路由结果，保留命中关键词用于审计与诊断。"""

    tool: str | None
    confidence: float
    matched_keywords: tuple[str, ...]


class IntentRouter:
    """确定性意图路由器。"""

    def __init__(self) -> None:
        self._rules: list[RouteRule] = []

    def add(self, rule: RouteRule) -> None:
        self._rules.append(rule)
        logger.info("[agent] route rule: %s <- keywords=%s", rule.tool, rule.keywords)

    def route_result(self, text: str) -> RouteResult:
        """返回带命中关键词与置信度的路由结果。"""
        msg = (text or "").strip()
        if not msg:
            return RouteResult(None, 0.0, ())
        for rule in sorted(self._rules, key=lambda r: r.priority, reverse=True):
            matched = tuple(k for k in rule.keywords if k in msg)
            if matched and rule.match(msg):
                return RouteResult(rule.tool, 1.0, matched)
        return RouteResult(None, 0.0, ())

    def route(self, text: str) -> str | None:
        """返回命中的工具名；未命中返回 None。"""
        return self.route_result(text).tool
