"""quant/agent — 阿祖 Agent 只读工具框架（纯框架层）。

分层约束：
  - 本包位于 quant/agent，严禁 import deploy/* （依赖方向 deploy → quant，禁止反向）。
  - 具体工具执行依赖 deploy 层模块（core / sector_radar / runs），
    由 deploy 层把工具注册进本框架的 ToolRegistry，并通过闭包注入依赖。

设计：本地意图路由 + 结果注入，不引外部 Agent 框架（无 LangChain 等）。
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

logger = logging.getLogger(__name__)


class ToolError(Exception):
    """工具执行失败（参数/业务错误，转为注入提示而非让请求崩溃）。"""


@dataclass
class Tool:
    """一个只读工具。

    name       — 工具名（router / extract 匹配用）
    description— 一句话说明（日志/注入提示用）
    extract    — (raw_text) -> kwargs：从消息里抽取调用参数
    execute    — (**kwargs) -> str：执行并返回注入给 LLM 的文本结果
    """
    name: str
    description: str
    extract: Callable[[str], dict[str, Any]]
    execute: Callable[..., str]
    returns: str = ""  # description of the output format for LLM context
    side_effects: Literal["none", "writes", "network"] = "none"
    idempotent: bool = True  # repeated calls with same args produce same result

    def run(self, raw: str) -> str:
        """执行工具；工具参数/业务错误（ToolError）转为注入提示文本，不抛异常。

        关键：extract 和 execute 都需捕获 ToolError，否则它可能在部署层
        chat() 中逃逸并把 SSE 流改写成 HTTP 500，破坏流式协议。
        """
        try:
            kwargs = self.extract(raw)
            return self.execute(**kwargs)
        except ToolError as e:
            return f"[工具 {self.name}] {e}"


class ToolRegistry:
    """工具注册表（deploy 层向其中注册具体工具）。"""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> Tool:
        self._tools[tool.name] = tool
        logger.info("[agent] register tool: %s", tool.name)
        return tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)
