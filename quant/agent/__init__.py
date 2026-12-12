"""quant/agent — 阿祖 Agent 能力包（纯框架层，不依赖 deploy）。"""
from . import router, tools
from .router import IntentRouter, RouteResult, RouteRule
from .tools.base import Tool, ToolError, ToolRegistry

__all__ = [
    "tools",
    "router",
    "Tool",
    "ToolRegistry",
    "ToolError",
    "IntentRouter",
    "RouteResult",
    "RouteRule",
]
