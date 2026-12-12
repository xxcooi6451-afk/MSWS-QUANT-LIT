"""Agent runner adapter for BacktestService-adjacent orchestration."""
from __future__ import annotations

from typing import Any


class AgentRunner:
    """Delegate to an already-assembled agent while keeping the boundary injectable."""

    def __init__(self, agent: Any) -> None:
        self._agent = agent

    def run(self, tool_name: str, raw: str) -> str:
        return str(self._agent.run(tool_name, raw))
