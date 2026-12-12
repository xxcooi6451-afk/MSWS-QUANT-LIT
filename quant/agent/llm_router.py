"""Multi-provider LLM router for analyst roles.

Maps each research analyst role to the most appropriate LLM provider.
Supports fallback when a provider is unavailable.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

from quant.common.settings import get_secret

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProviderConfig:
    """Configuration for one LLM provider."""

    name: str
    base_url: str
    model: str
    api_key_env: str = ""
    temperature: float = 0.1
    timeout: int = 60


# Default role-to-provider mapping (can be overridden via env)
DEFAULT_ROLE_MAP: dict[str, str] = {
    "market": "deepseek",
    "fundamentals": "deepseek",
    "news": "dashscope",
    "macro": "deepseek",
    "risk": "deepseek",
    "manager": "openai",
}

# Built-in provider configs (API keys read from environment)
BUILTIN_PROVIDERS: dict[str, ProviderConfig] = {
    # The serving layer replaces this entry with the active chat settings.
    # It is the universal fallback: one UI-configured key works for everything.
    "settings": ProviderConfig(
        name="settings",
        base_url="https://api.tuoji.top/v1",  # Default; overridden by settings.json
        model="kimi-k3",  # Default; overridden by settings.json
        api_key_env="OPENAI_API_KEY",  # Fallback env var (same as chat)
    ),
    "openai": ProviderConfig(
        name="openai",
        base_url="https://api.openai.com/v1",
        model="gpt-4o-mini",
        api_key_env="OPENAI_API_KEY",
    ),
    "deepseek": ProviderConfig(
        name="deepseek",
        base_url="https://api.deepseek.com/v1",
        model="deepseek-chat",
        api_key_env="DEEPSEEK_API_KEY",
    ),
    "dashscope": ProviderConfig(
        name="dashscope",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model="qwen-plus",
        api_key_env="DASHSCOPE_API_KEY",
    ),
}


class LLMRouter:
    """Routes analyst roles to their configured LLM providers."""

    def __init__(
        self,
        role_map: dict[str, str] | None = None,
        providers: dict[str, ProviderConfig] | None = None,
        chat_fn: Callable[..., str] | None = None,
        api_key_getter: Callable[[ProviderConfig], str] | None = None,
    ) -> None:
        self._role_map = role_map or dict(DEFAULT_ROLE_MAP)
        self._providers = (
            dict(providers) if providers is not None else dict(BUILTIN_PROVIDERS)
        )
        self._chat_fn = chat_fn
        self._injected_chat_fn = chat_fn is not None
        self._api_key_getter = api_key_getter
        self._fallback_chain: list[str] = ["openai", "deepseek", "dashscope", "settings"]

    def get_provider(self, role: str) -> ProviderConfig:
        """Get the provider config for a role."""
        provider_name = self._role_map.get(role, "openai")
        if provider_name not in self._providers:
            logger.warning("[llm] unknown provider %r for role %r; using openai",
                           provider_name, role)
            provider_name = "openai"
        return self._providers[provider_name]

    def get_api_key(self, provider: ProviderConfig) -> str:
        """Read the API key from the configured source (empty if unavailable)."""
        if self._api_key_getter is not None:
            return str(self._api_key_getter(provider) or "")
        if not provider.api_key_env:
            return ""
        return str(get_secret(provider.api_key_env))

    def _get_settings_provider(self) -> ProviderConfig:
        """Return the runtime settings provider injected by the serving layer."""
        provider = self._providers.get("settings")
        if provider is not None:
            return provider
        return BUILTIN_PROVIDERS["settings"]

    def call(self, role: str, messages: list[dict[str, str]]) -> str:
        """Call the LLM for a given role, with fallback.

        Args:
            role: Analyst role (market, fundamentals, news, macro, risk, manager).
            messages: Chat messages in OpenAI format.

        Returns:
            Assistant text response.

        Raises:
            LLMError: If all providers fail.
        """
        provider = self.get_provider(role)
        api_key = self.get_api_key(provider)
        if self._chat_fn is None:
            from quant.services.llm_client import chat_completion
            self._chat_fn = chat_completion
        if not self._injected_chat_fn and provider.api_key_env and not api_key:
            logger.warning(
                "[llm] provider %s has no API key for role %s; trying fallback",
                provider.name, role,
            )
        else:
            try:
                return self._chat_fn(
                    base_url=provider.base_url,
                    api_key=api_key,
                    model=provider.model,
                    messages=messages,
                    temperature=provider.temperature,
                    timeout=provider.timeout,
                )
            except Exception as exc:
                logger.warning("[llm] %s failed for %s: %s; trying fallback",
                               provider.name, role, exc)

        # Fallback chain
        for fallback_name in self._fallback_chain:
            if fallback_name == provider.name:
                continue
            fallback: ProviderConfig | None = None
            if fallback_name == "settings":
                fallback = self._get_settings_provider()
            else:
                fallback = self._providers.get(fallback_name)
            if fallback is None:
                continue
            fb_key = self.get_api_key(fallback)
            # 无密钥则跳过：注入 chat_fn 时也不能空钥硬打公网（会卡满 timeout）
            if fallback.api_key_env and not fb_key:
                continue
            try:
                return self._chat_fn(
                    base_url=fallback.base_url,
                    api_key=fb_key,
                    model=fallback.model,
                    messages=messages,
                    temperature=fallback.temperature,
                    timeout=fallback.timeout,
                )
            except Exception as exc:
                logger.warning("[llm] fallback %s failed: %s", fallback_name, exc)

        raise LLMError(f"all providers failed for role={role}")

    @property
    def role_map(self) -> dict[str, str]:
        """Current role-to-provider mapping."""
        return dict(self._role_map)


class LLMError(Exception):
    """Raised when all LLM providers fail."""
