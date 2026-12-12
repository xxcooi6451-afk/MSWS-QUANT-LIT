"""Contracts for the multi-provider LLM router."""

from __future__ import annotations

import pytest

from quant.agent.llm_router import (
    BUILTIN_PROVIDERS,
    DEFAULT_ROLE_MAP,
    LLMError,
    LLMRouter,
    ProviderConfig,
)


class TestProviderConfig:
    def test_frozen(self):
        config = ProviderConfig(name="test", base_url="http://x", model="m")
        with pytest.raises(AttributeError):
            config.name = "other"

    def test_defaults(self):
        config = ProviderConfig(name="t", base_url="https://unit.test", model="m")
        assert config.api_key_env == ""
        assert config.temperature == 0.1
        assert config.timeout == 60


class TestBuiltinProviders:
    def test_openai_exists(self):
        assert "openai" in BUILTIN_PROVIDERS
        assert BUILTIN_PROVIDERS["openai"].model == "gpt-4o-mini"

    def test_deepseek_exists(self):
        assert "deepseek" in BUILTIN_PROVIDERS
        assert BUILTIN_PROVIDERS["deepseek"].model == "deepseek-chat"

    def test_dashscope_exists(self):
        assert "dashscope" in BUILTIN_PROVIDERS
        assert "qwen" in BUILTIN_PROVIDERS["dashscope"].model

    def test_builtin_providers_use_https(self):
        assert BUILTIN_PROVIDERS
        for provider in BUILTIN_PROVIDERS.values():
            assert provider.base_url.startswith("https://")


class TestDefaultRoleMap:
    def test_all_roles_mapped(self):
        for role in ("market", "fundamentals", "news", "macro", "risk", "manager"):
            assert role in DEFAULT_ROLE_MAP

    def test_all_providers_valid(self):
        for provider_name in DEFAULT_ROLE_MAP.values():
            assert provider_name in BUILTIN_PROVIDERS


class TestLLMRouter:
    def test_get_provider_for_role(self):
        router = LLMRouter()
        provider = router.get_provider("market")
        assert provider.name == "deepseek"

    def test_unknown_role_defaults_to_openai(self):
        router = LLMRouter()
        provider = router.get_provider("nonexistent")
        assert provider.name == "openai"

    def test_unknown_provider_falls_back(self):
        router = LLMRouter(role_map={"market": "bad_provider"})
        provider = router.get_provider("market")
        assert provider.name == "openai"

    def test_custom_role_map(self):
        custom = ProviderConfig(
            name="custom",
            base_url="https://custom.example.test/v1",
            model="custom-model",
            api_key_env="CUSTOM_API_KEY",
        )
        router = LLMRouter(
            role_map={"market": "custom"},
            providers={**BUILTIN_PROVIDERS, "custom": custom},
        )
        assert router.get_provider("market").name == "custom"

    def test_call_with_mock(self):
        def mock_chat(**kwargs):
            return f"Response from {kwargs.get('model', '?')}"

        router = LLMRouter(chat_fn=mock_chat)
        result = router.call("market", [{"role": "user", "content": "test"}])
        assert "deepseek-chat" in result

    def test_fallback_on_failure(self):
        call_count = [0]

        def failing_chat(**kwargs):
            call_count[0] += 1
            if kwargs.get("model") == "deepseek-chat":
                raise ConnectionError("primary down")
            return f"Response from {kwargs.get('model')}"

        # 无钥回退会被跳过；单测注入假密钥模拟已配置的备用源
        router = LLMRouter(
            chat_fn=failing_chat,
            api_key_getter=lambda _provider: "test-key",
        )
        result = router.call("market", [{"role": "user", "content": "test"}])
        assert call_count[0] >= 2  # primary + at least one fallback
        assert "deepseek-chat" not in result  # fallback succeeded

    def test_all_fail_raises(self):
        def always_fail(**kwargs):
            raise ConnectionError("all down")

        router = LLMRouter(chat_fn=always_fail)
        with pytest.raises(LLMError):
            router.call("market", [{"role": "user", "content": "test"}])

    def test_role_map_readonly(self):
        router = LLMRouter()
        role_map = router.role_map
        role_map["new"] = "provider"
        assert "new" not in router.role_map  # returned a copy


class TestLLMRouterIntegration:
    def test_router_provides_different_models_for_different_roles(self):
        router = LLMRouter()
        market_model = router.get_provider("market").model
        manager_model = router.get_provider("manager").model
        assert market_model != manager_model

    def test_risk_role_uses_https_provider(self):
        router = LLMRouter()
        assert router.get_provider("risk").base_url.startswith("https://")

    def test_dashscope_for_news_role(self):
        router = LLMRouter()
        assert router.get_provider("news").name == "dashscope"


class TestSettingsFallback:
    """Verify that one API key in settings.json works for research too."""

    def test_settings_provider_exists(self):
        assert "settings" in BUILTIN_PROVIDERS

    def test_settings_provider_reads_settings_json(self):
        """The settings provider should read deploy/settings.json for base_url and model."""
        router = LLMRouter()
        settings_provider = router._get_settings_provider()
        assert settings_provider.name == "settings"
        assert settings_provider.base_url  # Should not be empty
        assert settings_provider.model     # Should not be empty

    def test_settings_is_in_fallback_chain(self):
        router = LLMRouter()
        assert "settings" in router._fallback_chain
        assert router._fallback_chain[-1] == "settings"

    def test_settings_provider_uses_same_env_var_as_chat(self):
        """Settings provider uses OPENAI_API_KEY, same as the chat system."""
        settings = BUILTIN_PROVIDERS["settings"]
        assert settings.api_key_env == "OPENAI_API_KEY"

    def test_runtime_settings_fallback_uses_sensitive_api_key(self, monkeypatch):
        """A UI-provided key must reach the settings fallback without disk storage."""
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        calls = []

        def fake_chat_completion(**kwargs):
            calls.append(kwargs)
            return "ok"

        monkeypatch.setattr(
            "quant.services.llm_client.chat_completion", fake_chat_completion
        )

        router = LLMRouter(
            role_map={"market": "openai"},
            providers={
                "openai": ProviderConfig(
                    name="openai",
                    base_url="https://openai.example.test/v1",
                    model="primary-model",
                    api_key_env="OPENAI_API_KEY",
                ),
                "settings": ProviderConfig(
                    name="settings",
                    base_url="https://settings.example.test/v1",
                    model="ui-model",
                    api_key_env="OPENAI_API_KEY",
                ),
            },
            api_key_getter=lambda provider: (
                "ui-secret" if provider.name == "settings" else ""
            ),
        )

        result = router.call("market", [{"role": "user", "content": "test"}])

        assert result == "ok"
        assert calls == [{
            "base_url": "https://settings.example.test/v1",
            "api_key": "ui-secret",
            "model": "ui-model",
            "messages": [{"role": "user", "content": "test"}],
            "temperature": 0.1,
            "timeout": 60,
        }]
