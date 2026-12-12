"""Contracts for outbound LLM URL validation."""

from __future__ import annotations

import pytest

from quant.common.url_security import validate_https_url
from quant.services.llm_client import chat_completion


def test_https_public_url_is_accepted() -> None:
    assert validate_https_url("https://api.example.test/v1") == "https://api.example.test/v1"


@pytest.mark.parametrize(
    "url",
    [
        "http://api.example.test/v1",
        "https://localhost/v1",
        "https://127.0.0.1/v1",
        "https://169.254.169.254/v1",
        "https://10.0.0.1/v1",
        "https://user:pass@api.example.test/v1",
        "https://api.example.internal/v1",
    ],
)
def test_unsafe_urls_are_rejected(url: str) -> None:
    with pytest.raises(ValueError):
        validate_https_url(url)


def test_host_allowlist_is_enforced() -> None:
    with pytest.raises(ValueError, match="allowlist"):
        validate_https_url(
            "https://api.example.test/v1",
            allowed_hosts={"allowed.example.test"},
        )


def test_llm_client_rejects_http_before_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VIBE_ALLOWED_LLM_HOSTS", raising=False)

    def unreachable(*args, **kwargs):
        raise AssertionError("network call should not happen")

    monkeypatch.setattr("quant.services.llm_client.urlopen", unreachable)
    with pytest.raises(ValueError, match="HTTPS"):
        chat_completion(
            "http://attacker.test/v1",
            "key",
            "m0",
            [{"role": "user", "content": "ping"}],
        )
