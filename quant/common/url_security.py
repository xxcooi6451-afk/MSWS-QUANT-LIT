"""URL safety helpers for outbound service calls."""

from __future__ import annotations

import ipaddress
import os
from urllib.parse import urlparse

_BLOCKED_HOSTS = {
    "localhost",
    "metadata.google.internal",
}


def allowed_hosts_from_env(env_var: str = "VIBE_ALLOWED_LLM_HOSTS") -> set[str] | None:
    """Read an optional comma-separated host allowlist."""
    raw = os.environ.get(env_var, "").strip()
    if not raw:
        return None
    return {
        host.strip().lower()
        for host in raw.split(",")
        if host.strip()
    }


def validate_https_url(
    raw_url: str,
    *,
    allowed_hosts: set[str] | None = None,
) -> str:
    """Validate an outbound HTTPS URL without accepting credentials in the URL."""
    try:
        parsed = urlparse(raw_url)
    except ValueError as exc:
        raise ValueError("URL is invalid") from exc

    if parsed.scheme != "https":
        raise ValueError("Only HTTPS URLs are allowed")
    if not parsed.hostname:
        raise ValueError("URL host is required")
    if parsed.username or parsed.password:
        raise ValueError("Credentials must not be embedded in URLs")

    host = parsed.hostname.lower().rstrip(".")
    if host in _BLOCKED_HOSTS or host.endswith((".local", ".internal")):
        raise ValueError("Local and internal hosts are not allowed")

    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address is not None and (
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_reserved
        or address.is_unspecified
    ):
        raise ValueError("Private, loopback, link-local, and reserved IPs are not allowed")

    if allowed_hosts is not None and host not in allowed_hosts:
        raise ValueError(f"URL host is not in the allowlist: {host}")
    return raw_url
