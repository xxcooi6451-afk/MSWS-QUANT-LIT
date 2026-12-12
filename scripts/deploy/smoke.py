#!/usr/bin/env python3
"""Deployment smoke check: poll an HTTP health endpoint until it is ready.

Works with both health payloads used in this repo:

* ``deploy/`` app server: ``{"ok": true, "version": ..., "providers": ...}``
* ``dashboard/backend`` FastAPI: ``{"status": "healthy", ...}``

Exit code 0 means "ready"; non-zero prints the last observed failure so a
deployment pipeline can roll back on it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

DEFAULT_PATH = "/api/health"
READY_TOKENS = {"ok", "healthy", "ready", "up", "degraded", "passing", "pass"}


def _evaluate(status: int, body: str) -> tuple[bool, str]:
    """Decide readiness from an HTTP status and response body."""
    if status < 200 or status >= 300:
        return False, f"HTTP {status}"

    text = body.strip()
    if not text:
        return True, "empty body"
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return True, text[:120]

    if isinstance(payload, dict):
        ok = payload.get("ok")
        if isinstance(ok, bool):
            return (ok, f"ok={ok}")
        state = str(payload.get("status", "")).strip().lower()
        if state:
            return (state in READY_TOKENS, f"status={state}")
    return True, text[:120]


def check_once(url: str, *, timeout: float = 5.0) -> tuple[bool, str]:
    """Perform a single health request."""
    try:
        with urlopen(url, timeout=timeout) as response:  # noqa: S310 - operator URL
            status = int(getattr(response, "status", 200))
            body = response.read(8192).decode("utf-8", "replace")
    except HTTPError as exc:
        return False, f"HTTP {exc.code}"
    except (URLError, OSError) as exc:
        return False, f"unreachable: {exc}"
    return _evaluate(status, body)


def wait_ready(
    url: str,
    *,
    timeout: float = 60.0,
    interval: float = 2.0,
) -> tuple[bool, str]:
    """Poll ``url`` until ready or the deadline expires."""
    deadline = time.monotonic() + max(timeout, 0.0)
    last = "not attempted"
    while True:
        ready, last = check_once(url)
        if ready:
            return True, last
        if time.monotonic() >= deadline:
            return False, last
        time.sleep(max(interval, 0.01))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deployment health smoke check")
    parser.add_argument("--url", default="http://127.0.0.1:8899")
    parser.add_argument("--path", default=DEFAULT_PATH)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args(argv)

    url = args.url.rstrip("/") + args.path
    ready, detail = wait_ready(url, timeout=args.timeout, interval=args.interval)
    if ready:
        print(f"[smoke] ready: {url} ({detail})")
        return 0
    print(f"[smoke] FAILED: {url} ({detail})", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
