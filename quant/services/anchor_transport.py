"""Default HTTP transport for publishing audit anchors (plan 3.5 F4).

Network code lives in ``quant/services`` by contract: core modules must stay
network-free (``tests/contracts/test_engine_no_network.py`` asserts that only
``services/`` and ``quant/data/`` may touch the wire). The ledger keeps the sink
protocol and the file sink; the CLI wires this transport in.
"""
from __future__ import annotations

import json
from typing import Any
from urllib import request as _request

_TIMEOUT_SECONDS = 10


def post_json(url: str, payload: dict[str, Any]) -> bool:
    """POST ``payload`` as JSON; returns True on a 2xx response.

    Never raises — offline/storage failures are reported as ``False`` so the
    caller can decide (the compliance CLI turns that into exit code 1).
    """
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = _request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with _request.urlopen(req, timeout=_TIMEOUT_SECONDS) as response:
            return 200 <= int(getattr(response, "status", 200)) < 300
    except Exception:
        return False


__all__ = ["post_json"]
