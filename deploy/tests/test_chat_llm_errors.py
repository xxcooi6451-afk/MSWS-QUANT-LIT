"""Chat upstream error formatting (no network)."""
from __future__ import annotations

import json
from io import BytesIO
from urllib.error import HTTPError, URLError

from deploy.http_chat_routes import ChatRouteMixin


class _Fmt(ChatRouteMixin):
    pass


def test_format_http_invalid_token():
    body = json.dumps({
        'error': {'message': 'Invalid token (request id: x)', 'type': 'new_api_error'},
    }).encode()
    exc = HTTPError(
        'https://api.tuoji.top/v1/chat/completions',
        401,
        'Unauthorized',
        hdrs=None,
        fp=BytesIO(body),
    )
    msg = _Fmt()._format_llm_upstream_error(exc)
    assert 'HTTP 401' in msg
    assert 'Invalid token' in msg


def test_format_timeout():
    msg = _Fmt()._format_llm_upstream_error(URLError(TimeoutError('timed out')))
    assert '超时' in msg
