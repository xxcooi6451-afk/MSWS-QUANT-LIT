"""LLM 调用窄边界（Service 层）：G7 「内外有别」——网络符号只允许落在 services/ 或 data/。

全项目需要直连 LLM 的纯函数经此出口，契约测试 monkeypatch 调用方模块里的
chat_completion 符号即可零网络。
"""

import json
from typing import Final
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from quant.common.url_security import allowed_hosts_from_env, validate_https_url

MAX_REQUEST_BYTES: Final[int] = 100_000
MAX_RESPONSE_BYTES: Final[int] = 1024 * 1024
DEFAULT_MAX_TOKENS: Final[int] = 4096


class LLMError(Exception):
    """LLM API 调用失败基类。"""


class LLMTimeoutError(LLMError):
    """LLM API 超时。"""


class LLMParseError(LLMError):
    """LLM API 响应解析失败（格式非预期）。"""


class LLMRequestTooLargeError(LLMError):
    """LLM API 请求体超过安全边界。"""


class LLMResponseTooLargeError(LLMError):
    """LLM API 响应体超过安全边界。"""


def chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.3,
    timeout: int = 60,
) -> str:
    """一次性（非流式）chat completions 调用，返回 assistant 文本。

    Raises:
        LLMTimeoutError: 网络超时或 HTTP 超时。
        HTTPError: HTTP 4xx/5xx 响应。
        LLMParseError: 响应 JSON 结构非预期。
    """
    validate_https_url(base_url, allowed_hosts=allowed_hosts_from_env())
    payload = json.dumps({
        'model': model,
        'messages': messages,
        'temperature': temperature,
        'stream': False,
        'max_tokens': DEFAULT_MAX_TOKENS,
    }).encode('utf-8')
    if len(payload) > MAX_REQUEST_BYTES:
        raise LLMRequestTooLargeError(
            f"LLM request payload is {len(payload)} bytes and exceeds the "
            f"{MAX_REQUEST_BYTES}-byte limit"
        )
    req = Request(
        base_url.rstrip('/') + '/chat/completions',
        data=payload,
        headers={
            'Content-Type': 'application/json',
            'Authorization': 'Bearer ' + api_key,
        },
    )
    try:
        # Configured LLM endpoint is the sole outbound network boundary for quant/.
        with urlopen(req, timeout=timeout) as resp:  # nosec B310
            raw = resp.read(MAX_RESPONSE_BYTES + 1)
    except TimeoutError as e:
        # Python 3.12+ 可能直接抛 TimeoutError，不总是包进 URLError
        raise LLMTimeoutError(f"LLM API 超时（{timeout}s）：{e}") from e
    except URLError as e:
        if isinstance(e.reason, TimeoutError) or 'timed out' in str(e.reason).lower():
            raise LLMTimeoutError(f"LLM API 超时（{timeout}s）：{e}") from e
        raise LLMError(f"LLM API 网络错误：{e}") from e
    except HTTPError as e:
        raise LLMError(f"LLM API HTTP {e.code}：{e}") from e

    if len(raw) > MAX_RESPONSE_BYTES:
        raise LLMResponseTooLargeError(
            f"LLM response payload is {len(raw)} bytes and exceeds the "
            f"{MAX_RESPONSE_BYTES}-byte limit"
        )
    try:
        body = raw.decode('utf-8', 'strict')
    except UnicodeDecodeError as e:
        raise LLMParseError(f"LLM API 响应编码错误：{e}") from e

    try:
        out = json.loads(body)
    except json.JSONDecodeError as e:
        raise LLMParseError(f"LLM API 响应非有效 JSON：{e}\n响应前200字符：{body[:200]!r}") from e

    try:
        content = out['choices'][0]['message'].get('content', '').strip()
    except (KeyError, IndexError) as e:
        raise LLMParseError(f"LLM API 响应结构非预期（缺少 choices 或 content）：{e}\n响应：{out!r}") from e

    return content  # type: ignore[no-any-return]
