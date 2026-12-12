"""Chat SSE 卡死修复契约：心跳保活 + 注入时序 + 审计可观测性。

服务端心跳：
- 等待 LLM 数据超过 SSE_HEARTBEAT_S 秒 → 写 `: ping` 注释行。
  SSE 规范：冒号开头的行为注释，浏览器/前端解析器自动忽略，仅用于
  保活连接与活性探测（前端可据此区分"服务端在等 LLM"和"连接已死"）。
- 契约断言：
  ① 停顿时心跳行存在且先于 LLM 内容到达；
  ② 停顿后 [DONE] 仍正常到达（心跳不破坏流）；
  ③ 正常快速流不发心跳（避免无谓流量）。

注入时序（修复 3）：
- 工具注入（try_inject，网络 I/O）必须在响应头之后执行，不阻塞响应头，
  否则前端 15s 超时误触发"假失败"而服务端继续跑完整流程。

审计可观测性（修复 4）：
- VIBE_AUDIT_DISABLED=1 → 模块加载不写任何审计事件（测试不再污染生产审计目录）。
- VIBE_AUDIT_DIR → 审计目录可配置（测试用 tmp 隔离观测）。
- 流式请求结束后补记 chat_stream_done 事件：ms 为真实总耗时
  （常规 ms 只计到响应头发出，真实聊天时长不可观测）。

测试策略：monkeypatch urlopen 返回"停顿"假响应（read 抛 socket.timeout，
即真实停顿 socket 的语义），SSE_HEARTBEAT_S 调小到 0.2s 保证测试速度。
"""
import importlib.util
import json
import os
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen as real_urlopen

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_app_server():
    spec = importlib.util.spec_from_file_location(
        'app_server_hb', str(ROOT / 'deploy' / 'app_server.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def _disable_auth():
    os.environ['VIBE_AUTH_DISABLED'] = '1'
    yield
    os.environ.pop('VIBE_AUTH_DISABLED', None)


@pytest.fixture
def app(tmp_path, monkeypatch):
    mod = _load_app_server()
    monkeypatch.setattr(mod, 'SETTINGS_P', str(tmp_path / 'settings.json'))
    Path(mod.SETTINGS_P).write_text(json.dumps(
        {'model': 'm0', 'base_url': 'https://llm.test/v1',
         'api_key': 'sk-test'}), encoding='utf-8')

    class _FakeAgent:
        def try_inject(self, msg):
            return None

    monkeypatch.setattr(mod, '_AGENT', _FakeAgent())
    return mod


@pytest.fixture
def server(app):
    srv = ThreadingHTTPServer(('127.0.0.1', 0), app.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f'http://127.0.0.1:{srv.server_address[1]}'
    srv.shutdown()


class _StallResp:
    """模拟 LLM 上游停顿：前 stall_n 次读抛 socket.timeout（真实停顿 socket
    的语义：无数据且超时即抛），之后一次性吐出完整 SSE 体。"""

    def __init__(self, body: bytes, stall_n: int = 2):
        self._b = body
        self._stall_n = stall_n
        self._n = 0

    def read(self, n=-1):
        self._n += 1
        if self._n <= self._stall_n:
            raise TimeoutError('LLM 停顿')
        b, self._b = self._b, b''
        return b

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FastResp:
    """正常快速上游：read 直接返回数据（同 test_agent_tools 的 _FakeResp）。"""

    def __init__(self, body: bytes):
        self._b = body

    def read(self, n=-1):
        if n is None or n < 0:
            b, self._b = self._b, b''
            return b
        b, self._b = self._b[:n], self._b[n:]
        return b

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


_SSE_BODY = (b'data: '
             + json.dumps({'choices': [{'delta': {'content': '好的'}}]}).encode('utf-8')
             + b'\n\ndata: [DONE]\n\n')


def _post_chat(url, msg):
    """chat 是 SSE 长连接：读到 [DONE] 即停，不等连接关闭。"""
    import urllib.request
    req = urllib.request.Request(url + '/api/chat',
        data=json.dumps({'message': msg}).encode('utf-8'),
        headers={'Content-Type': 'application/json'})
    resp = real_urlopen(req)
    buf = b''
    try:
        while b'[DONE]' not in buf:
            chunk = resp.read1(4096)
            if not chunk:
                break
            buf += chunk
    finally:
        resp.close()
    return buf.decode('utf-8')


def test_chat_sends_heartbeat_while_llm_stalls(app, server, monkeypatch):
    monkeypatch.setattr(app, 'SSE_HEARTBEAT_S', 0.2)
    monkeypatch.setattr(app, 'urlopen',
                        lambda req, timeout=None: _StallResp(_SSE_BODY))
    out = _post_chat(server, '你好')
    ping_idx = out.find(': ping')
    assert ping_idx != -1, 'LLM 停顿期间应发送 SSE 心跳注释行（: ping）'
    assert ping_idx < out.find('data:'), '心跳应先于 LLM 内容到达'
    assert '[DONE]' in out, '停顿后流应仍正常完成（心跳不破坏流）'


def test_chat_fast_flow_no_heartbeat(app, server, monkeypatch):
    monkeypatch.setattr(app, 'urlopen',
                        lambda req, timeout=None: _FastResp(_SSE_BODY))
    out = _post_chat(server, '你好')
    assert '[DONE]' in out
    assert ': ping' not in out, '正常快速流不应发送心跳'


def test_chat_sends_headers_before_tool_injection(app, server, monkeypatch):
    """工具注入必须在响应头之后执行：网络 I/O 不阻塞响应头。

    现状（修复前）：try_inject 在 send_response 之前同步执行，行情工具 15s、
    板块雷达 120s 的网络 I/O 全部阻塞在响应头之前 → 前端 15s 超时误触发假失败。
    断言：客户端收到响应头的耗时 < 注入的模拟 I/O 时长（0.3s 留余量取 0.25s）。
    """
    inj = {'done': 0.0}

    class _SlowAgent:
        def try_inject(self, msg):
            time.sleep(0.3)
            inj['done'] = time.monotonic()
            return '工具结果'

    monkeypatch.setattr(app, '_AGENT', _SlowAgent())
    monkeypatch.setattr(app, 'urlopen',
                        lambda req, timeout=None: _FastResp(_SSE_BODY))
    t0 = time.monotonic()
    import urllib.request
    req = urllib.request.Request(server + '/api/chat',
        data=json.dumps({'message': '帮我分析贵州茅台'}).encode('utf-8'),
        headers={'Content-Type': 'application/json'})
    resp = real_urlopen(req)
    headers_at = time.monotonic()
    buf = b''
    try:
        while b'[DONE]' not in buf:
            chunk = resp.read1(4096)
            if not chunk:
                break
            buf += chunk
    finally:
        resp.close()
    out = buf.decode('utf-8')
    assert '[DONE]' in out, '注入后流应仍正常完成'
    assert headers_at - t0 < 0.25, (
        '响应头应先于工具注入到达客户端（注入网络 I/O 不应阻塞响应头），实际 %.2fs'
        % (headers_at - t0))
    assert inj['done'] > t0, '工具注入应已执行'


def test_audit_disabled_env_skips_writes(tmp_path, monkeypatch):
    """VIBE_AUDIT_DISABLED=1 时模块加载不写任何审计事件（修复 4：测试不再污染生产审计目录）。"""
    monkeypatch.setenv('VIBE_AUDIT_DIR', str(tmp_path / 'audit'))
    monkeypatch.setenv('VIBE_AUDIT_DISABLED', '1')
    mod = _load_app_server()
    assert mod._AUDIT is None, 'VIBE_AUDIT_DISABLED=1 时 _AUDIT 应为 None'


def test_chat_stream_logs_real_duration(tmp_path, monkeypatch):
    """流式请求结束后补记 chat_stream_done：ms 为真实总耗时（修复 4）。

    常规审计 ms 只计到响应头发出（修复前 /api/chat 全部 ms=0），真实聊天时长不可观测。
    断言：① VIBE_AUDIT_DIR 生效（审计写入隔离目录）；② chat_stream_done 事件存在；
    ③ ms 为非负整数。1ms 下限由下一个测试用固定时钟单独锁定，避免高负载
    机器上偶发 0ms 造成回归误报。
    """
    monkeypatch.setenv('VIBE_AUDIT_DIR', str(tmp_path / 'audit'))
    monkeypatch.delenv('VIBE_AUDIT_DISABLED', raising=False)
    mod = _load_app_server()
    assert mod._AUDIT is not None, '未禁用审计时应初始化实例'
    monkeypatch.setattr(mod, 'SETTINGS_P', str(tmp_path / 'settings.json'))
    Path(mod.SETTINGS_P).write_text(json.dumps(
        {'model': 'm0', 'base_url': 'https://llm.test/v1',
         'api_key': 'sk-test'}), encoding='utf-8')

    class _FakeAgent:
        def try_inject(self, msg):
            return None

    monkeypatch.setattr(mod, '_AGENT', _FakeAgent())
    monkeypatch.setattr(mod, 'urlopen',
                        lambda req, timeout=None: _FastResp(_SSE_BODY))
    srv = ThreadingHTTPServer(('127.0.0.1', 0), mod.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        _post_chat(f'http://127.0.0.1:{srv.server_address[1]}', '你好')
    finally:
        srv.shutdown()

    files = list(Path(tmp_path / 'audit').glob('audit-*.jsonl'))
    assert files, '审计应写入 VIBE_AUDIT_DIR（目录可配置）'
    lines = [json.loads(l) for l in files[0].read_text(encoding='utf-8').splitlines() if l.strip()]
    events = [l for l in lines if l.get('event') == 'chat_stream_done']
    assert events, '流式请求应补记 chat_stream_done 事件'
    assert isinstance(events[-1].get('ms'), int) and events[-1]['ms'] >= 0, (
        'ms 应为非负真实总耗时，实际 {!r}'.format(events[-1].get('ms')))


def test_chat_stream_done_duration_has_one_ms_floor(app, monkeypatch):
    """已完成的流式请求即使耗时不足 1ms，也不能记录成 0ms。"""
    method = app.PostRouteMixin._log_chat_stream_done
    route_module = importlib.import_module(method.__module__)

    class _FixedClock:
        @staticmethod
        def time():
            return 1.0

    class _Audit:
        def __init__(self):
            self.events = []

        def log(self, **event):
            self.events.append(event)

    monkeypatch.setattr(route_module, "time", _FixedClock)
    handler = object.__new__(app.PostRouteMixin)
    handler._req_t0 = 1.0
    audit = _Audit()
    handler._log_chat_stream_done(type("App", (), {"_AUDIT": audit})())

    assert audit.events == [{
        "event": "chat_stream_done",
        "method": "POST",
        "path": "/api/chat",
        "status": 200,
        "ms": 1,
    }]
