"""P3-1 契约补测：阿祖 Agent 只读工具 dispatch。

- 模块级：注入内存假 core/sector_radar + tmp 目录装配 Agent，零网络零真实文件。
- API 级：monkeypatch app 模块的 _AGENT 与 urlopen，验证 chat 命中注入 / 未命中普通聊天 / 失败降级。
  chat 是 SSE 长连接：读到 [DONE] 即停（同 test_dual_model_settings 的纪律）。

红线：本任务只补测试，不改并行会话的在途实现（deploy/agent、app_server 注入段）。
"""
import importlib.util
import json
import os
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen as real_urlopen

import pytest

from deploy.agent.tools import build_agent

ROOT = Path(__file__).resolve().parents[2]


# ── 内存假依赖 ──────────────────────────────────────────────

class _FakeCore:
    def norm_code(self, c):
        c = str(c)
        return c + '.SH' if c.startswith('6') else c + '.SZ'

    def tencent_quotes(self, codes):
        return {codes[0]: {'name': '贵州茅台', 'price': 1688.0, 'pct': 1.23}}


class _BoomCore(_FakeCore):
    def tencent_quotes(self, codes):
        raise RuntimeError('行情源超时')


class _FakeRadar:
    def get_sector_radar(self, board_name=None, tab='all'):
        return {'trade_date': '2026-09-17',
                'items': [{'name': '白酒', 'pct': 1.5, 'mrs': 3.2,
                           'main_inflow': 5e8}]}


def _build(agent_core=None, tmp_path=None):
    """装配 Agent：tmp 目录三件套（runs/attribution/dashboard）。"""
    return build_agent(agent_core or _FakeCore(), _FakeRadar(),
                       str(tmp_path / 'runs'),
                       attribution_dir=str(tmp_path / 'attr'),
                       dashboard_dir=str(tmp_path / 'dash'))


@pytest.fixture
def agent(tmp_path):
    return _build(tmp_path=tmp_path)


# ── 模块级：意图路由 ────────────────────────────────────────

def test_route_keyword_anchored(agent):
    assert agent.route('600519 现在行情多少') == 'quote'
    assert agent.route('帮我看看最近的回测结果') == 'backtest'
    assert agent.route('今天板块雷达怎么样') == 'sector_radar'
    assert agent.route('查一下多因子归因结果') == 'factor_attribution'
    assert agent.route('打开统一看板') == 'unified_dashboard'
    # 非命中：普通闲聊回退
    assert agent.route('今天天气怎么样') is None
    assert agent.route('你好') is None


def test_route_priority_factor_over_backtest(agent):
    # 同时含"回测"与"归因"：归因优先级更高
    assert agent.route('上次回测的多因子归因如何') == 'factor_attribution'


# ── 模块级：工具行为 ────────────────────────────────────────

def test_quote_hit_returns_structured_fields(agent):
    out = agent.run('quote', '600519 现价多少')
    assert out.startswith('[行情]')
    assert '贵州茅台' in out and '600519' in out
    assert '1688.000' in out and '+1.23%' in out


def test_tool_failure_degrades_to_text_not_exception(tmp_path):
    boom = _build(agent_core=_BoomCore(), tmp_path=tmp_path)
    out = boom.run('quote', '600519 行情')
    assert out.startswith('[工具 quote]') and '行情获取失败' in out
    # 参数缺失同样降级为提示文本
    agent = _build(tmp_path=tmp_path)
    out2 = agent.run('quote', '随便聊聊')
    assert out2.startswith('[工具 quote]') and '6 位' in out2


def test_backtest_reads_runs_dir(agent, tmp_path):
    runs = tmp_path / 'runs'
    runs.mkdir()
    (runs / 'r1.json').write_text(json.dumps({
        'id': 'r1', 'symbol': '600519.SH', 'strategy_type': 'MA',
        'start': '2025-01-01', 'end': '2025-06-01', 'created': 2,
        'metrics': {'total_return': 12.3, 'max_drawdown': -4.5,
                    'sharpe': 1.1}, 'engine_version': 'v2'}),
        encoding='utf-8')
    (runs / 'r2.json').write_text(json.dumps({
        'id': 'r2', 'symbol': '000001.SZ', 'strategy_type': 'RSI',
        'start': '2025-01-01', 'end': '2025-03-01', 'created': 1,
        'metrics': {'total_return': -2.0, 'max_drawdown': -6.0,
                    'sharpe': -0.3}}), encoding='utf-8')
    out = agent.run('backtest', '看看回测结果')
    assert '[回测结果]' in out and '600519.SH' in out and '12.30%' in out
    # 按代码过滤
    out_f = agent.run('backtest', '000001 的回测结果')
    assert '000001.SZ' in out_f and '600519.SH' not in out_f


def test_try_inject_non_hit_returns_none(agent):
    # 未命中：返回 None，chat 侧不注入任何上下文
    assert agent.try_inject('今天天气怎么样') is None


def test_try_inject_swallows_unexpected_error(agent, monkeypatch):
    # 兜底红线：非 ToolError 的意外异常也必须降级为文本，绝不逃逸撕碎 SSE
    def boom(self, name, msg):
        raise RuntimeError('行情源崩溃')

    monkeypatch.setattr(type(agent), 'run', boom)
    out = agent.try_inject('600519 现在行情多少')
    assert out.startswith('[工具 quote]') and '行情源崩溃' in out


# ── 模块级：只读白名单红线 ──────────────────────────────────

def test_registry_exactly_five_readonly_tools(agent):
    assert sorted(agent._registry.names()) == [
        'backtest', 'factor_attribution', 'quote', 'sector_radar',
        'unified_dashboard']


def test_tools_are_readonly_no_fs_mutation(agent, tmp_path):
    runs = tmp_path / 'runs'
    runs.mkdir()
    (runs / 'r1.json').write_text(json.dumps({'id': 'r1', 'symbol': '600519.SH'}),
                                  encoding='utf-8')
    dash = tmp_path / 'dash'
    dash.mkdir()
    (dash / 'b.html').write_text('<html></html>', encoding='utf-8')

    def snapshot():
        snap = {}
        for root, _dirs, files in os.walk(tmp_path):
            for f in files:
                p = os.path.join(root, f)
                snap[p] = os.path.getmtime(p)
        return snap

    before = snapshot()
    for name in agent._registry.names():
        agent.run(name, '600519 全部查一遍')
    assert snapshot() == before  # 执行全部工具后目录零变化


# ── API 级：chat 注入链路 ──────────────────────────────────

def _load_app_server():
    spec = importlib.util.spec_from_file_location(
        'app_server_p31', str(ROOT / 'deploy' / 'app_server.py'))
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
    # 用内存假 Agent 顶替真实 _AGENT（真实 core 会走网络）
    fake_agent = build_agent(_FakeCore(), _FakeRadar(), str(tmp_path / 'runs'),
                             attribution_dir=str(tmp_path / 'attr'),
                             dashboard_dir=str(tmp_path / 'dash'))
    monkeypatch.setattr(mod, '_AGENT', fake_agent)
    return mod


@pytest.fixture
def server(app):
    srv = ThreadingHTTPServer(('127.0.0.1', 0), app.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f'http://127.0.0.1:{srv.server_address[1]}'
    srv.shutdown()
    srv.server_close()


class _FakeResp:
    def __init__(self, body: bytes):
        self._b = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, n=-1):
        if n is None or n < 0:
            b, self._b = self._b, b''
            return b
        b, self._b = self._b[:n], self._b[n:]
        return b


def _make_urlopen(captured):
    body = (json.dumps({'choices': [{'delta': {'content': '好的'}}]})
            .encode('utf-8'))
    body = b'data: ' + body + b'\n\ndata: [DONE]\n\n'

    def fake(req, timeout=None):
        captured.append(json.loads(req.data.decode('utf-8')))
        return _FakeResp(body)
    return fake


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


def test_chat_hit_injects_tool_context(app, server, monkeypatch):
    captured = []
    monkeypatch.setattr(app, 'urlopen', _make_urlopen(captured))
    out = _post_chat(server, '600519 现在行情多少')
    assert '[DONE]' in out
    assert len(captured) == 1
    msgs = captured[0]['messages']
    injected = [m['content'] for m in msgs
                if m['role'] == 'user' and '【工具结果】' in m['content']]
    assert injected, '命中工具应注入【工具结果】上下文'
    assert '[行情] 贵州茅台(600519)' in injected[0]


def test_chat_non_hit_plain_chat(app, server, monkeypatch):
    captured = []
    monkeypatch.setattr(app, 'urlopen', _make_urlopen(captured))
    out = _post_chat(server, '你好，随便聊聊')
    assert '[DONE]' in out
    assert len(captured) == 1
    assert not any('【工具结果】' in m['content']
                   for m in captured[0]['messages'])


def test_chat_tool_failure_still_answers(app, server, monkeypatch):
    class _DegradedAgent:
        """模拟 try_inject 内部兜底后的降级输出（真实实现绝不抛异常）。"""

        def try_inject(self, msg):
            return '[工具 quote] 内部异常'

    monkeypatch.setattr(app, '_AGENT', _DegradedAgent())
    captured = []
    monkeypatch.setattr(app, 'urlopen', _make_urlopen(captured))
    out = _post_chat(server, '600519 行情')
    assert '[DONE]' in out  # 工具异常不破坏 SSE 流
    injected = [m['content'] for m in captured[0]['messages']
                if '【工具结果】' in m['content']]
    assert injected and '内部异常' in injected[0]
