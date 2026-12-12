"""S-3 契约：CSRF Double-Submit 必须「header == cookie」双因子校验。

红线：
  1. 仅持有合法 csrftoken cookie 而不带 X-CSRF-Token header 的请求必须拒绝
     （浏览器跨站表单会自动带 cookie → 只查 cookie 等于无 CSRF 防护）。
  2. header 与 cookie 不一致必须拒绝。
  3. header 与 cookie 一致且 token 在服务端 store 中签核 → 放行。
  4. 客户端完全没有 csrftoken cookie（纯 API 客户端/首访）→ 豁免放行。
  5. VIBE_DISABLE_CSRF=1 → 放行（调试开关）。
附带静态文件路径穿越与 backtest/result rid 校验的 HTTP 级回归。
"""
import importlib.util
import json
import os
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_app():
    spec = importlib.util.spec_from_file_location(
        "app_server_csrf", str(ROOT / "deploy" / "app_server.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeHeaders:
    def __init__(self, mapping=None, cookies=None):
        self._m = {k.lower(): v for k, v in (mapping or {}).items()}
        self._cookies = cookies or []

    def get(self, key, default=None):
        return self._m.get(key.lower(), default)

    def get_all(self, key):
        if key.lower() == 'cookie':
            return list(self._cookies)
        v = self._m.get(key.lower())
        return [v] if v is not None else None


class _FakeReq:
    def __init__(self, headers):
        self.headers = headers


@pytest.fixture
def app():
    os.environ.pop('VIBE_DISABLE_CSRF', None)
    mod = _load_app()
    yield mod


def _issue(app):
    return app._gen_csrf_token()


class TestValidateCsrfUnit:
    def test_cookie_without_header_rejected(self, app):
        token = _issue(app)
        req = _FakeReq(_FakeHeaders(cookies=[f'csrftoken={token}']))
        assert app._validate_csrf(req) is False

    def test_header_mismatch_rejected(self, app):
        token = _issue(app)
        req = _FakeReq(_FakeHeaders({'X-CSRF-Token': '0' * 32},
                                    cookies=[f'csrftoken={token}']))
        assert app._validate_csrf(req) is False

    def test_header_equals_cookie_unknown_token_rejected(self, app):
        """header==cookie 但 token 不在 store（伪造）→ 拒绝。"""
        fake = 'a' * 32
        req = _FakeReq(_FakeHeaders({'X-CSRF-Token': fake},
                                    cookies=[f'csrftoken={fake}']))
        assert app._validate_csrf(req) is False

    def test_header_equals_cookie_valid_passes(self, app):
        token = _issue(app)
        req = _FakeReq(_FakeHeaders({'X-CSRF-Token': token},
                                    cookies=[f'csrftoken={token}']))
        assert app._validate_csrf(req) is True

    def test_no_cookie_exempt(self, app):
        req = _FakeReq(_FakeHeaders())
        assert app._validate_csrf(req) is True

    def test_disable_env_exempt(self, app, monkeypatch):
        monkeypatch.setenv('VIBE_DISABLE_CSRF', '1')
        token = _issue(app)
        req = _FakeReq(_FakeHeaders(cookies=[f'csrftoken={token}']))
        assert app._validate_csrf(req) is True


@pytest.fixture
def server(tmp_path, monkeypatch):
    os.environ['VIBE_AUTH_DISABLED'] = '1'
    app = _load_app()
    monkeypatch.setattr(app, 'SETTINGS_P', str(tmp_path / 'settings.json'))
    monkeypatch.setattr(app, 'STRAT_P', str(tmp_path / 'strategies.json'))
    monkeypatch.setattr(app, 'PORTF_P', str(tmp_path / 'portfolio.json'))
    monkeypatch.setattr(app, 'RUNS_D', str(tmp_path))
    srv = ThreadingHTTPServer(('127.0.0.1', 0), app.H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield 'http://127.0.0.1:%d' % srv.server_address[1]
    srv.shutdown()
    srv.server_close()
    os.environ.pop('VIBE_AUTH_DISABLED', None)


def _raw(method, url, body=None, headers=None):
    data = json.dumps(body).encode() if body is not None else None
    hdrs = dict(headers or {})
    if data is not None:
        hdrs.setdefault('Content-Type', 'application/json')
    req = Request(url, data=data, headers=hdrs)
    try:
        with urlopen(req, timeout=30) as resp:
            return resp.status, resp.headers, resp.read()
    except HTTPError as e:
        return e.code, e.headers, e.read()


def _get_csrf_cookie(base):
    code, hdrs, _ = _raw('GET', base + '/')
    assert code == 200
    set_cookie = hdrs.get_all('Set-Cookie') or []
    for sc in set_cookie:
        for part in sc.split(';'):
            part = part.strip()
            if part.startswith('csrftoken='):
                return part.split('=', 1)[1]
    raise AssertionError(f'no csrftoken cookie: {set_cookie!r}')


class TestCsrfHttp:
    def test_post_with_cookie_but_no_header_403(self, server):
        token = _get_csrf_cookie(server)
        code, _, _ = _raw('POST', server + '/api/settings', {'x': 1},
                          headers={'Cookie': f'csrftoken={token}'})
        assert code == 403

    def test_post_cookie_plus_matching_header_passes(self, server):
        token = _get_csrf_cookie(server)
        code, _, _ = _raw('POST', server + '/api/settings', {'x': 1},
                          headers={'Cookie': f'csrftoken={token}',
                                   'X-CSRF-Token': token})
        assert code == 200

    def test_post_cookie_plus_wrong_header_403(self, server):
        token = _get_csrf_cookie(server)
        code, _, _ = _raw('POST', server + '/api/settings', {'x': 1},
                          headers={'Cookie': f'csrftoken={token}',
                                   'X-CSRF-Token': 'f' * 32})
        assert code == 403

    def test_post_no_cookie_exempt(self, server):
        code, _, _ = _raw('POST', server + '/api/settings', {'x': 1})
        assert code == 200


class TestPathTraversalGuards:
    def test_static_parent_dir_forbidden(self, server):
        code, _, _ = _raw('GET', server + '/views/../app_server.py')
        assert code in (403, 404)

    def test_static_encoded_dotdot_not_serviced(self, server):
        code, _, _ = _raw('GET', server + '/views/%2e%2e/app_server.py')
        assert code in (403, 404)

    def test_backtest_result_traversal_404(self, server):
        for rid in ('../settings', '..%2fsecrets', '..\\\\etc', 'a/b'):
            code, _, _ = _raw('GET', server + '/api/backtest/result?id=' + rid)
            assert code == 404, rid
