"""P4-2+ 契约：数据源状态接口 GET /api/data/sources。

- 形状：{providers: [...], active: str, status: {name: {ok: bool}}。
- tencent 探针必须出现且 ok 字段为 bool（网络不通也只能 ok=false，不 500）。
- active 回显 settings.data_source。
- 鉴权：未带 token 401（沿用 /api/* 统一守卫）。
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


def _load_app(name):
    spec = importlib.util.spec_from_file_location(
        name, str(ROOT / 'deploy' / 'app_server.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def app(tmp_path, monkeypatch):
    with_auth = os.environ.pop('VIBE_AUTH_DISABLED', None)
    try:
        mod = _load_app('app_server_ds')
    finally:
        if with_auth:
            os.environ['VIBE_AUTH_DISABLED'] = with_auth
    monkeypatch.setattr(mod, 'SETTINGS_P', str(tmp_path / 'settings.json'))
    monkeypatch.setattr(mod, '_AUDIT', None)
    monkeypatch.setattr(mod, '_DS_CACHE', {'ts': 0.0, 'data': None})
    return mod


@pytest.fixture
def server(app):
    srv = ThreadingHTTPServer(('127.0.0.1', 0), app.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f'http://127.0.0.1:{srv.server_address[1]}'
    srv.shutdown()


def _token():
    return open(ROOT / 'deploy' / 'data' / 'auth_token.txt',
                encoding='utf-8').read().strip()


def test_shape_and_tencent_probe(app, server):
    r = urlopen(Request(server + '/api/data/sources',
                        headers={'Authorization': 'Bearer ' + _token()}))
    d = json.loads(r.read().decode('utf-8'))
    assert isinstance(d['providers'], list)
    assert isinstance(d['active'], str) and d['active']
    assert 'tencent' in d['status']
    assert isinstance(d['status']['tencent']['ok'], bool)


def test_active_echoes_settings(app, server):
    Path(app.SETTINGS_P).write_text(
        json.dumps({'data_source': 'demo_src', 'api_key': 'x'}),
        encoding='utf-8')
    r = urlopen(Request(server + '/api/data/sources',
                        headers={'Authorization': 'Bearer ' + _token()}))
    d = json.loads(r.read().decode('utf-8'))
    assert d['active'] == 'demo_src'


def test_requires_auth(app, server):
    try:
        urlopen(server + '/api/data/sources')
        raise AssertionError('应 401')
    except HTTPError as e:
        assert e.code == 401
