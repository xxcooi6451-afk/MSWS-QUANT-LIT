"""P4-2 契约：失败任务可视化（审计日志 → 失败列表）。

- 模块级：read_recent 按 status 下限过滤、倒序、限量、跨日合并、坏行容错。
- API 级：GET /api/audit/failures 返回 items 列表，仅含 status>=400 的记录。

红线：只读读取，绝不修改/删除审计文件。
"""
import importlib.util
import json
import os
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

import pytest

from deploy.audit_log import AuditLogger, read_recent

ROOT = Path(__file__).resolve().parents[2]


# ── 模块级 ──────────────────────────────────────────────────

def _mk(base, day, rows):
    fp = Path(base) / (f'audit-{day}.jsonl')
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text('\n'.join(json.dumps(r, ensure_ascii=False)
                            for r in rows) + '\n', encoding='utf-8')


def _today():
    return time.strftime('%Y%m%d')


def test_read_recent_filters_by_min_status(tmp_path):
    _mk(tmp_path, _today(), [
        {'ts': 1, 'path': '/api/a', 'status': 200},
        {'ts': 2, 'path': '/api/b', 'status': 401},
        {'ts': 3, 'path': '/api/c', 'status': 500},
    ])
    got = read_recent(str(tmp_path), min_status=400)
    assert [g['path'] for g in got] == ['/api/c', '/api/b']  # 倒序


def test_read_recent_newest_first_and_limit(tmp_path):
    _mk(tmp_path, _today(), [{'ts': i, 'path': '/api/x%d' % i, 'status': 500}
                             for i in range(10)])
    got = read_recent(str(tmp_path), limit=3, min_status=400)
    assert [g['ts'] for g in got] == [9, 8, 7]


def test_read_recent_cross_day_and_bad_line_tolerant(tmp_path):
    _mk(tmp_path, _today(), [{'ts': 9, 'path': '/api/new', 'status': 401}])
    yday = time.strftime('%Y%m%d',
                         time.localtime(time.time() - 86400))
    fp = Path(tmp_path) / (f'audit-{yday}.jsonl')
    fp.write_text(json.dumps({'ts': 1, 'path': '/api/old',
                              'status': 404}) + '\nnot-json\n',
                  encoding='utf-8')
    got = read_recent(str(tmp_path), min_status=400)
    assert [g['ts'] for g in got] == [9, 1]


def test_read_recent_empty_dir(tmp_path):
    assert read_recent(str(tmp_path / 'nope')) == []


# ── API 级 ──────────────────────────────────────────────────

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
        mod = _load_app('app_server_p42')
    finally:
        if with_auth:
            os.environ['VIBE_AUTH_DISABLED'] = with_auth
    audit_dir = str(tmp_path / 'audit')
    # 预置失败行，再由 API 读出来
    AuditLogger(audit_dir).log(ts=time.time(), method='POST',
                               path='/api/backtest', ip='127.0.0.1',
                               status=500, ms=7)
    AuditLogger(audit_dir).log(ts=time.time(), method='GET',
                               path='/api/strategies', ip='127.0.0.1',
                               status=200, ms=1)
    monkeypatch.setattr(mod, '_AUDIT', AuditLogger(audit_dir))
    return mod


@pytest.fixture
def server(app):
    srv = ThreadingHTTPServer(('127.0.0.1', 0), app.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f'http://127.0.0.1:{srv.server_address[1]}'
    srv.shutdown()


def test_failures_endpoint_returns_only_failures(app, server):
    token = open(ROOT / 'deploy' / 'data' / 'auth_token.txt',
                 encoding='utf-8').read().strip()
    out = json.loads(urlopen(Request(
        server + '/api/audit/failures?limit=10',
        headers={'Authorization': 'Bearer ' + token})).read().decode('utf-8'))
    items = out['items']
    assert items and all(i['status'] >= 400 for i in items)
    assert items[0]['path'] == '/api/backtest'  # 最新在前
