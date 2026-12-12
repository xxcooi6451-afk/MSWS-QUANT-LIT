"""P4-1 契约：API 操作审计日志（JSONL 结构化）。

- 模块级：AuditLogger 追加写、按日切分文件、字段齐全、异常静默。
- API 级：POST 请求落审计行（含状态码与 body key 列表），绝不泄露 body value；
  /api/health 免记；401 未带 token 也留痕。

红线：本任务不改并行会话在途的 deploy/agent 与注入段，只动审计模块 + 钩子。
"""
import importlib.util
import json
import os
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from deploy.audit_log import AuditLogger

ROOT = Path(__file__).resolve().parents[2]


# ── 模块级 ──────────────────────────────────────────────────

def test_audit_logger_appends_jsonl(tmp_path):
    lg = AuditLogger(str(tmp_path))
    lg.log(ts=1000.0, method='POST', path='/api/settings', ip='127.0.0.1',
           status=200, ms=3)
    lg.log(ts=1001.0, method='GET', path='/api/strategies', ip='127.0.0.1',
           status=200, ms=1)
    files = list(tmp_path.glob('audit-*.jsonl'))
    assert len(files) == 1
    lines = files[0].read_text(encoding='utf-8').strip().split('\n')
    assert len(lines) == 2
    e0 = json.loads(lines[0])
    assert e0['path'] == '/api/settings' and e0['status'] == 200
    assert set(e0) >= {'ts', 'method', 'path', 'ip', 'status', 'ms'}


def test_audit_logger_custom_filename_date_and_mkdir(tmp_path):
    sub = tmp_path / 'deep' / 'audit'  # 不存在的目录应自动创建
    lg = AuditLogger(str(sub))
    lg.log(ts=time.time(), method='GET', path='/api/x', ip='::1',
           status=404, ms=0)
    day = time.strftime('%Y%m%d')
    assert (sub / (f'audit-{day}.jsonl')).is_file()


def test_audit_logger_never_raises(tmp_path):
    lg = AuditLogger(os.path.join(str(tmp_path), ''))  # 异常路径
    lg.log(ts=1.0, method='GET', path='/api/x', ip='', status=200, ms=0)
    # 不应抛异常即通过


def test_audit_logger_backfills_ts_and_ts_iso(tmp_path):
    """缺 ts/ts_iso 的事件应自动补齐（时间线分析依赖 ts_iso；调用点无需重复传）。

    现状缺口：auth_disabled_used / auth_login / auth_logout / auth_reauth_forced /
    chat_stream_done 等事件级调用均不传 ts/ts_iso → 巡检时间线中 ts_iso=None 不可排序。
    """
    lg = AuditLogger(str(tmp_path))
    lg.log(event='auth_disabled_used', mode='VIBE_AUTH_DISABLED=1',
           risk='medium', method='init', path='/server/startup')
    files = list(tmp_path.glob('audit-*.jsonl'))
    assert files
    e0 = json.loads(files[0].read_text(encoding='utf-8').strip())
    assert isinstance(e0.get('ts'), (int, float)) and e0['ts'] > 0, (
        '缺 ts 的事件应自动补齐 time.time()，实际 {!r}'.format(e0.get('ts')))
    assert e0.get('ts_iso'), '缺 ts_iso 的事件应自动补齐（时间线分析依赖）'
    from datetime import datetime
    parsed = datetime.strptime(e0['ts_iso'], '%Y-%m-%dT%H:%M:%S')
    assert abs(parsed.timestamp() - time.time()) < 60, (
        'ts_iso 应接近写入时刻（±60s），实际 {}'.format(e0['ts_iso']))


def test_audit_logger_preserves_existing_ts_iso(tmp_path):
    """已有显式 ts/ts_iso 的事件不被覆盖（常规请求审计 _audit() 显式传入的字段保持原值）。"""
    lg = AuditLogger(str(tmp_path))
    lg.log(event='custom_probe', ts=1000.0, ts_iso='2009-02-13T23:31:30')
    files = list(tmp_path.glob('audit-*.jsonl'))
    assert files
    e0 = json.loads(files[0].read_text(encoding='utf-8').strip())
    assert e0['ts'] == 1000.0, '已有 ts 不应被覆盖'
    assert e0['ts_iso'] == '2009-02-13T23:31:30', '已有 ts_iso 不应被覆盖'


# ── API 级：真实 HTTP server ────────────────────────────────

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
        mod = _load_app('app_server_audit')
    finally:
        if with_auth:
            os.environ['VIBE_AUTH_DISABLED'] = with_auth
    monkeypatch.setattr(mod, 'SETTINGS_P', str(tmp_path / 'settings.json'))
    monkeypatch.setattr(mod, '_AUDIT',
                        AuditLogger(str(tmp_path / 'audit')))
    return mod


@pytest.fixture
def server(app):
    srv = ThreadingHTTPServer(('127.0.0.1', 0), app.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f'http://127.0.0.1:{srv.server_address[1]}'
    srv.shutdown()


def _audit_lines(app):
    files = sorted(Path(app._AUDIT.base_dir).glob('audit-*.jsonl'))
    if not files:
        return []
    return [json.loads(x) for x in
            files[0].read_text(encoding='utf-8').strip().split('\n')]


def _audit_raw(app):
    files = sorted(Path(app._AUDIT.base_dir).glob('audit-*.jsonl'))
    return files[0].read_text(encoding='utf-8') if files else ''


def test_post_audit_line_no_secret_leak(app, server):
    token = open(ROOT / 'deploy' / 'data' / 'auth_token.txt',
                 encoding='utf-8').read().strip()
    body = json.dumps({'api_key': 'sk-SECRET999', 'model': 'm-x'})
    req = Request(server + '/api/settings', data=body.encode('utf-8'),
                  headers={'Content-Type': 'application/json',
                           'Authorization': 'Bearer ' + token})
    urlopen(req).read()
    recs = [r for r in _audit_lines(app) if r['path'] == '/api/settings']
    assert recs and recs[-1]['status'] == 200
    assert recs[-1]['method'] == 'POST'
    assert 'api_key' in recs[-1].get('detail', {}).get('body_keys', [])
    # 红线脱敏：body value 与 token 绝不落盘
    raw = _audit_raw(app)
    assert 'sk-SECRET999' not in raw and token not in raw


def test_health_not_audited_and_business_get_is(app, server):
    token = open(ROOT / 'deploy' / 'data' / 'auth_token.txt',
                 encoding='utf-8').read().strip()
    urlopen(Request(server + '/api/health')).read()
    urlopen(Request(server + '/api/settings',
                    headers={'Authorization': 'Bearer ' + token})).read()
    paths = [r['path'] for r in _audit_lines(app)]
    assert '/api/health' not in paths
    assert any(p == '/api/settings' for p in paths)


def test_unauthorized_request_also_logged(app, server):
    try:
        urlopen(server + '/api/strategies')
        raise AssertionError('应 401')
    except HTTPError as e:
        assert e.code == 401
    recs = [r for r in _audit_lines(app) if r['path'] == '/api/strategies']
    assert recs and recs[-1]['status'] == 401
