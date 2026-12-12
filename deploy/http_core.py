"""Core HTTP concerns: request setup, auth, audit, response, and dispatch."""
from __future__ import annotations

import contextlib
import json
import logging
import os
import time
from urllib.parse import urlparse


class HTTPCoreMixin:
    def _runtime(self):
        """Return the module that assembled this handler class."""
        return self.runtime
    def log_message(self, *a): logging.info('%s - %s', self.address_string(), a[0] if a else '')


    def setup(self):
        self._runtime()
        self._req_t0 = time.time()
        self._body_keys = None
        # Round 7 audit: req_id 用于跨日志关联单次请求
        try:
            import uuid as _uuid
            self._req_id = _uuid.uuid4().hex[:12]
        except Exception:
            self._req_id = ''
        return super().setup()


    def send_response(self, code, message=None):
        app = self._runtime()
        # P4-1：响应时统一落审计行（覆盖全部返回路径，含 401/500）
        super().send_response(code, message)
        app._send_security_headers(self)
        self._audit(code)


    def _audit(self, code):
        app = self._runtime()
        try:
            p = urlparse(self.path).path
            ms = int((time.time() - getattr(self, '_req_t0', time.time())) * 1000)
            # MEDIUM-4: 进程内指标
            app._METRICS.inc('http_requests_total')
            app._METRICS.observe('http_request_duration_ms', float(ms))
            if code >= 400:
                app._METRICS.inc('http_errors_total')
                app._METRICS.inc(f'http_error_{min(code // 100 * 100, 599)}')
            # 审计日志（可选）
            if app._AUDIT is None: return
            if not p.startswith('/api/') or p.startswith('/api/health'): return
            ev = {'ts': time.time(),
                  'req_id': getattr(self, '_req_id', ''),
                  'ts_iso': time.strftime('%Y-%m-%dT%H:%M:%S'),
                  'method': self.command, 'path': p,
                  'ip': self.client_address[0], 'status': code,
                  'ms': ms}
            if self._body_keys:
                ev['detail'] = {'body_keys': sorted(self._body_keys)[:20]}
            err = getattr(self, '_json_error', None)
            if err:
                ev.setdefault('detail', {})['error'] = err
            app._AUDIT.log(**ev)
        except Exception:
            pass


    def _authenticate(self, path: str) -> bool:
        app = self._runtime()
        """W3.1: 鉴权检查。失败返回 False（应返回 401）。"""
        # L-3: 同时接受 Authorization 头和 auth_token cookie（HIGH-4 完整闭环）
        return app._AUTH_GUARD.check(
            self.headers.get('Authorization', ''),
            self.client_address[0],
            path,
            cookie_header=self.headers.get('Cookie', ''),
        )


    def _send_cookie_clear(self):
        self._runtime()
        """L-1: 删除 auth_token cookie（登出 / 重认证 / token 过期）。

        通过 Set-Cookie + Max-Age=0 触发浏览器立即过期。
        注意：属性 (Path/HttpOnly/SameSite) 必须与设置时一致，否则浏览器
        不会匹配替换（浏览器按 name+path+domain 区分响应头）。
        """
        self.send_header('Set-Cookie',
            'auth_token=; Max-Age=0; Path=/; HttpOnly; SameSite=Strict')


    def _json(self, obj, code=200):
        app = self._runtime()
        try:
            b = json.dumps(obj, ensure_ascii=False, default=str).encode('utf-8')
        except TypeError:
            logging.exception("JSON serialization failed for type %s", type(obj).__name__)
            b = json.dumps({"error": "serialization_error"}, ensure_ascii=False).encode('utf-8')
            code = 500
        if code >= 400 and isinstance(obj, dict) and obj.get('error'):
            self._json_error = str(obj['error'])[:200]
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        # HIGH-3: 每个 JSON 响应都附送 CSRF cookie，供前端后续请求使用
        app._send_csrf_cookie(self)
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        with contextlib.suppress(BrokenPipeError, ConnectionResetError): self.wfile.write(b)


    def _body(self):
        self._runtime()
        try:
            n = int(self.headers.get('Content-Length', 0) or 0)
        except ValueError:
            return {}
        MAX_BODY_SIZE = 10 * 1024 * 1024   # 10 MB
        if n > MAX_BODY_SIZE:
            return {}
        d = json.loads(self.rfile.read(n) or b'{}') if n else {}
        if isinstance(d, dict): self._body_keys = sorted(d.keys())  # 只记 key，审计脱敏
        return d


    def do_GET(self):
        app = self._runtime()
        u = urlparse(self.path)
        normalized_path = app._normalize_api_path(u.path)
        if normalized_path is None:
            return self._json({'error': 'unsupported_api_version'}, 400)
        p = normalized_path
        if p.startswith('/api/') and p not in (
            '/api/health', '/api/metrics',
            '/api/stockdb/health', '/api/stockdb/smoke',
        ) and not self._authenticate(p):
            return self._json(
                {'error': 'unauthorized',
                 'hint': 'use Authorization: Bearer <token>'}, 401)
        try:
            handlers = (
                self._handle_static_get,
                self._handle_catalog_get,
                self._handle_pool_get,
                self._handle_backtest_get,
                self._handle_audit_get,
                self._handle_sector_get,
                self._handle_capital_flow_get,
                self._handle_hotspot_get,
                self._handle_theme_get,
                self._handle_stocks_get,
                self._handle_valuation_get,
                self._handle_misc_get,
            )
            for handler in handlers:
                if handler(p, u):
                    return None
            return self._err(404)
        except BrokenPipeError:
            pass
        except Exception:
            logging.exception('GET %s', p)
            return self._json({'error': 'internal_error'}, 500)


    def _file(self, fp):
        app = self._runtime()
        ext = os.path.splitext(fp)[1]
        with open(fp, 'rb') as f: b = f.read()
        self.send_response(200)
        self.send_header('Content-Type', app.MIME.get(ext, 'application/octet-stream') + ('; charset=utf-8' if ext in ('.html', '.js', '.css') else ''))
        self.send_header('Content-Length', str(len(b)))
        if ext in ('.html', '.js', '.css'):
            self.send_header('Cache-Control', 'no-cache')
        if ext == '.html':
            # 提前种下 CSRF cookie，保证页面首个 POST（如 chat_archive）即能通过校验
            app._send_csrf_cookie(self)
        self.end_headers()
        with contextlib.suppress(BrokenPipeError, ConnectionResetError): self.wfile.write(b)


    def _err(self, code, msg='not found'):
        self._runtime()
        self._json({'error': msg}, code)
