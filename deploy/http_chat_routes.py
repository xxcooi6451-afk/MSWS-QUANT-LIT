"""Streaming chat route handlers for the Vibe server."""
from __future__ import annotations

import contextlib
import json
import logging
import time
from urllib.error import HTTPError, URLError

# 上游 LLM 建连/首包；读超时过短会把慢模型/代理误判为 llm_error
_LLM_STREAM_TIMEOUT_S = 60.0


class ChatRouteMixin:
    def _build_chat_messages(self, message, history, system_prompt):
        messages = [{'role': 'system', 'content': system_prompt}]
        for item in history[-20:]:
            if (isinstance(item, dict) and item.get('role') in ('user', 'assistant')
                    and item.get('content')):
                messages.append({'role': item['role'], 'content': item['content']})
        if not any(item['role'] == 'user' and item['content'] == message
                   for item in messages):
            messages.append({'role': 'user', 'content': message})
        return messages

    def _send_chat_sse_headers(self):
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
        self.send_header('Cache-Control', 'no-cache')
        # 流式响应无 Content-Length、非 chunked：SSE 体只能靠连接关闭终止。
        self.send_header('Connection', 'close')
        self.send_header('X-Accel-Buffering', 'no')
        self.end_headers()
        self.close_connection = True

    def _inject_chat_context(self, app, message, messages):
        # 注入在响应头之后、payload 序列化之前：网络 I/O 不阻塞响应头。
        injected = app._AGENT.try_inject(message)
        if injected is not None:
            messages.append({
                'role': 'user',
                'content': f'【工具结果】\n{injected}\n\n请结合以上数据回答。',
            })

    def _build_chat_request(self, app, cfg, key, messages):
        payload = json.dumps({
            'model': app._model_for(cfg), 'messages': messages,
            'temperature': cfg['temperature'], 'stream': True,
        }).encode('utf-8')
        return app.Request(
            cfg['base_url'].rstrip('/') + '/chat/completions',
            data=payload,
            headers={
                'Content-Type': 'application/json',
                'Authorization': 'Bearer ' + key,
                'Accept': 'text/event-stream',
            },
        )

    def _write_sse(self, body):
        self.wfile.write(body)
        self.wfile.flush()

    def _read_chat_chunk(self, response):
        try:
            return response.read(8192)
        except TimeoutError:
            self._write_sse(b': ping\n\n')
            return None

    def _append_chat_chunk(self, buffer, chunk):
        buffer += chunk.replace(b'\r\n', b'\n')
        if len(buffer) > 1024 * 1024:
            logging.warning("SSE buffer overflow, truncating")
            return b''
        return buffer

    def _forward_chat_event(self, event):
        line = event.strip()
        if not line.startswith(b'data:'):
            return False
        payload = line[5:].strip()
        if payload == b'[DONE]':
            self._write_sse(b'data: [DONE]\n\n')
            return True
        try:
            data = json.loads(payload.decode('utf-8', 'ignore'))
            choice = data.get('choices', [{}])[0]
            delta = ((choice.get('delta') or {}).get('content')
                      or (choice.get('message') or {}).get('content') or '')
            if delta:
                self._write_sse((
                    'data: {}\n\n'.format(json.dumps({'delta': delta}))
                ).encode('utf-8'))
        except Exception:
            pass
        return False

    def _forward_chat_events(self, buffer):
        while True:
            event, separator, buffer = buffer.partition(b'\n\n')
            if not separator:
                break
            if self._forward_chat_event(event):
                return b'', True
        return buffer, False

    def _stream_chat_response(self, response):
        buffer = b''
        while True:
            chunk = self._read_chat_chunk(response)
            if chunk is None:
                continue
            if not chunk:
                break
            buffer = self._append_chat_chunk(buffer, chunk)
            buffer, done = self._forward_chat_events(buffer)
            if done:
                return

    def _format_llm_upstream_error(self, exc: BaseException) -> str:
        """把上游异常收成可展示文案（不含密钥）。"""
        if isinstance(exc, HTTPError):
            body = ''
            try:
                body = exc.read().decode('utf-8', 'ignore')[:500]
            except Exception:
                body = ''
            detail = ''
            if body:
                try:
                    payload = json.loads(body)
                    err = payload.get('error')
                    if isinstance(err, dict):
                        detail = str(err.get('message') or err.get('type') or '')
                    elif isinstance(err, str):
                        detail = err
                    else:
                        detail = str(
                            payload.get('message')
                            or payload.get('msg')
                            or ''
                        )
                except Exception:
                    detail = body.strip()[:200]
            if detail:
                return f'上游 LLM HTTP {exc.code}：{detail}'
            return f'上游 LLM HTTP {exc.code}'
        if isinstance(exc, URLError):
            reason = getattr(exc, 'reason', exc)
            if isinstance(reason, TimeoutError) or 'timed out' in str(reason).lower():
                return f'上游 LLM 超时（{_LLM_STREAM_TIMEOUT_S:.0f}s）'
            return f'上游 LLM 网络错误：{reason}'
        if isinstance(exc, TimeoutError):
            return f'上游 LLM 超时（{_LLM_STREAM_TIMEOUT_S:.0f}s）'
        return f'上游 LLM 调用失败：{type(exc).__name__}'

    def _write_chat_stream_error(self, message: str = 'llm_error'):
        with contextlib.suppress(Exception):
            self._write_sse((
                'data: {}\n\n'.format(json.dumps(
                    {'error': message or 'llm_error'}, ensure_ascii=False
                ))
            ).encode('utf-8'))

    def _log_chat_stream_done(self, app):
        if app._AUDIT is None:
            return
        with contextlib.suppress(Exception):
            app._AUDIT.log(
                event='chat_stream_done', method='POST', path='/api/chat',
                status=200,
                ms=max(1, int((time.time() - getattr(self, '_req_t0', time.time())) * 1000)),
            )

    def chat(self, d):
        app = self._runtime()
        message = (d.get('message') or '').strip()
        if not message:
            return self._json({'error': '消息为空'}, 400)
        cfg = app.get_settings()
        key = app._get_sensitive_setting('api_key', 'OPENAI_API_KEY')
        if not key:
            return self._json({'error': 'API Key 未配置，请先在设置页填写'}, 400)

        messages = self._build_chat_messages(
            message, d.get('history') or [], cfg['system_prompt']
        )
        self._send_chat_sse_headers()
        self._inject_chat_context(app, message, messages)
        request = self._build_chat_request(app, cfg, key, messages)
        try:
            # 勿复用 SSE_HEARTBEAT_S(10s)：那是读空闲心跳粒度，作建连超时会误杀慢首包
            with app.urlopen(request, timeout=_LLM_STREAM_TIMEOUT_S) as response:
                self._stream_chat_response(response)
        except Exception as exc:
            logging.exception('chat upstream LLM failed')
            self._write_chat_stream_error(self._format_llm_upstream_error(exc))
        finally:
            self._log_chat_stream_done(app)
