"""Real-time risk metrics SSE streaming route handlers."""
from __future__ import annotations

import json
import logging
import threading
import time
from urllib.parse import parse_qs

# fmt: on


class RiskSSEMixin:
    """SSE streaming for real-time risk metrics."""

    def _send_sse_headers(self):
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('Connection', 'close')
        self.send_header('X-Accel-Buffering', 'no')
        self.end_headers()
        self.close_connection = True

    def _write_sse(self, body: bytes):
        self.wfile.write(body)
        self.wfile.flush()

    def _send_sse_event(self, data: dict, event: str = None):
        """Send a single SSE event."""
        lines = []
        if event:
            lines.append(f'event: {event}')
        lines.append(f'data: {json.dumps(data, ensure_ascii=False)}')
        lines.append('')
        self._write_sse(('\n'.join(lines) + '\n').encode('utf-8'))

    def _handle_risk_stream(self, u):
        """SSE stream for real-time risk metrics."""
        q = parse_qs(u.query)
        portfolio = q.get('portfolio', [''])[0]
        interval = int(q.get('interval', ['5'])[0])  # seconds
        if not portfolio:
            self._json({'error': 'portfolio 参数必填'}, 400)
            return

        self._send_sse_headers()
        self._send_sse_event({'type': 'connected', 'portfolio': portfolio}, 'connected')

        # Background thread for periodic updates
        stop_event = threading.Event()

        def stream_worker():
            while not stop_event.is_set():
                try:
                    # Compute risk metrics
# fmt: off
# fmt: on
                    from quant.data.factor_store import load_factor_panel as lfp
                    from quant.data.factor_store import load_price_panel as lpp
                    from quant.factors_zoo.evaluation.risk_metrics import (
                        compute_historical_var,
                        compute_max_drawdown,
                        compute_monte_carlo_var,
                    )

                    factor_panel = lfp(portfolio)
                    if factor_panel is None or factor_panel.empty:
                        return
                    price_panel = lpp(factor_panel.columns.tolist())
                    if price_panel is None or price_panel.empty:
                        return

                    factor_returns = factor_panel.iloc[:, 0].pct_change().dropna()
                    price_returns = price_panel.iloc[:, 0].pct_change().dropna()

                    common_dates = factor_returns.index
                    common_dates = common_dates.intersection(price_returns.index)
                    if len(common_dates) < 30:
                        return

                    price_rets = price_returns.loc[common_dates]

                    # Compute risk metrics
                    var_result = compute_historical_var(price_rets, 0.95)
                    mc_result = compute_monte_carlo_var(
                        price_rets, n_paths=2000, seed=42)
                    max_dd = compute_max_drawdown(price_rets)
                    vol = float(price_rets.std() * (252 ** 0.5))

                    # Send update
                    self._send_sse_event({
                        'type': 'risk_update',
                        'timestamp': time.time(),
                        'portfolio': portfolio,
                        'var_95': var_result.var_value,
                        'cvar_95': var_result.cvar_value,
                        'max_drawdown': float(max_dd),
                        'volatility': vol,
                        'mc_var_95': mc_result.var_95,
                        'mc_cvar_95': mc_result.cvar_95,
                    }, 'risk_update')

                    # Heartbeat
                    self._send_sse_event(
                        {'type': 'heartbeat', 'ts': time.time()},
                        'heartbeat'
                    )

                except Exception as exc:
                    logger = logging.getLogger(__name__)
                    logger.exception('Risk stream error for %s', portfolio)
                    self._send_sse_event(
                        {'type': 'error', 'message': str(exc)},
                        'error'
                    )
                    break

                # Wait for next interval or stop
                stop_event.wait(interval)

        thread = threading.Thread(target=stream_worker, daemon=True)
        thread.start()

        # Keep connection alive until client disconnects
        try:
            while thread.is_alive():
                time.sleep(1)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            stop_event.set()
        finally:
            stop_event.set()
            thread.join(timeout=2)

    def _handle_risk_stream_get(self, u):
        """Handle GET /api/risk/stream endpoint."""
        if u.path == '/api/risk/stream':
            self._handle_risk_stream(u)
            return True
        return False
