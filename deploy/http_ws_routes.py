"""WebSocket route handlers for bidirectional real-time communication."""
from __future__ import annotations

import contextlib
import json
import logging
import threading
import time
import uuid
from urllib.parse import parse_qs

try:
    import websockets
    WEBSOCKETS_AVAILABLE = True
except ImportError:
    WEBSOCKETS_AVAILABLE = False
    websockets = None

log = logging.getLogger(__name__)


class WebSocketMixin:
    """WebSocket upgrade and message handling for real-time bidirectional communication."""

    # Class-level storage for active connections
    _ws_connections: dict[str, dict] = {}
    _ws_lock = threading.Lock()

    def _handle_websocket_upgrade(self, u):
        """Handle WebSocket upgrade request."""
        if not WEBSOCKETS_AVAILABLE:
            self._json({"error": "websockets library not installed"}, 501)
            return True

        path = u.path
        if path == "/api/ws/factor_mining":
            return self._handle_factor_mining_ws(u)
        if path == "/api/ws/risk":
            return self._handle_risk_ws(u)
        if path == "/api/ws/portfolio":
            return self._handle_portfolio_ws(u)
        if path == "/api/ws/chat":
            return self._handle_chat_ws(u)
        return False

    def _upgrade_to_websocket(self):
        """Perform WebSocket handshake."""
        # Check for Upgrade header
        upgrade = self.headers.get("Upgrade", "").lower()
        connection = self.headers.get("Connection", "").lower()
        if "websocket" not in upgrade or "upgrade" not in connection:
            return False

        key = self.headers.get("Sec-WebSocket-Key")
        if not key:
            self._err(400, "Missing Sec-WebSocket-Key")
            return False

        import base64
        import hashlib
        accept_key = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()
        ).decode()

        self.send_response(101)
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept_key)
        self.end_headers()

        return True

    def _read_ws_frame(self):
        """Read a WebSocket frame from the client."""
        # Simplified frame reading - in production use websockets library
        data = self.rfile.read(2)
        if not data or len(data) < 2:
            return None

        data[0] & 0x80
        opcode = data[0] & 0x0F
        masked = data[1] & 0x80
        payload_len = data[1] & 0x7F

        if payload_len == 126:
            ext_len = self.rfile.read(2)
            payload_len = int.from_bytes(ext_len, "big")
        elif payload_len == 127:
            ext_len = self.rfile.read(8)
            payload_len = int.from_bytes(ext_len, "big")

        if masked:
            mask = self.rfile.read(4)

        payload = self.rfile.read(payload_len)
        if masked:
            payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))

        if opcode == 0x8:  # Close
            return {"type": "close", "data": None}
        if opcode == 0x1:  # Text
            return {"type": "text", "data": payload.decode("utf-8")}
        if opcode == 0x2:  # Binary
            return {"type": "binary", "data": payload}
        if opcode == 0x9:  # Ping
            return {"type": "ping", "data": None}
        if opcode == 0xA:  # Pong
            return {"type": "pong", "data": None}

        return None

    def _write_ws_frame(self, data: str, opcode: int = 0x1):
        """Write a WebSocket frame to the client."""
        payload = data.encode("utf-8")
        length = len(payload)

        frame = bytearray()
        frame.append(0x80 | opcode)  # FIN + opcode

        if length < 126:
            frame.append(length)
        elif length < 65536:
            frame.append(126)
            frame.extend(length.to_bytes(2, "big"))
        else:
            frame.append(127)
            frame.extend(length.to_bytes(8, "big"))

        frame.extend(payload)
        self.wfile.write(frame)
        self.wfile.flush()

    def _register_ws_connection(self, ws_type: str, handler) -> str:
        """Register a new WebSocket connection."""
        conn_id = str(uuid.uuid4())[:8]
        with self._ws_lock:
            self._ws_connections[conn_id] = {
                "type": ws_type,
                "handler": handler,
                "created": threading.current_thread().ident,
            }
        return conn_id

    def _unregister_ws_connection(self, conn_id: str):
        """Unregister a WebSocket connection."""
        with self._ws_lock:
            self._ws_connections.pop(conn_id, None)

    def _broadcast_ws(self, ws_type: str, message: dict):
        """Broadcast message to all connections of a type."""
        with self._ws_lock:
            for conn in self._ws_connections.values():
                if conn["type"] == ws_type:
                    with contextlib.suppress(Exception):
                        conn["handler"]._write_ws_frame(json.dumps(message))

    # --- Specific WebSocket Handlers ---

    def _handle_factor_mining_ws(self, u):
        """WebSocket for factor mining real-time updates."""
        if not self._upgrade_to_websocket():
            return False

        conn_id = self._register_ws_connection("factor_mining", self)
        q = parse_qs(u.query)
        task_id = q.get("task_id", [""])[0]

        # Send initial connection message
        self._write_ws_frame(json.dumps({
            "type": "connected",
            "conn_id": conn_id,
            "task_id": task_id
        }))

        # Monitor task if provided
        if task_id:
            self._monitor_mining_task(conn_id, task_id)

        # Message loop
        try:
            while True:
                frame = self._read_ws_frame()
                if not frame:
                    break
                if frame["type"] == "close":
                    break
                if frame["type"] == "text":
                    self._handle_ws_message(conn_id, "factor_mining", frame["data"])
                elif frame["type"] == "ping":
                    self._write_ws_frame("", opcode=0xA)  # Pong
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        finally:
            self._unregister_ws_connection(conn_id)

        return True

    def _monitor_mining_task(self, conn_id: str, task_id: str):
        """Monitor mining task and send updates via WebSocket."""
        del conn_id  # 任务线程由调用方生命周期管理，保留旧签名。

        def monitor():
            from quant.services.factor_mining import get_default_task_manager
            task_manager = get_default_task_manager()
            last_status = None
            last_progress = -1

            while True:
                try:
                    task = task_manager.get_task(task_id)
                    if not task:
                        break

                    if task.status != last_status or task.progress != last_progress:
                        self._write_ws_frame(json.dumps({
                            "type": "task_update",
                            "task_id": task_id,
                            "status": task.status,
                            "progress": task.progress,
                            "result": task.result if task.status == "completed" else None,
                            "error": task.error if task.status == "failed" else None,
                        }))
                        last_status = task.status
                        last_progress = task.progress

                    if task.status in ("completed", "failed"):
                        break

                    threading.Event().wait(1)
                except Exception:
                    break

        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()

    def _handle_risk_ws(self, u):
        """WebSocket for real-time risk metrics."""
        if not self._upgrade_to_websocket():
            return False

        conn_id = self._register_ws_connection("risk", self)
        q = parse_qs(u.query)
        portfolio = q.get("portfolio", [""])[0]
        interval = int(q.get("interval", ["5"])[0])

        self._write_ws_frame(json.dumps({
            "type": "connected",
            "conn_id": conn_id,
            "portfolio": portfolio
        }))

        stop_event = threading.Event()

        def stream_worker():
            while not stop_event.is_set():
                try:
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

                    price_rets = price_panel.iloc[:, 0].pct_change().dropna()
                    if len(price_rets) < 30:
                        return

                    var_result = compute_historical_var(price_rets, 0.95)
                    mc_result = compute_monte_carlo_var(price_rets, n_paths=2000, seed=42)
                    max_dd = compute_max_drawdown(price_rets)
                    vol = float(price_rets.std() * (252 ** 0.5))

                    self._write_ws_frame(json.dumps({
                        "type": "risk_update",
                        "timestamp": time.time(),
                        "portfolio": portfolio,
                        "var_95": var_result.var_value,
                        "cvar_95": var_result.cvar_value,
                        "max_drawdown": float(max_dd),
                        "volatility": vol,
                        "mc_var_95": mc_result.var_95,
                        "mc_cvar_95": mc_result.cvar_95,
                    }))

                except Exception as exc:
                    log.exception("Risk WS error for %s", portfolio)
                    self._write_ws_frame(json.dumps({
                        "type": "error",
                        "message": str(exc)
                    }))
                    break

                stop_event.wait(interval)

        thread = threading.Thread(target=stream_worker, daemon=True)
        thread.start()

        try:
            while thread.is_alive():
                frame = self._read_ws_frame()
                if not frame or frame["type"] == "close":
                    break
                if frame["type"] == "ping":
                    self._write_ws_frame("", opcode=0xA)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        finally:
            stop_event.set()
            self._unregister_ws_connection(conn_id)
            thread.join(timeout=2)

        return True

    def _handle_portfolio_ws(self, u):
        """WebSocket for real-time portfolio updates."""
        if not self._upgrade_to_websocket():
            return False

        conn_id = self._register_ws_connection("portfolio", self)
        q = parse_qs(u.query)
        interval = int(q.get("interval", ["10"])[0])

        self._write_ws_frame(json.dumps({
            "type": "connected",
            "conn_id": conn_id
        }))

        stop_event = threading.Event()

        def portfolio_worker():
            while not stop_event.is_set():
                try:
                    from quant.services.portfolio_service import get_portfolio_service
                    svc = get_portfolio_service()
                    portfolio = svc.get_portfolio_view()

                    self._write_ws_frame(json.dumps({
                        "type": "portfolio_update",
                        "timestamp": time.time(),
                        "portfolio": portfolio
                    }))

                except Exception as exc:
                    log.exception("Portfolio WS error")
                    self._write_ws_frame(json.dumps({
                        "type": "error",
                        "message": str(exc)
                    }))
                    break

                stop_event.wait(interval)

        thread = threading.Thread(target=portfolio_worker, daemon=True)
        thread.start()

        try:
            while thread.is_alive():
                frame = self._read_ws_frame()
                if not frame or frame["type"] == "close":
                    break
                if frame["type"] == "ping":
                    self._write_ws_frame("", opcode=0xA)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        finally:
            stop_event.set()
            self._unregister_ws_connection(conn_id)
            thread.join(timeout=2)

        return True

    def _handle_chat_ws(self, u):
        """WebSocket for chat/AI agent communication."""
        del u  # 握手参数由 _upgrade_to_websocket 读取，保留路由签名。
        if not self._upgrade_to_websocket():
            return False

        conn_id = self._register_ws_connection("chat", self)

        self._write_ws_frame(json.dumps({
            "type": "connected",
            "conn_id": conn_id,
            "message": "Connected to AI agent"
        }))

        try:
            while True:
                frame = self._read_ws_frame()
                if not frame:
                    break
                if frame["type"] == "close":
                    break
                if frame["type"] == "text":
                    try:
                        msg = json.loads(frame["data"])
                        if msg.get("type") == "chat":
                            # Forward to AI agent
                            from deploy.agent.tools import build_agent
                            from quant import core
                            agent = build_agent(core, None, "runs")
                            response = agent.run(msg.get("content", ""))
                            self._write_ws_frame(json.dumps({
                                "type": "chat_response",
                                "content": response
                            }))
                    except Exception as exc:
                        self._write_ws_frame(json.dumps({
                            "type": "error",
                            "message": str(exc)
                        }))
                elif frame["type"] == "ping":
                    self._write_ws_frame("", opcode=0xA)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        finally:
            self._unregister_ws_connection(conn_id)

        return True

    def _handle_ws_message(self, conn_id: str, ws_type: str, data: str):
        """Handle incoming WebSocket message."""
        try:
            msg = json.loads(data)
            msg_type = msg.get("type")

            if ws_type == "factor_mining":
                if msg_type == "subscribe_task":
                    task_id = msg.get("task_id")
                    if task_id:
                        self._monitor_mining_task(conn_id, task_id)
                elif msg_type == "ping":
                    self._write_ws_frame(json.dumps({"type": "pong"}))
        except Exception as exc:
            log.exception("WS message handling error")
            self._write_ws_frame(json.dumps({
                "type": "error",
                "message": str(exc)
            }))
