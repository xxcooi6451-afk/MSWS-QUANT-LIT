"""M3 实时看板 WebSocket 服务。

提供：
  1. WebSocket 服务端：推送实时归因数据点（每秒/可配置频率）
  2. 实时看板页面（含 Chart.js 动态滚动曲线）
  3. 数据订阅器：可对接模拟数据 / 真实回测引擎

架构：
  DashboardServer
    ├── register_provider(provider)  # 注册数据源
    ├── start(port)                  # 启动 HTTP + WebSocket
    └── broadcast(message)           # 推送到所有客户端

  DataProvider (抽象)
    ├── fetch_tick() → Dict[str, Any]   # 取最新一个数据点
    └── 支持：模拟 (RandomTickProvider) / 真实 (BacktestTickProvider)

设计原则：
  - 零网络外部依赖：纯 Python stdlib http.server + websockets（如装）
  - 优雅降级：websockets 未装时仅 HTTP 单页可用
  - 线程安全：所有客户端连接用 RLock 保护
  - 推送频率可配置（防过载）

依赖（可选）：
  - websockets（推荐，简化开发）
  - 或纯 asyncio（stdlib）
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import random
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, TYPE_CHECKING, Protocol
from urllib.parse import parse_qs, quote, urlparse

from quant.common.settings import get_secret

if TYPE_CHECKING:
    from websockets.asyncio.server import ServerConnection


class WebSocketLike(Protocol):
    """Protocol for WebSocket-like objects."""

    path: str
    request_headers: dict[str, str]
    remote_address: tuple[str, int]

    async def send(self, message: str) -> None: ...
    async def close(self, code: int = 1000, reason: str = "") -> None: ...
    async def wait_closed(self) -> None: ...


class DashboardHTTPServer(ThreadingHTTPServer):
    """Extended HTTP server with broadcaster and max_points attributes."""

    broadcaster: TickBroadcaster
    max_points: int

log = logging.getLogger(__name__)

# WebSocket 库检测
try:
    from websockets.asyncio.server import serve as _ws_serve

    _WEBSOCKETS_AVAILABLE = True
except ImportError:
    _WEBSOCKETS_AVAILABLE = False


# ── 数据 Provider 接口 ──────────────────────────────────────────────────


class TickProvider:
    """数据源接口（鸭子类型）。

    必须实现：fetch_tick() → Dict[str, Any]
    返回的 dict 应至少包含：
      - timestamp: ISO 字符串 或 epoch 秒
      - portfolio / benchmark / active: 当日收益小数
      - cumulative: dict 含 portfolio_return / benchmark_return / active
    """

    def fetch_tick(self) -> dict[str, Any] | None:
        raise NotImplementedError


@dataclass
class RandomTickProvider(TickProvider):
    """随机数据 Provider（测试 / 演示用）。

    生成带趋势的 GBM 序列，模拟真实市场波动。
    """

    seed: int = 42
    interval_sec: float = 1.0
    drift: float = 0.0005  # 日均漂移（年化 ~12.6%）
    vol: float = 0.01  # 日波动
    _rng: random.Random = field(default_factory=random.Random, init=False, repr=False)
    _cumulative_port: float = 1.0
    _cumulative_bench: float = 1.0
    _start_time: float = field(default_factory=time.time, init=False, repr=False)
    _tick_count: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def fetch_tick(self) -> dict[str, Any] | None:
        self._tick_count += 1
        # 每日收益 = drift + vol × gauss
        port_ret = self.drift + self._rng.gauss(0, self.vol)
        bench_ret = self.drift + self._rng.gauss(0, self.vol * 0.8)
        active_ret = port_ret - bench_ret
        self._cumulative_port *= 1 + port_ret
        self._cumulative_bench *= 1 + bench_ret
        return {
            "timestamp": time.time(),
            "portfolio_return": port_ret,
            "benchmark_return": bench_ret,
            "active_return": active_ret,
            "cumulative": {
                "portfolio_return": self._cumulative_port - 1,
                "benchmark_return": self._cumulative_bench - 1,
                "active": (self._cumulative_port - self._cumulative_bench),
            },
            "tick_index": self._tick_count,
        }


# ── 推送器 ──────────────────────────────────────────────────────────────


@dataclass
class TickBroadcaster:
    """WebSocket 广播器。

    线程安全；可注册多个 WebSocket 连接，统一广播。
    """

    interval_sec: float = 1.0
    max_clients: int = 100
    _clients: set[WebSocketLike] = field(default_factory=set, init=False, repr=False)
    _lock: threading.RLock = field(
        default_factory=threading.RLock, init=False, repr=False
    )
    _running: bool = field(default=False, init=False, repr=False)
    _task: asyncio.Task[None] | None = field(default=None, init=False, repr=False)
    _loop: asyncio.AbstractEventLoop | None = field(
        default=None, init=False, repr=False
    )
    provider: TickProvider | None = None

    def register(self, ws: WebSocketLike) -> None:
        with self._lock:
            if len(self._clients) >= self.max_clients:
                raise RuntimeError(f"客户端数已达上限 {self.max_clients}")
            self._clients.add(ws)

    def unregister(self, ws: WebSocketLike) -> None:
        with self._lock:
            self._clients.discard(ws)

    def client_count(self) -> int:
        with self._lock:
            return len(self._clients)

    def start(self, provider: TickProvider, loop: asyncio.AbstractEventLoop) -> None:
        """在 asyncio loop 中启动广播。"""
        if self._running:
            return
        self._running = True
        self.provider = provider
        self._loop = loop
        self._task = loop.create_task(self._broadcast_loop())

    def stop(self) -> None:
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()

    async def _broadcast_loop(self) -> None:
        """主广播循环。"""
        log.info(f"广播启动：interval={self.interval_sec}s")
        while self._running:
            try:
                tick = self.provider.fetch_tick() if self.provider else None
                if tick is not None:
                    msg = json.dumps(
                        {
                            "type": "tick",
                            "data": tick,
                        },
                        ensure_ascii=False,
                    )
                    await self._send_all(msg)
            except asyncio.CancelledError:
                break
            except Exception as e:
                log.warning(f"广播失败: {e}")
            try:
                await asyncio.sleep(self.interval_sec)
            except asyncio.CancelledError:
                break
        log.info("广播停止")

    async def _send_all(self, message: str) -> None:
        """向所有客户端广播；失败的连接自动清理。"""
        with self._lock:
            clients = list(self._clients)
        dead = []
        for ws in clients:
            try:
                await ws.send(message)
            except Exception:
                dead.append(ws)
        if dead:
            with self._lock:
                for ws in dead:
                    self._clients.discard(ws)


# ── HTTP 端点（看板页面）─────────────────────────────────────────────────


_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>实时归因看板</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{{font-family:"Microsoft YaHei","PingFang SC",sans-serif;
  background:#0e1116;color:#c8d0e8;padding:20px}}
.container{{max-width:1280px;margin:0 auto}}
.header{{display:flex;justify-content:space-between;align-items:center;
  padding:14px 18px;background:#1a2035;border-radius:8px;margin-bottom:14px}}
.header h1{{font-size:18px;color:#fff}}
.status{{display:flex;align-items:center;gap:8px;font-size:12px}}
.dot{{width:8px;height:8px;border-radius:50%;background:#d94040;
  animation:pulse 1.5s infinite}}
.dot.connected{{background:#1a9c5a;animation:none}}
@keyframes pulse{{0%,100%{{opacity:1}}50%{{opacity:.4}}}}
.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;
  margin-bottom:14px}}
.card{{background:#1a2035;border-radius:8px;padding:14px;
  border-left:3px solid #2a3580}}
.card-label{{font-size:10px;color:#888;text-transform:uppercase;
  letter-spacing:1px;margin-bottom:6px}}
.card-value{{font-size:22px;font-weight:700;font-family:monospace}}
.card-value.up{{color:#1a9c5a}}.card-value.down{{color:#d94040}}
.card-sub{{font-size:11px;color:#6c7a8c;margin-top:4px}}
.chart-section{{background:#1a2035;border-radius:8px;padding:16px;
  margin-bottom:14px}}
.chart-section h2{{font-size:13px;color:#fff;margin-bottom:12px;
  font-weight:600}}
.chart-wrapper{{position:relative;height:280px}}
.controls{{display:flex;gap:8px;margin-bottom:14px}}
.btn{{background:#2a3580;color:#fff;border:none;padding:6px 14px;
  border-radius:5px;cursor:pointer;font-size:12px}}
.btn:hover{{background:#4a58a0}}
.btn-stop{{background:#d94040}}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1>📡 实时归因看板</h1>
    <div class="status">
      <span id="client-count">客户端: 1</span>
      <div class="dot" id="status-dot"></div>
      <span id="status-text">未连接</span>
    </div>
  </div>

  <div class="controls">
    <button id="btn-pause" class="btn">⏸ 暂停</button>
    <button id="btn-resume" class="btn" disabled>▶ 继续</button>
    <button id="btn-clear" class="btn btn-stop">🗑 清空</button>
    <button id="btn-export" class="btn">💾 导出 CSV</button>
  </div>

  <div class="cards">
    <div class="card">
      <div class="card-label">组合累计</div>
      <div class="card-value up" id="card-portfolio">+0.00%</div>
      <div class="card-sub" id="sub-portfolio">实时刷新中...</div>
    </div>
    <div class="card">
      <div class="card-label">基准累计</div>
      <div class="card-value" id="card-benchmark">+0.00%</div>
      <div class="card-sub" id="sub-benchmark">实时刷新中...</div>
    </div>
    <div class="card">
      <div class="card-label">超额收益</div>
      <div class="card-value" id="card-active">+0.00%</div>
      <div class="card-sub" id="sub-active">实时刷新中...</div>
    </div>
    <div class="card">
      <div class="card-label">Tick 计数</div>
      <div class="card-value" id="card-tick" style="color:#c8d0e8">0</div>
      <div class="card-sub" id="sub-tick">运行中</div>
    </div>
  </div>

  <div class="chart-section">
    <h2>📈 实时累计曲线（最近 {max_points} 个点）</h2>
    <div class="chart-wrapper">
      <canvas id="chart-realtime"></canvas>
    </div>
  </div>
</div>

<script>
const MAX_POINTS = {max_points};

let ws = null;
let chart = null;
let paused = false;
let tickCount = 0;
const csvRows = [['timestamp', 'portfolio_return', 'benchmark_return', 'active_return', 'cumulative_port', 'cumulative_bench', 'cumulative_active']];

// 初始化 Chart.js
function initChart() {{
  const ctx = document.getElementById('chart-realtime').getContext('2d');
  chart = new Chart(ctx, {{
    type: 'line',
    data: {{
      labels: [],
      datasets: [
        {{label: '组合', data: [], borderColor: '#2a3580', backgroundColor: 'rgba(42,53,128,0.2)', fill: true, tension: 0.3, pointRadius: 0}},
        {{label: '基准', data: [], borderColor: '#6c7a8c', borderDash: [4,4], fill: false, tension: 0.3, pointRadius: 0}},
        {{label: '超额', data: [], borderColor: '#1a9c5a', backgroundColor: 'rgba(26,156,90,0.2)', fill: true, tension: 0.3, pointRadius: 0}},
      ],
    }},
    options: {{
      responsive: true, maintainAspectRatio: false,
      animation: false,
      plugins: {{legend: {{labels: {{color: '#c8d0e8'}}}}}},
      scales: {{
        x: {{ticks: {{color: '#6c7a8c', maxTicksLimit: 10}},
            grid: {{color: 'rgba(255,255,255,0.05)'}}}},
        y: {{ticks: {{color: '#6c7a8c',
              callback: v => (v*100).toFixed(1) + '%'}},
            grid: {{color: 'rgba(255,255,255,0.05)'}}}},
      }},
    }},
  }});
}}

function setStatus(connected) {{
  const dot = document.getElementById('status-dot');
  const txt = document.getElementById('status-text');
  if (connected) {{
    dot.classList.add('connected');
    txt.textContent = '已连接';
  }} else {{
    dot.classList.remove('connected');
    txt.textContent = '未连接';
  }}
}}

function fmtPct(v) {{
  return (v >= 0 ? '+' : '') + (v * 100).toFixed(2) + '%';
}}

function updateCards(tick) {{
  const cum = tick.cumulative;
  const portEl = document.getElementById('card-portfolio');
  portEl.textContent = fmtPct(cum.portfolio_return);
  portEl.className = 'card-value ' + (cum.portfolio_return > 0 ? 'up' : cum.portfolio_return < 0 ? 'down' : '');

  const benchEl = document.getElementById('card-benchmark');
  benchEl.textContent = fmtPct(cum.benchmark_return);
  benchEl.className = 'card-value ' + (cum.benchmark_return > 0 ? 'up' : cum.benchmark_return < 0 ? 'down' : '');

  const actEl = document.getElementById('card-active');
  actEl.textContent = fmtPct(cum.active);
  actEl.className = 'card-value ' + (cum.active > 0 ? 'up' : cum.active < 0 ? 'down' : '');

  document.getElementById('sub-portfolio').textContent =
    '日收益: ' + fmtPct(tick.portfolio_return);
  document.getElementById('sub-benchmark').textContent =
    '日收益: ' + fmtPct(tick.benchmark_return);
  document.getElementById('sub-active').textContent =
    '日收益: ' + fmtPct(tick.active_return);

  document.getElementById('card-tick').textContent = tick.tick_index || ++tickCount;
  document.getElementById('sub-tick').textContent =
    new Date(tick.timestamp * 1000).toLocaleTimeString('zh-CN');
}}

function pushChart(tick) {{
  if (!chart || paused) return;
  const ts = new Date(tick.timestamp * 1000).toLocaleTimeString('zh-CN');
  chart.data.labels.push(ts);
  chart.data.datasets[0].data.push(tick.cumulative.portfolio_return);
  chart.data.datasets[1].data.push(tick.cumulative.benchmark_return);
  chart.data.datasets[2].data.push(tick.cumulative.active);

  if (chart.data.labels.length > MAX_POINTS) {{
    chart.data.labels.shift();
    chart.data.datasets.forEach(d => d.data.shift());
  }}
  chart.update('none');
}}

function recordCsv(tick) {{
  csvRows.push([
    tick.timestamp,
    tick.portfolio_return,
    tick.benchmark_return,
    tick.active_return,
    tick.cumulative.portfolio_return,
    tick.cumulative.benchmark_return,
    tick.cumulative.active,
  ]);
}}

function connect() {{
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const wsQuery = "{ws_query}";
  const url = proto + '//' + location.host + '/ws' + wsQuery;
  ws = new WebSocket(url);

  ws.onopen = () => {{
    setStatus(true);
    console.log('WebSocket connected');
  }};

  ws.onmessage = (e) => {{
    try {{
      const msg = JSON.parse(e.data);
      if (msg.type === 'tick') {{
        updateCards(msg.data);
        pushChart(msg.data);
        recordCsv(msg.data);
      }}
    }} catch (err) {{ console.error(err); }}
  }};

  ws.onclose = () => {{
    setStatus(false);
    setTimeout(connect, 3000);  // 自动重连
  }};

  ws.onerror = (err) => {{
    console.error('WS error', err);
    setStatus(false);
  }};
}}

// 控制按钮
document.getElementById('btn-pause').addEventListener('click', () => {{
  paused = true;
  document.getElementById('btn-pause').disabled = true;
  document.getElementById('btn-resume').disabled = false;
}});

document.getElementById('btn-resume').addEventListener('click', () => {{
  paused = false;
  document.getElementById('btn-pause').disabled = false;
  document.getElementById('btn-resume').disabled = true;
}});

document.getElementById('btn-clear').addEventListener('click', () => {{
  if (!chart) return;
  chart.data.labels = [];
  chart.data.datasets.forEach(d => d.data = []);
  chart.update('none');
  csvRows.length = 1;  // 保留表头
}});

document.getElementById('btn-export').addEventListener('click', () => {{
  const csv = csvRows.map(r => r.join(',')).join('\\n');
  const blob = new Blob([csv], {{type: 'text/csv;charset=utf-8'}});
  const link = document.createElement('a');
  link.download = 'attribution_ticks_' + Date.now() + '.csv';
  link.href = URL.createObjectURL(blob);
  link.click();
}});

initChart();
connect();
</script>
</body>
</html>"""


def render_dashboard_page(max_points: int = 100, auth_token: str | None = None) -> str:
    """渲染看板 HTML 页面。"""
    ws_query = "?token=" + quote(auth_token, safe="") if auth_token else ""
    return _DASHBOARD_HTML.replace("{max_points}", str(max_points)).replace(
        "{ws_query}", ws_query
    )


# ── WebSocket 服务端 ──────────────────────────────────────────────────


class DashboardServer:
    """实时看板 HTTP + WebSocket 服务。

    用法：
        server = DashboardServer(provider=RandomTickProvider())
        server.start(port=8765)
        # ... 服务运行中，浏览器访问 http://localhost:8765
        server.stop()
    """

    def __init__(
        self,
        provider: TickProvider,
        *,
        interval_sec: float = 1.0,
        host: str = "127.0.0.1",
        port: int = 8765,
        max_clients: int = 100,
        max_points: int = 100,
        auth_token: str | None = None,
    ):
        self.provider = provider
        configured_token = auth_token or get_secret("VIBE_DASHBOARD_AUTH_TOKEN") or None
        if not configured_token:
            raise ValueError("auth_token is required for dashboard server")
        if configured_token is not None and len(configured_token) < 16:
            raise ValueError("auth_token must contain at least 16 characters")
        self.auth_token = configured_token
        self.broadcaster = TickBroadcaster(
            interval_sec=interval_sec,
            max_clients=max_clients,
        )
        self.host = host
        self.port = port
        self.max_points = max_points
        self._http_server: ThreadingHTTPServer | None = None
        self._ws_server: object | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stop_future: asyncio.Future[None] | None = None

    def start(self) -> None:
        """启动服务（阻塞运行）。"""
        if not _WEBSOCKETS_AVAILABLE:
            raise RuntimeError("websockets 库未安装。安装：pip install websockets")
        self._serve_blocking()

    def start_async(self) -> None:
        """异步启动（在新线程运行，不阻塞调用方）。"""
        if not _WEBSOCKETS_AVAILABLE:
            raise RuntimeError("websockets 库未安装。安装：pip install websockets")
        self._thread = threading.Thread(target=self._serve_blocking, daemon=True)
        self._thread.start()

    def _serve_blocking(self) -> None:
        """主服务循环（asyncio）。"""

        async def main() -> None:
            self._loop = asyncio.get_running_loop()
            self.broadcaster.start(self.provider, self._loop)

            # HTTP 服务（在另一个线程）
            self._start_http_server()

            # WebSocket 服务
            async with _ws_serve(
                self._ws_handler,
                self.host,
                self.port + 1,
                max_size=2**20,
            ) as ws_server:
                self._ws_server = ws_server
                log.info(
                    f"看板已启动: HTTP http://{self.host}:{self.port}  "
                    f"WS ws://{self.host}:{self.port + 1}"
                )
                self._stop_future = self._loop.create_future()
                await self._stop_future

        try:
            asyncio.run(main())
        except KeyboardInterrupt:
            self.broadcaster.stop()

    def _is_authorized(self, path: str, headers: Any) -> bool:
        if not self.auth_token:
            return True
        query_token = parse_qs(urlparse(path).query).get("token", [""])[0]
        if query_token and hmac.compare_digest(query_token, self.auth_token):
            return True
        auth_header = getattr(headers, "get", lambda *_: "")("Authorization") or ""
        parts = auth_header.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return hmac.compare_digest(parts[1].strip(), self.auth_token)
        return False

    def _start_http_server(self) -> None:
        """启动 HTTP 服务器线程（提供静态看板页面）。"""
        dashboard_html = render_dashboard_page(
            max_points=self.max_points, auth_token=self.auth_token
        )
        max_clients = self.broadcaster.max_clients
        dashboard_server = self

        class DashboardHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if not dashboard_server._is_authorized(self.path, self.headers):
                    self.send_response(401)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"error":"unauthorized"}')
                    return
                if self.path == "/" or self.path == "/index.html":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(dashboard_html.encode("utf-8"))
                elif self.path == "/api/status":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    status = {
                        "running": True,
                        "clients": len(self.server.broadcaster._clients),  # type: ignore[attr-defined]
                        "max_clients": max_clients,
                        "max_points": self.server.max_points,  # type: ignore[attr-defined]
                    }
                    self.wfile.write(json.dumps(status).encode("utf-8"))
                elif self.path == "/api/health":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"ok":true}')
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, format: str, *args: object) -> None:
                # 静默默认 access log
                pass

        server = DashboardHTTPServer((self.host, self.port), DashboardHandler)
        server.broadcaster = self.broadcaster
        server.max_points = self.max_points
        self._http_server = server

        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        log.info(f"HTTP 服务已启动：http://{self.host}:{self.port}")

    async def _ws_handler(self, ws: WebSocketLike) -> None:
        """WebSocket 连接处理器。"""
        if not self._is_authorized(ws.path, ws.request_headers):
            await ws.close(code=1008, reason="unauthorized")
            return
        try:
            self.broadcaster.register(ws)
            log.info(f"客户端接入：{ws.remote_address}")
            # 等待客户端断开
            await ws.wait_closed()
        finally:
            self.broadcaster.unregister(ws)
            log.info(f"客户端断开：{ws.remote_address}")

    def stop(self) -> None:
        """停止服务。"""
        self.broadcaster.stop()
        if self._http_server:
            self._http_server.shutdown()
        if self._loop and self._stop_future and not self._stop_future.done():
            with contextlib.suppress(RuntimeError):
                self._loop.call_soon_threadsafe(self._stop_future.cancel)
        if self._thread:
            self._thread.join(timeout=5)
