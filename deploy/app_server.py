import importlib.util
import json
import logging
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Final
from urllib.parse import urlparse
from urllib.request import (  # noqa: F401  (动态经 app.Request/app.urlopen 引用)
    Request,
    urlopen,
)

# ── 单机资源：必须在 numpy / pandas 被导入前固定 BLAS / OMP 线程数 ──────────
# 默认 BLAS 会按整机核数开线程。这台机器 20 核，一旦并发跑多个挖掘任务，
# 线程数就是「任务数 × 20」的严重超订，吞吐反而下降。apply_thread_env()
# 把每个 BLAS 池固定为 1 线程，并行度交给上层任务调度。
#
# 这里只设置环境变量：此时 logging 还没 basicConfig，写日志会丢，所以描述
# 留给 __main__ 输出（见 _RUNTIME_DESCRIPTION）。
_RUNTIME_DESCRIPTION: str | None = None
try:
    from quant.common.runtime_profile import apply_thread_env, describe_runtime

    apply_thread_env()
    _RUNTIME_DESCRIPTION = describe_runtime()
except Exception:  # pragma: no cover - 启动不应因为这个优化失败
    _RUNTIME_DESCRIPTION = 'thread pinning unavailable'

# 路由层以 app.<name> 动态引用这些元数据/安全头助手，必须保持再导出
# ── W3.1: API 鉴权 ────────────────────────────────────────────────────────────
from deploy.auth import build_guard_from_env, hash_token
from deploy.http_metadata import (  # noqa: F401
    API_REGISTRY,
    MIME,
    _normalize_api_path,
    _send_security_headers,
)

_AUTH_GUARD = build_guard_from_env()
logging.info('[auth] guard initialized disabled=%s ip_allowlist=%s token_hash=%s',
             _AUTH_GUARD.disabled, sorted(_AUTH_GUARD.allow_ips), hash_token(_AUTH_GUARD.token))
# A-2: 鉴权禁用审计事件在 _AUDIT 实例化后补记录（见下）
# ──────────────────────────────────────────────────────────────────────────────

spec = importlib.util.spec_from_file_location('core', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'core.py'))
core = importlib.util.module_from_spec(spec); spec.loader.exec_module(core)

# 加载 sector_radar 模块（V2.0 板块资金雷达 API）
_sector_radar_spec = importlib.util.spec_from_file_location(
    'sector_radar',
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sector_radar.py'),
)
sector_radar = importlib.util.module_from_spec(_sector_radar_spec)
_sector_radar_spec.loader.exec_module(sector_radar)

# 加载 hotspot_analyzer 模块（N 形热点分析 API）
_hotspot_spec = importlib.util.spec_from_file_location(
    'hotspot_analyzer',
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hotspot_analyzer.py'),
)
hotspot_analyzer = importlib.util.module_from_spec(_hotspot_spec)
_hotspot_spec.loader.exec_module(hotspot_analyzer)

# 加载 theme_radar 模块（题材雷达 + 连板天梯 + AI 挖题材）
_theme_radar_spec = importlib.util.spec_from_file_location(
    'theme_radar',
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'theme_radar.py'),
)
theme_radar = importlib.util.module_from_spec(_theme_radar_spec)
_theme_radar_spec.loader.exec_module(theme_radar)

# ── 阿祖 Agent：只读工具装配（P3）────────────────────────────────────────────
from deploy.agent.tools import build_agent

_AGENT = build_agent(core, sector_radar, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs'))
# ──────────────────────────────────────────────────────────────────────────────

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = BASE
FRONTEND = os.path.join(BASE, 'frontend')
SETTINGS_P = os.path.join(DATA, 'settings.json')
STRAT_P = os.path.join(DATA, 'strategies.json')
PORTF_P = os.path.join(DATA, 'portfolio.json')
HIST_P = os.path.join(DATA, 'portfolio_history.json')
RUNS_D = os.path.join(DATA, 'runs')
ARCH_D = os.path.join(BASE, 'agent', 'sessions', 'chat_archive')
POOL_P = os.path.join(DATA, 'pools.json')
# chat SSE 心跳：LLM 停顿超过该秒数写 `: ping` 注释行保活（SSE 注释行前端解析器自动忽略）
SSE_HEARTBEAT_S = 10.0

_AUTH_COOKIE_MAX_AGE_SEC: Final[int] = 30 * 60

# SEC-17: 密钥只保存在进程内存；重启后由环境变量或用户重新输入提供。
_SENSITIVE_SETTINGS: dict[str, str] = {}
_SENSITIVE_SETTINGS_LOCK = threading.Lock()
_SENSITIVE_SETTINGS_MIGRATED = False

_POOL_SVC = None
_POOL_SVC_LOCK = threading.Lock()

# HIGH-3/4: CSRF Double-Submit Cookie + httpOnly Auth Cookie
import hmac
import secrets as _secrets

_CSRF_SECRET = _secrets.token_hex(24)
_CSRF_LOCK = threading.Lock()
# HMAC 验证：每个 raw_token 对应一个签名，cookie 只存 raw（JS 可读），验证时重算 HMAC
_CSRF_STORE: dict[str, str] = {}  # raw_token -> hmac_signature

# MEDIUM-4: 进程内指标
from quant.common.metrics import get_metrics as _get_metrics

_METRICS = _get_metrics()

# P1-1: tencent_quotes 进程内 TTL 缓存（portfolio_view 为热路径，前端轮询时每次都真实联网）
_QUOTES_CACHE: dict = {}          # 键 = tuple(sorted(codes)) -> (monotonic_ts, quotes)
_QUOTES_CACHE_LOCK = threading.Lock()
_QUOTES_CACHE_TTL = int(os.environ.get('VIBE_QUOTES_CACHE_TTL', '3') or 0)


def _cached_tencent_quotes(codes):
    """tencent_quotes 的进程内 TTL 缓存包装（P1-1）。

    - 键 = tuple(sorted(codes))，乱序的相同代码集合共享缓存
    - 空结果/异常不缓存：瞬时故障不会被固化，异常透传由调用方兜底
    - 命中返回双层拷贝：调用方修改返回值不会污染缓存
    - TTL<=0（VIBE_QUOTES_CACHE_TTL=0）时完全关闭，直连
    - 埋点 quotes.cache.hit / quotes.cache.miss，经 /api/metrics 可观测
    """
    if _QUOTES_CACHE_TTL <= 0:
        return core.tencent_quotes(codes)
    key = tuple(sorted(codes))
    now = time.monotonic()
    with _QUOTES_CACHE_LOCK:
        ent = _QUOTES_CACHE.get(key)
        if ent and (now - ent[0]) < _QUOTES_CACHE_TTL:
            _METRICS.inc('quotes.cache.hit')
            return {k: dict(v) for k, v in ent[1].items()}
        _METRICS.inc('quotes.cache.miss')
    qs = core.tencent_quotes(codes)
    if qs:
        with _QUOTES_CACHE_LOCK:
            _QUOTES_CACHE[key] = (time.monotonic(), {k: dict(v) for k, v in qs.items()})
    return qs


def _gen_csrf_token() -> str:
    """生成防伪造 CSRF token。

    - raw_token 存入 _CSRF_STORE（HMAC 签名验证用）
    - cookie 只返回 raw_token（JS 必须能读才能发 header）
    - 即使 XSS 偷走 raw_token，也不知道 _CSRF_SECRET，无法伪造签名
    """
    with _CSRF_LOCK:
        if len(_CSRF_STORE) >= 10000:
            _CSRF_STORE.clear()
        raw = _secrets.token_hex(16)
        sig = hmac.new(
            _CSRF_SECRET.encode(), raw.encode(), 'sha256'
        ).hexdigest()[:32]
        _CSRF_STORE[raw] = sig
        return raw


def _validate_csrf(req) -> bool:
    """验证 CSRF token：X-CSRF-Token header 与 cookie 中的 raw_token HMAC 匹配。

    S-3 修复：
      - cookie 不再设 HttpOnly，JS 必须能读 raw_token
      - Double-Submit 双因子：header 必须与 cookie 一致（只查 cookie 等于无防护，
        浏览器跨站请求会自动携带 cookie）
      - 验证用 HMAC（需 _CSRF_SECRET），即使 XSS 偷走 raw_token 也无法伪造签名
    豁免：
      1) VIBE_DISABLE_CSRF=1
      2) 客户端未持有 csrftoken cookie（首次访问/纯 API 客户端）
    """
    if os.environ.get('VIBE_DISABLE_CSRF') == '1':
        return True
    cookie_token = None
    for h in req.headers.get_all('Cookie') or []:
        for part in h.split(';'):
            k = part.strip().split('=', 1)
            if len(k) == 2 and k[0] == 'csrftoken':
                cookie_token = k[1]
                break
    # 客户端尚未持有 CSRF cookie：放行
    if not cookie_token:
        return True
    # Double-Submit 双因子：X-CSRF-Token header 必须与 cookie 一致
    header_token = (req.headers.get('X-CSRF-Token') or '').strip()
    if not header_token or not hmac.compare_digest(header_token, cookie_token):
        return False
    # HMAC 验证：重算签名（不知道 _CSRF_SECRET 则无法伪造）
    expected_sig = hmac.new(
        _CSRF_SECRET.encode(), cookie_token.encode(), 'sha256'
    ).hexdigest()[:32]
    actual_sig = _CSRF_STORE.get(cookie_token, '')
    return hmac.compare_digest(expected_sig, actual_sig)


def _send_csrf_cookie(resp):
    """在响应中设置 CSRF cookie。"""
    token = _gen_csrf_token()
    # Double-Submit 模式要求前端 JS 能读取 cookie 值回传 header，不能设 HttpOnly
    resp.send_header('Set-Cookie',
                     f'csrftoken={token}; Path=/; SameSite=Strict')



def _cleanup_csrf_tokens():
    """清理过期的 CSRF token（超过 1 小时）。"""
    now = time.time()
    with _CSRF_LOCK:
        expired = [k for k, v in _CSRF_STORE.items()
                   if isinstance(v, dict) and now - v.get("ts", 0) > 3600]
        for k in expired:
            del _CSRF_STORE[k]
        if len(_CSRF_STORE) > 10000:
            # 保留最新 5000
            items = sorted(_CSRF_STORE.items(),
                           key=lambda kv: kv[1].get("ts", 0) if isinstance(kv[1], dict) else 0,
                           reverse=True)
            _CSRF_STORE.clear()
            _CSRF_STORE.update(items[:5000])


def _cleanup_csrf_tokens_periodic():
    """定期清理 CSRF token（每 10 分钟调用一次）。"""
    _cleanup_csrf_tokens()
    threading.Timer(600, _cleanup_csrf_tokens_periodic).start()


def _hotspot_float(value, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _rare_leader_scores(summary: dict, scores: dict) -> dict:
    from quant.pool.store import _norm_code
    for item in summary.get("rare_leaders") or []:
        if not isinstance(item, dict):
            continue
        code = item.get("code") or item.get("stock_code") or ""
        if not code:
            continue
        score = _hotspot_float(item.get("score"), 1.0)
        normalized = _norm_code(code)
        scores[normalized] = max(scores.get(normalized, float("-inf")), score)
    return scores


def _concept_leader_scores(summary: dict, scores: dict) -> dict:
    from quant.pool.store import _norm_code
    for leader in summary.get("concept_leaders") or []:
        if not isinstance(leader, dict):
            continue
        for stock in leader.get("top_stocks") or []:
            if not isinstance(stock, dict):
                continue
            code = stock.get("code") or ""
            if not code:
                continue
            score = _hotspot_float(stock.get("net_inflow") or 0.0, 0.0)
            scores.setdefault(_norm_code(code), score)
    return scores


def _hotspot_scores(categories=None, top_n=None):
    try:
        summary = hotspot_analyzer.get_hotspot_summary_api(
            top_n=int(top_n or 20))
    except Exception:
        logging.exception('_hotspot_scores failed, returning empty dict')
        return {}

    cats = categories or ['rare_leaders', 'concept_leaders']
    scores: dict = {}
    if 'rare_leaders' in cats:
        _rare_leader_scores(summary, scores)
    if 'concept_leaders' in cats:
        _concept_leader_scores(summary, scores)
    return scores

def _negative_scores(codes, days=90):
    from deploy import news_negative
    from quant.pool.store import _norm_code
    try:
        raw = news_negative.negative_scores(
            [_norm_code(c) for c in (codes or [])], days=days)
        return {_norm_code(k): v for k, v in raw.items()}
    except Exception:
        logging.exception('_negative_scores failed')
        return {}


def _positive_scores(codes, days=90):
    from deploy import news_negative
    from quant.pool.store import _norm_code
    try:
        raw = news_negative.positive_scores(
            [_norm_code(c) for c in (codes or [])], days=days)
        return {_norm_code(k): v for k, v in raw.items()}
    except Exception:
        logging.exception('_positive_scores failed')
        return {}


def pool_service():
    global _POOL_SVC
    if _POOL_SVC is None:
        with _POOL_SVC_LOCK:
            if _POOL_SVC is None:
                from quant.backtest.strategy import generate_signals
                from quant.pool import PoolService, PoolStore
                from quant.services.backtest_service import get_backtest_service
                ctx = {
                    'fetch_bars': lambda code, start, end=None: core.tencent_klines(
                        code, start, end or time.strftime('%Y-%m-%d')),
                    'gen_signals': generate_signals,
                    'hotspot_scores': _hotspot_scores,
                    'negative_scores': _negative_scores,
                    'positive_scores': _positive_scores,
                }
                _POOL_SVC = PoolService(PoolStore(POOL_P),
                                        backtest_run=get_backtest_service().run, ctx=ctx)
    return _POOL_SVC

# ── P4-1: API 审计日志（JSONL，VIBE_AUDIT_DISABLED=1 可关）────────────────────
def _log_auth_event_safe(**fields):
    if _AUDIT is None:
        return
    try:
        _AUDIT.log(**fields)
    except Exception as exc:
        logging.warning('auth audit write failed: %s', exc)

from deploy.audit_log import AuditLogger

_AUDIT = None if os.environ.get('VIBE_AUDIT_DISABLED') else \
    AuditLogger(os.environ.get('VIBE_AUDIT_DIR') or
                os.path.normpath(os.path.join(BASE, '..', 'logs', 'audit')))
# A-2: 鉴权禁用审计事件——若启动时发现 disabled，启动后写入一条便于安全巡检追溯
if _AUTH_GUARD.disabled and _AUDIT is not None:
    try:
        _AUDIT.log(event='auth_disabled_used',
                   mode='VIBE_AUTH_DISABLED=1',
                   risk='medium', method='init', path='/server/startup')
    except Exception as exc:
        logging.warning('auth audit write failed: %s', exc)
# ──────────────────────────────────────────────────────────────────────────────

def _jd(p, d):
    try:
        with open(p, encoding='utf-8') as f: return json.load(f)
    except Exception: return d
def _js(p, o):
    with open(p, 'w', encoding='utf-8') as f: json.dump(o, f, ensure_ascii=False, indent=2)

def _mask(s: str, show: int = 4) -> str:
    """脱敏：显示末尾 show 字符，其余 *。"""
    if not s:
        return ''
    if len(s) <= show:
        return '*' * len(s)
    return '*' * (len(s) - show) + s[-show:]


def _get_sensitive_setting(name: str, env_var: str) -> str:
    _migrate_legacy_sensitive_settings()
    with _SENSITIVE_SETTINGS_LOCK:
        value = _SENSITIVE_SETTINGS.get(name, '')
    if value:
        return value
    # 进程重启后内存密钥清空：走 <NAME>_FILE → <NAME> 环境变量
    try:
        from quant.common.settings import get_secret
        return get_secret(env_var, default='')
    except Exception:
        return os.environ.get(env_var, '')


def _migrate_legacy_sensitive_settings():
    global _SENSITIVE_SETTINGS_MIGRATED
    with _SENSITIVE_SETTINGS_LOCK:
        if _SENSITIVE_SETTINGS_MIGRATED:
            return
        disk = _jd(SETTINGS_P, {})
        changed = False
        for name in ('data_source_key', 'api_key'):
            value = disk.pop(name, None)
            if value not in (None, ''):
                _SENSITIVE_SETTINGS.setdefault(name, str(value))
                changed = True
        if changed:
            try:
                _js(SETTINGS_P, disk)
            except Exception:
                logging.exception('failed to sanitize legacy sensitive settings')
                return
        _SENSITIVE_SETTINGS_MIGRATED = True


def get_settings():
    s = _jd(SETTINGS_P, {})
    return {
        'model': s.get('model', 'kimi-k3'),
        'base_url': s.get('base_url', 'https://api.tuoji.top/v1'),
        'temperature': s.get('temperature', 0.6),
        'system_prompt': s.get('system_prompt', '你是阿祖，一名专业的量化交易助手，回答简洁专业、先给结论再给依据。'),
        'data_source': s.get('data_source', 'tencent'),
        'data_source_url': s.get('data_source_url', ''),
        # M-Q4: 敏感字段脱敏，不在 API 响应中暴露明文密钥
        'data_source_key': _mask(_get_sensitive_setting('data_source_key', 'VIBE_DATA_SOURCE_KEY')),
        'api_key_set': bool(_get_sensitive_setting('api_key', 'OPENAI_API_KEY')),
        'fast_model': s.get('fast_model', ''),
        'deep_model': s.get('deep_model', ''),
        'providers': s.get('providers', []) if isinstance(s.get('providers'), list) else [],
    }


# ── 数据源状态探测（120s 缓存，前端 30s 轮询不放大真实探测）────────────────────
_DS_CACHE = {'ts': 0.0, 'data': None}
_DS_LOCK = threading.Lock()


def data_sources_status():
    with _DS_LOCK:
        now = time.time()
        if _DS_CACHE['data'] and now - _DS_CACHE['ts'] < 120:
            return _DS_CACHE['data']
    providers, status = [], {}
    try:  # tencent：真实行情探针
        ok = bool(core.tencent_quotes(['sh000001']).get('sh000001'))
        status['tencent'] = {'ok': ok}
    except Exception:
        ok = False
        status['tencent'] = {'ok': False, 'error': 'provider_unavailable'}
    if ok: providers.append('tencent')
    try:  # akshare：仅探测包可用，不联网；顺带透出守卫断路器状态
        import akshare  # noqa: F401
        providers.append('akshare'); status['akshare'] = {'ok': True}
        try:
            from deploy.akshare_guard import ak as _ak
            g = _ak.guard.stats()
            status['akshare'].update(circuit=g['circuit'],
                                     consecutive_fails=g['consecutive_fails'],
                                     calls_total=g['calls_total'])
        except Exception:
            logging.debug('akshare circuit breaker stats unavailable', exc_info=True)
    except Exception:
        status['akshare'] = {'ok': False, 'error': '未安装'}
    try:  # stockdb：本地仙子库 127.0.0.1:7899
        from quant.data.providers.stockdb_local import StockDBLocalProvider
        sdb = StockDBLocalProvider()
        sdb_ok = bool(sdb.is_available())
        status['stockdb'] = {
            'ok': sdb_ok,
            'endpoint': '127.0.0.1:7899',
        }
        if sdb_ok:
            providers.append('stockdb')
        else:
            status['stockdb']['error'] = 'stockdb 未监听 7899 或不可用'
    except Exception as exc:
        status['stockdb'] = {'ok': False, 'error': str(exc)}
    try:  # tdx：本地 vipdoc + tdxlocal（不联网）
        from quant.data.providers.tdx_local import TdxLocalProvider
        tdx = TdxLocalProvider()
        tdx_ok = bool(tdx.is_available())
        status['tdx'] = {
            'ok': tdx_ok,
            'vipdoc': str(tdx.vipdoc),
            'adjust': 'none',
        }
        if tdx_ok:
            providers.append('tdx')
        else:
            status['tdx']['error'] = 'tdxlocal 未装或 vipdoc 不存在'
    except Exception as exc:
        status['tdx'] = {'ok': False, 'error': str(exc)}
    providers_list = list(providers)
    data = {'providers': providers_list,
            'active': get_settings()['data_source'],
            'status': status, 'ts': int(now)}
    with _DS_LOCK:
        _DS_CACHE.update(ts=now, data=data)
    return data


def _model_for(cfg, kind='fast'):
    """P3-2 双模型路由：kind 为 'fast' 或 'deep'。专用模型为空则回退到通用 model。"""
    v = cfg.get(f'{kind}_model') or ''
    return v or cfg['model']

def load_strategies():
    st = _jd(STRAT_P, None)
    if st is None:
        st = {'items': [
            {'id': 'ma_demo', 'name': '双均线 5/20', 'type': 'ma_cross',
             'params': {'short': 5, 'long': 20}, 'desc': '短期均线上穿长期均线买入',
             'created': int(time.time())},
            {'id': 'macd_demo', 'name': 'MACD 12/26/9', 'type': 'macd',
             'params': {'fast': 12, 'slow': 26, 'sig': 9}, 'desc': 'DIF 上穿 DEA 买入',
             'created': int(time.time())},
        ]}
        _js(STRAT_P, st)
    return st


from deploy.http_core import HTTPCoreMixin
from deploy.http_factor_integration_routes import FactorIntegrationRouteMixin
from deploy.http_get_routes import GetRouteMixin
from deploy.http_post_routes import PostRouteMixin
from deploy.http_risk_routes import RiskSSEMixin
from deploy.http_ws_routes import WebSocketMixin


class H(HTTPCoreMixin, GetRouteMixin, PostRouteMixin, RiskSSEMixin, WebSocketMixin, FactorIntegrationRouteMixin, BaseHTTPRequestHandler):
    """Compatibility handler assembled from focused HTTP layers."""

    def do_GET(self):
        # Check for WebSocket upgrade first
        u = urlparse(self.path)
        if self._handle_websocket_upgrade(u):
            return None
        return HTTPCoreMixin.do_GET(self)


    def _handle_static_get(self, p, u):
        return GetRouteMixin._handle_static_get(self, p, u)

    def _handle_catalog_get(self, p, u):
        return GetRouteMixin._handle_catalog_get(self, p, u)

    def _handle_pool_get(self, p, u):
        return GetRouteMixin._handle_pool_get(self, p, u)

    def _handle_backtest_get(self, p, u):
        return GetRouteMixin._handle_backtest_get(self, p, u)

    def _handle_audit_get(self, p, u):
        return GetRouteMixin._handle_audit_get(self, p, u)

    def _handle_sector_get(self, p, u):
        return GetRouteMixin._handle_sector_get(self, p, u)

    def _handle_capital_flow_get(self, p, u):
        return GetRouteMixin._handle_capital_flow_get(self, p, u)

    def _handle_hotspot_get(self, p, u):
        return GetRouteMixin._handle_hotspot_get(self, p, u)

    def _handle_theme_get(self, p, u):
        return GetRouteMixin._handle_theme_get(self, p, u)

    def _handle_valuation_get(self, p, u):
        return GetRouteMixin._handle_valuation_get(self, p, u)

    def _handle_misc_get(self, p, u):
        return GetRouteMixin._handle_misc_get(self, p, u)


class _RuntimeView:
    """Live attribute view over the assembling app_server module."""

    def __getattr__(self, name):
        return globals()[name]


H.runtime = _RuntimeView()


def portfolio_view(pf=None):
    pf = pf or _jd(PORTF_P, {'holdings': [], 'cash': 0})
    codes = [h['code'] for h in pf['holdings']]
    qs = {}
    if codes:
        try: qs = _cached_tencent_quotes(codes)
        except Exception: qs = {}
    rows, mv, cost_total, today_chg = [], 0.0, 0.0, 0.0
    for h in pf['holdings']:
        q = qs.get(h['code'], {})
        price = q.get('price') or h['cost']
        value = h['shares'] * price
        pnl = (price - h['cost']) * h['shares']
        pct = ((price / h['cost'] - 1) * 100) if h['cost'] else 0
        rows.append({'code': h['code'], 'name': h['name'], 'shares': h['shares'], 'cost': h['cost'],
                     'price': round(price, 3), 'value': round(value, 2), 'pnl': round(pnl, 2),
                     'pnl_pct': round(pct, 2), 'day_pct': q.get('pct', 0)})
        mv += value; cost_total += h['shares'] * h['cost']
        today_chg += (pct_day := q.get('pct', 0)) and value / (1 + pct_day / 100) * pct_day / 100
    total = mv + pf.get('cash', 0)
    hist = _jd(HIST_P, [])
    today = time.strftime('%Y-%m-%d')
    if not hist or hist[-1].get('date') != today:
        hist.append({'date': today, 'total': round(total, 2)})
        hist = hist[-400:]
        _js(HIST_P, hist)
    return {'holdings': rows, 'cash': pf.get('cash', 0),
            'summary': {'market_value': round(mv, 2), 'cash': pf.get('cash', 0),
                        'total': round(total, 2),
                        'pnl': round(mv - cost_total, 2),
                        'pnl_pct': round((mv - cost_total) / cost_total * 100, 2) if cost_total else 0,
                        'today_chg': round(today_chg, 2)},
            'history': hist}


if __name__ == '__main__':
    import platform
    import sys as _sys
    # force=True: 本模块导入时那句 logging.info(...) 会在 root 没有 handler 时
    # 触发隐式 basicConfig()（默认 WARNING 级 + stderr handler），使这里的
    # INFO 配置变成空操作，整个启动横幅都被吞掉。显式覆盖它。
    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(message)s',
                        force=True)
    port = int(os.environ.get('PORT', '8899'))
    # S-4: VIBE_AUTH_DISABLED + 0.0.0.0 = 全裸奔，启动时必须警告
    auth_disabled = os.environ.get('VIBE_AUTH_DISABLED') == '1'
    # Single-machine deployments are loopback-only by default. Docker / K8s
    # explicitly set BIND_ADDR=0.0.0.0 in their deployment manifests.
    addr = os.environ.get('BIND_ADDR', '127.0.0.1')
    if auth_disabled and addr == '0.0.0.0':
        logging.warning('!!! SECURITY: VIBE_AUTH_DISABLED=1 + binding to 0.0.0.0 — UNAUTHENTICATED !!!')
        logging.warning('!!! Set BIND_ADDR=127.0.0.1 or remove VIBE_AUTH_DISABLED to fix !!!')
    # Limit concurrent threads to prevent resource exhaustion
    max_threads = int(os.environ.get('VIBE_MAX_THREADS', '128'))
    class LimitedThreadingHTTPServer(ThreadingHTTPServer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.max_children = max_threads
            self.active_children = 0
        def process_request(self, request, client_address):
            if self.active_children >= self.max_children:
                self.handle_error(request, client_address)
                return
            self.active_children += 1
            super().process_request(request, client_address)
        def close_request(self, request):
            self.active_children = max(0, self.active_children - 1)
            super().close_request(request)
    srv = LimitedThreadingHTTPServer((addr, port), H)
    logging.info('Vibe-Trading server starting')
    logging.info('  Python   : %s (%s)', platform.python_version(), _sys.platform)
    logging.info('  Bind     : %s:%d', addr, port)
    if _RUNTIME_DESCRIPTION:
        logging.info('  Runtime  : %s', _RUNTIME_DESCRIPTION)
    logging.info('  Audit    : %s',
                 'DISABLED (VIBE_AUDIT_DISABLED=1)'
                 if os.environ.get('VIBE_AUDIT_DISABLED') else 'enabled')
    logging.info('  Auth     : %s',
                 'DISABLED (VIBE_AUTH_DISABLED=1)'
                 if auth_disabled else 'enabled')
    logging.info('  Data dir : %s', DATA)
    logging.info('Vibe-Trading listening on %s:%d', addr, port)
    srv.serve_forever()
