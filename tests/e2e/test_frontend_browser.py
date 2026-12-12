"""E-2: Playwright 浏览器端到端测试。

覆盖：dashboard 加载 → 鉴权 → 触发 /api/chat → 看到响应 → 401 触发 reauth。
仅当 playwright 已安装时启用；缺则跳过（CI fast 阶段不阻塞）。

运行方式：
  pip install playwright pytest-playwright
  playwright install chromium
  python -m pytest tests/e2e/test_frontend_browser.py -v

环境变量（可选）：
  VIBE_E2E_BASE_URL    默认 http://127.0.0.1:8765
  VIBE_E2E_AUTH_TOKEN  Bearer token（默认从本地 IP 白名单）
  VIBE_E2E_HEADLESS=0  弹窗模式
  VIBE_E2E_TIMEOUT_MS  默认 15000
"""
from __future__ import annotations

import os
import socket

import pytest

# ── Playwright 缺则整文件跳过 ─────────────────────────────────────────────
try:
    from playwright.sync_api import Browser, Page, sync_playwright  # noqa: F401
    _HAS_PLAYWRIGHT = True
except ImportError:
    _HAS_PLAYWRIGHT = False

pytestmark = pytest.mark.skipif(
    not _HAS_PLAYWRIGHT,
    reason="playwright not installed (pip install playwright)",
)


BASE_URL = os.environ.get("VIBE_E2E_BASE_URL", "http://127.0.0.1:8765")
AUTH_TOKEN = os.environ.get("VIBE_E2E_AUTH_TOKEN", "")
HEADLESS = os.environ.get("VIBE_E2E_HEADLESS", "1") != "0"
TIMEOUT_MS = int(os.environ.get("VIBE_E2E_TIMEOUT_MS", "15000"))


def _app_reachable(url: str, timeout: float = 1.0) -> bool:
    """探测 app 是否在 url 上监听（仅 TCP 检查，不发请求）。"""
    from urllib.parse import urlparse
    p = urlparse(url)
    host = p.hostname or "127.0.0.1"
    port = p.port or (443 if p.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


@pytest.fixture(scope="module")
def browser():
    if not _HAS_PLAYWRIGHT:
        yield None
        return
    if not _app_reachable(BASE_URL):
        pytest.skip(f"vibe-trading app not reachable at {BASE_URL}")
    # S-1: chromium 二进制缺失 → 优雅 skip（而非 launch 抛错）
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(headless=HEADLESS)
            yield b
            b.close()
    except Exception as e:
        if "Executable doesn't exist" in str(e) or "playwright install" in str(e).lower():
            pytest.skip("chromium binary not installed (run: playwright install chromium)")
        raise


@pytest.fixture
def page(browser):
    # browser fixture 已 skip 时返回 None（fixture 内 skip 会中断当前 test）
    if browser is None:
        pytest.skip("browser fixture unavailable")
    ctx = browser.new_context()
    if AUTH_TOKEN:
        ctx.add_init_script(f"localStorage.setItem('auth_token', '{AUTH_TOKEN}')")
    p = ctx.new_page()
    p.set_default_timeout(TIMEOUT_MS)
    yield p
    ctx.close()


# ─────────────── 用例 ───────────────

def test_dashboard_loads(page: Page):
    """E-2.1: dashboard HTML 加载 + 关键元素存在。"""
    page.goto(BASE_URL + "/", wait_until="domcontentloaded")
    # SPA can keep polling/WebSocket traffic alive; waiting for networkidle is flaky.
    page.wait_for_selector("body", timeout=TIMEOUT_MS)
    # 标题或主容器存在（任一即可；不强耦合文案）
    body = page.locator("body").inner_text()
    assert body.strip(), "empty body"
    assert "404" not in page.title().lower(), "404 page"


def test_auth_status_returns_ok(page: Page):
    """E-2.2: /api/auth/status 返回 JSON（无论 enabled/disabled）。"""
    resp = page.request.get(BASE_URL + "/api/auth/status")
    assert resp.ok, f"auth/status failed: {resp.status}"
    data = resp.json()
    assert isinstance(data.get("auth_required"), bool), (
        f"unexpected auth/status shape: {data}"
    )


def test_health_endpoint(page: Page):
    """E-2.3: /api/health 200 + ts 字段。"""
    resp = page.request.get(BASE_URL + "/api/health")
    assert resp.status == 200
    data = resp.json()
    assert data.get("ok") is True
    assert isinstance(data.get("ts"), int)


def test_chat_401_triggers_reauth(page: Page):
    """E-2.4: 无凭证聊天请求在鉴权开启时必须返回 401。

    鉴权关闭的容器冒烟环境无法验证 401 分支，此时显式跳过；
    其他 400/403 属于请求体或 CSRF 错误，不能伪装成鉴权通过。
    """
    auth_status = page.request.get(BASE_URL + "/api/auth/status").json()
    if not auth_status.get("auth_required", True):
        pytest.skip("auth disabled in this smoke environment")

    # 清除任何 token，确保无授权
    page.goto(BASE_URL + "/")
    page.evaluate("localStorage.removeItem('auth_token')")
    resp = page.request.post(
        BASE_URL + "/api/chat",
        json={"message": "ping"},
    )
    assert resp.status == 401, f"unexpected status {resp.status} from /api/chat"


def test_research_llm_toggle_defaults_off(page: Page):
    """Research LLM calls must remain visibly opt-in in the browser UI."""
    page.goto(BASE_URL + "/", wait_until="domcontentloaded")
    page.click('[data-view="research"]')
    toggle = page.wait_for_selector("#research-llm", timeout=TIMEOUT_MS)
    assert toggle is not None
    assert not toggle.is_checked()


def test_factor_library_lists_real_factors(page: Page):
    """The factor browser must render factors served by /api/factors."""
    page.goto(BASE_URL + "/", wait_until="domcontentloaded")
    page.click('[data-view="factors"]')
    page.wait_for_selector("#factor-table tbody tr", timeout=TIMEOUT_MS)
    assert page.locator("#factor-table tbody tr").count() > 0


def test_factor_mining_and_leaderboard_controls(page: Page):
    """Factor mining, ranking, and detail affordances must render safely."""
    page.goto(BASE_URL + "/", wait_until="domcontentloaded")
    page.click('[data-view="factors"]')

    assert page.wait_for_selector("#factor-mine-run", timeout=TIMEOUT_MS) is not None
    assert page.wait_for_selector("#factor-mine-symbols", timeout=TIMEOUT_MS) is not None
    assert page.wait_for_selector("#factor-leaderboard-table", timeout=TIMEOUT_MS) is not None
    assert page.wait_for_selector("#factor-correlation-table", timeout=TIMEOUT_MS) is not None

    leaderboard = page.request.get(BASE_URL + "/api/factors/leaderboard?limit=10")
    assert leaderboard.status == 200
    assert isinstance(leaderboard.json().get("factors"), list)

    correlation = page.request.get(BASE_URL + "/api/factors/correlation?limit=10")
    assert correlation.status == 200
    correlation_body = correlation.json()
    assert isinstance(correlation_body.get("factor_names"), list)
    assert isinstance(correlation_body.get("high_correlation_pairs"), list)

    page.wait_for_selector("#factor-table [data-factor-id]", timeout=TIMEOUT_MS)
    page.locator("#factor-table [data-factor-id]").first.click()
    page.wait_for_selector("#factor-detail-modal:not(.hidden)", timeout=TIMEOUT_MS)
    assert page.locator("#factor-detail-code").inner_text().strip()
    page.click("#factor-detail-close")
    page.wait_for_selector("#factor-detail-modal", state="attached", timeout=TIMEOUT_MS)
    assert "hidden" in page.locator("#factor-detail-modal").get_attribute("class")


def test_paper_and_attribution_views_render_controls(page: Page):
    """Paper and attribution views must expose their documented controls."""
    page.goto(BASE_URL + "/", wait_until="domcontentloaded")
    page.click('[data-view="paper"]')
    assert page.wait_for_selector("#paper-refresh", timeout=TIMEOUT_MS) is not None
    assert page.wait_for_selector("#paper-history", timeout=TIMEOUT_MS) is not None

    page.click('[data-view="attribution"]')
    assert page.wait_for_selector("#att-run-id", timeout=TIMEOUT_MS) is not None
    assert page.wait_for_selector("#att-run", timeout=TIMEOUT_MS) is not None


# 备注：路由 / 静态 / 审计契约的 6+ 用例已迁移到 test_http_contract.py
# （纯 stdlib，无需 chromium；本文件仅保留需要真实浏览器引擎的 4 例）。
