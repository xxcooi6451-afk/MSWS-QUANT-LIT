"""Playwright 实测：验证本轮前端升级修复在真实浏览器中生效。

注意：页面 CSP 为 script-src 'self'（禁 eval），因此所有 wait_for_function /
evaluate 均必须传箭头函数字符串（Playwright 直接调用函数，不走页面 eval），
裸表达式字符串在需要轮询时会被 CSP 以 EvalError 拦截。

覆盖修复项：
  1. 未认证首屏：initAuth 401 -> forceReauth -> 解锁层可见 / 主界面隐藏
  2. 解锁流程：#unlock-save -> /api/auth/cookie 种 httpOnly cookie -> 主界面恢复
  3. 聊天鉴权头：sendChat 携带 Bearer + CSRF，通过 401/403 门（不触发 forceReauth）
  4. 热点按需加载：core.js 派发 view:change -> hotspot.js 监听触发 loadSummary
  5. drawLine 修复：每系列独立 x 轴缩放 + 顶部图例
  6. 归因挂钩：window.renderBtResult 被 patch，带 id 的结果自动揭出归因面板
  7. 登出全清理：auth_token / vibe_chats_v1 / sessionStorage / 会话 cookie + auth:reset 清内存会话
  8. 清除按钮：解锁层保持可见（无空白页）+ Enter 键提交（内联脚本迁移后事件仍注册）

用法（由 with_server.py 托管带鉴权后端）：
  set VIBE_AUTH_TOKEN=e2e-test-token-1234567890ab
  set VIBE_E2E_AUTH_TOKEN=e2e-test-token-1234567890ab
  set PORT=8765 & set BIND_ADDR=127.0.0.1
  python with_server.py --server "python -m deploy.app_server" --port 8765 -- python tests/e2e/verify_upgrades.py
"""

import os
import sys

from playwright.sync_api import TimeoutError as PWTimeout
from playwright.sync_api import sync_playwright

BASE_URL = os.environ.get("VIBE_E2E_BASE_URL", "http://127.0.0.1:8765")
TOKEN = os.environ.get("VIBE_E2E_AUTH_TOKEN", "e2e-test-token-1234567890ab")

RESULTS = []


def check(name, cond, detail=""):
    ok = bool(cond)
    RESULTS.append((name, ok, detail))
    print("[PASS] " + name if ok else "[FAIL] " + name, flush=True)
    if detail:
        print("       -> " + str(detail)[:160], flush=True)


def run():
    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context()
        page = ctx.new_page()
        page.set_default_timeout(20000)
        js_errors = []
        page.on("pageerror", lambda e: js_errors.append(str(e)))

        # ── 1. 未认证首屏：解锁层可见、主界面隐藏 ─────────────────────
        page.goto(BASE_URL + "/", wait_until="domcontentloaded")
        page.wait_for_function(
            """() => {
                const o = document.getElementById('unlock-overlay');
                const m = document.getElementById('app-main');
                return o && !o.classList.contains('hidden')
                    && m && getComputedStyle(m).display === 'none';
            }""",
            timeout=15000,
        )
        check("1. 未认证首屏解锁层可见", True)
        check("1b. 主界面已隐藏（forceReauth 路径生效）", True)
        page.wait_for_function(
            "() => document.getElementById('health').textContent.includes('服务在线')",
            timeout=15000,
        )
        check(
            "1c. 健康指示器在线（/api/health 免鉴权）",
            True,
            (page.text_content("#health") or "").strip(),
        )

        # ── 2. 解锁：保存 token ──────────────────────────────────────
        page.fill("#unlock-token", TOKEN)
        page.click("#unlock-save")
        page.wait_for_function(
            "() => document.getElementById('unlock-overlay').classList.contains('hidden')",
            timeout=15000,
        )
        check("2. 保存 token 后解锁层关闭", True)
        app_vis = page.eval_on_selector(
            "#app-main", "el => getComputedStyle(el).display !== 'none'"
        )
        check("2b. 主界面恢复显示", app_vis)
        check(
            "2c. localStorage auth_token 已存（降级后备）",
            page.evaluate("() => localStorage.getItem('auth_token')") == TOKEN,
        )
        cookies = {c["name"]: c for c in ctx.cookies()}
        sess = cookies.get("auth_token")
        check(
            "2d. httpOnly 会话 cookie 已种下",
            bool(sess) and sess.get("httpOnly") is True,
        )
        check("2e. csrftoken cookie 已种下（CSRF 双提交）", "csrftoken" in cookies)

        # ── 3. 聊天鉴权头（Bearer + CSRF）+ 鉴权门 ───────────────────
        # 服务端 chat() 过鉴权门后【立即】下发 200+SSE 头，之后才连上游 LLM，
        # 因此「请求头内容」与「鉴权门状态码」均不依赖上游延迟，可确定性验证；
        # 气泡渲染真实流式优先，上游挂起 25s 则切换 mock SSE 兜底（渲染链路一致）。
        chat_hdrs, mock_mode = {}, {"on": False}

        def _on_chat(route):
            h = route.request.headers
            if "auth" not in chat_hdrs:
                chat_hdrs["auth"] = h.get("authorization", "")
                chat_hdrs["csrf"] = h.get("x-csrf-token", "")
            if mock_mode["on"]:
                route.fulfill(
                    status=200,
                    content_type="text/event-stream; charset=utf-8",
                    body='data: {"delta":"鉴权头确认无误，链路正常"}\n\ndata: [DONE]\n\n',
                )
            else:
                route.continue_()

        page.route("**/api/chat", _on_chat)
        page.fill("#chat-text", "你好，回复一个字即可")
        with page.expect_response(
            lambda r: r.request.method == "POST" and "/api/chat" in r.url, timeout=20000
        ) as resp_info:
            page.click("#btn-send")
        gate_status = resp_info.value.status
        check(
            "3. 真实服务端鉴权门返回 200（Bearer+CSRF 被接受，非 401/403）",
            gate_status == 200,
            f"状态码={gate_status}",
        )
        check(
            "3a. sendChat 请求携带 Authorization: Bearer <token>",
            chat_hdrs.get("auth") == "Bearer " + TOKEN,
            "实际头: {}".format(chat_hdrs.get("auth", "")),
        )
        check(
            "3b. sendChat 请求携带 X-CSRF-Token（CSRF 双提交）",
            bool(chat_hdrs.get("csrf")),
            "实际头: {}".format(chat_hdrs.get("csrf", "")),
        )
        # 气泡：真实流式回复优先；上游 LLM 挂起则 mock SSE 兜底（按钮可能仍
        # disabled，故直接调全局 sendChat()，事件注册路径与真实点击一致）
        _bubble_ready = """() => {
            const b = document.querySelectorAll('#chat-box .msg.bot');
            const last = b[b.length - 1];
            return last && last.textContent.trim().length > 3;
        }"""
        bubble_src = "真实流式回复"
        try:
            page.wait_for_function(_bubble_ready, timeout=25000)
        except PWTimeout:
            mock_mode["on"] = True
            page.fill("#chat-text", "渲染链路自检")
            page.evaluate("() => sendChat()")
            page.wait_for_function(_bubble_ready, timeout=10000)
            bubble_src = "mock SSE 兜底（上游 LLM 超时，鉴权门已单独验证）"
        bubble = page.evaluate(
            """() => {
                const b = document.querySelectorAll('#chat-box .msg.bot');
                return b[b.length - 1].textContent.trim();
            }"""
        )
        check(f"3c. bot 气泡有内容（{bubble_src}）", len(bubble) > 3, bubble[:80])
        check("3d. 回复非『鉴权失效』", "鉴权失效" not in bubble)
        check(
            "3e. 聊天记录写入 vibe_chats_v1",
            bool(page.evaluate("() => localStorage.getItem('vibe_chats_v1')")),
        )
        overlay_back = page.eval_on_selector(
            "#unlock-overlay", "el => !el.classList.contains('hidden')"
        )
        check(
            "3f. 解锁层未重现（401/403 不再触发 forceReauth 清会话）", not overlay_back
        )
        page.unroute("**/api/chat")

        # ── 4. 热点按需加载（view:change 事件派发）────────────────────
        initial_hot = (page.text_content("#hotspot-date") or "").strip()
        page.click('.nav-btn[data-view="hotspot"]')
        page.wait_for_function(
            """() => {
                const t = document.getElementById('hotspot-date').textContent.trim();
                return t && !t.startsWith('数据加载中') && !t.startsWith('加载中');
            }""",
            timeout=20000,
        )
        hot_text = (page.text_content("#hotspot-date") or "").strip()
        check(
            f"4. 热点页按需加载已触发（初始文案: {initial_hot}）",
            not hot_text.startswith("数据加载中"),
            "日期栏: " + hot_text,
        )
        check(
            "4b. 热点接口通过鉴权（无 unauthorized/401）",
            "unauthorized" not in hot_text and "401" not in hot_text,
            hot_text,
        )

        # ── 5. drawLine 修复：独立 x 缩放 + 图例（页面内直接单测）────────
        geom = page.evaluate(
            """() => {
                const c = document.createElement('canvas');
                c.width = 600; c.height = 200;
                // 注意：绿系列须与红线方向相反（修复前 2 点系列末点仅≈188）。
                // 若同为 1->5 上升对角线，两线几何重合，后画的绿线会整条遮住红线。
                drawLine(c, [
                  {data:[['a',1],['b',2],['c',3],['d',4],['e',5]], color:'#ff0000', label:'系列甲'},
                  {data:[['a',5],['b',1]], color:'#00ff00', label:'系列乙'}
                ]);
                const img = c.getContext('2d').getImageData(0, 0, 600, 200).data;
                let redMaxX = -1, greenMaxX = -1, legendPix = 0;
                for (let y = 0; y < 200; y++) for (let x = 0; x < 600; x++) {
                    const i = (y * 600 + x) * 4;
                    const r = img[i], g = img[i+1], b = img[i+2], a = img[i+3];
                    if (a < 40) continue;
                    if (r > 180 && g < 90 && b < 90) {
                        if (x > redMaxX) redMaxX = x;
                        if (y < 25 && x > 50) legendPix++;
                    }
                    if (g > 180 && r < 90 && b < 90) {
                        if (x > greenMaxX) greenMaxX = x;
                        if (y < 25 && x > 50) legendPix++;
                    }
                }
                return {redMaxX, greenMaxX, legendPix};
            }"""
        )
        # 画布 600 宽：pad.l=56, pad.r=14 -> 末点 x≈586；修复前 2 点系列末点仅≈188
        check(
            "5. drawLine 各系列独立 x 缩放（5 点系列满幅）",
            geom["redMaxX"] >= 560,
            "红系列最右像素 x={} (期望≈586)".format(geom["redMaxX"]),
        )
        check(
            "5b. drawLine 各系列独立 x 缩放（2 点系列满幅，修复前仅≈188）",
            geom["greenMaxX"] >= 560,
            "绿系列最右像素 x={} (期望≈586)".format(geom["greenMaxX"]),
        )
        check(
            "5c. 图例已绘制（顶部 y<25 彩色像素）",
            geom["legendPix"] > 20,
            "图例区像素数={}".format(geom["legendPix"]),
        )

        # ── 6. 归因挂钩：renderBtResult 补丁 ──────────────────────────
        patched = page.evaluate("() => window._attributionPatched === true")
        check("6. window.renderBtResult 已被归因挂钩补丁", patched)
        page.evaluate(
            """() => window.renderBtResult({
                id: '__e2e_hook_check__',
                metrics: {total_return: 12.34, annual_return: 20, max_drawdown: -5,
                          sharpe: 1.5, win_rate: 55, final_value: 112000,
                          benchmark_return: 5, days: 100},
                nav: [{date:'2026-01-01', value:100000}, {date:'2026-01-02', value:101000},
                      {date:'2026-01-03', value:102500}, {date:'2026-01-04', value:103000},
                      {date:'2026-01-05', value:105000}],
                benchmark: [{date:'2026-01-01', value:100000},
                            {date:'2026-01-05', value:101000}],
                trades: []
            })"""
        )
        # 挂钩应揭出面板并发起归因请求（id 不存在 -> 最终 att-error 或 att-content）
        page.wait_for_function(
            """() => {
                const p = document.getElementById('bt-attribution');
                if (!p || p.classList.contains('hidden')) return false;
                const l = document.getElementById('att-loading');
                return l && l.classList.contains('hidden');
            }""",
            timeout=15000,
        )
        check("6b. renderBtResult 挂钩揭出归因面板（自动请求归因数据）", True)
        ncards = page.eval_on_selector("#bt-metrics", "el => el.children.length")
        check("6c. 回测指标卡渲染（8 张）", ncards == 8, f"卡片数={ncards}")
        drawn = page.evaluate(
            """() => {
                const c = document.getElementById('bt-chart');
                const img = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                let n = 0;
                for (let i = 3; i < img.length; i += 4) if (img[i] > 40) n++;
                return {w: c.width, n};
            }"""
        )
        check(
            "6d. 回测净值曲线已绘制（含图例）",
            drawn["w"] >= 300 and drawn["n"] > 200,
            "canvas {}px, 非空像素 {}".format(drawn["w"], drawn["n"]),
        )

        # ── 7. 登出：全清理 + auth:reset ─────────────────────────────
        page.click("#btn-logout")
        page.wait_for_function(
            """() => {
                const o = document.getElementById('unlock-overlay');
                const m = document.getElementById('app-main');
                return o && !o.classList.contains('hidden')
                    && m && getComputedStyle(m).display === 'none';
            }""",
            timeout=15000,
        )
        check("7. 登出后解锁层重现、主界面隐藏", True)
        check(
            "7b. localStorage auth_token 已清除",
            page.evaluate("() => localStorage.getItem('auth_token')") is None,
        )
        check(
            "7c. vibe_chats_v1 已清除（L-3 补漏）",
            page.evaluate("() => localStorage.getItem('vibe_chats_v1')") is None,
        )
        check(
            "7d. sessionStorage 已清空",
            page.evaluate("() => sessionStorage.length === 0"),
        )
        box_txt = page.text_content("#chat-box") or ""
        check(
            "7e. 聊天框回到欢迎语（auth:reset 清内存会话）",
            "阿祖" in box_txt and "你好" in box_txt,
            box_txt.strip()[:60],
        )
        sess_left = [c for c in ctx.cookies() if c["name"] == "auth_token"]
        check("7f. 会话 cookie 已由服务端清除", len(sess_left) == 0)

        # ── 8. 清除按钮：无空白页 + Enter 提交 ────────────────────────
        page.fill("#unlock-token", "leftover-value-should-be-cleared")
        page.click("#unlock-clear")
        page.wait_for_timeout(400)
        still_vis = page.eval_on_selector(
            "#unlock-overlay", "el => !el.classList.contains('hidden')"
        )
        check("8. 清除后解锁层保持可见（无空白死页）", still_vis)
        check("8b. token 输入框已清空", (page.input_value("#unlock-token") or "") == "")
        # Enter 键提交重新解锁（内联脚本迁移到 core.js 后事件仍注册）
        page.fill("#unlock-token", TOKEN)
        page.press("#unlock-token", "Enter")
        page.wait_for_function(
            "() => document.getElementById('unlock-overlay').classList.contains('hidden')",
            timeout=15000,
        )
        check("8c. Enter 键提交解锁成功（事件迁移无丢失）", True)

        # ── 9. 全程无 JS 页面错误 ─────────────────────────────────────
        real_errors = [e for e in js_errors if "favicon" not in e]
        check(
            "9. 全程无 JS 页面错误",
            len(real_errors) == 0,
            "; ".join(real_errors[:3]) if real_errors else "",
        )

        browser.close()

    fails = [r for r in RESULTS if not r[1]]
    print(
        "\n==== 验证结果: %d 通过 / %d 失败 / 共 %d 项 ===="
        % (len(RESULTS) - len(fails), len(fails), len(RESULTS)),
        flush=True,
    )
    for name, _ok, detail in fails:
        print(f"  FAIL: {name} -- {detail}", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(run())
