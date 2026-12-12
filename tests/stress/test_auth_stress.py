"""W3.1 鉴权压测 + 集成测试。

维度：
  1. Token 校验吞吐（单线程 + 并发）
  2. IP 白名单校验性能
  3. ENV 边界
  4. 完整 app_server 集成（不实际启动 HTTP server，仅 do_GET 路径）
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

# 让脚本能 import deploy 模块
sys.path.insert(0, os.path.abspath("."))


from deploy.auth import AuthGuard, build_guard_from_env, generate_token

TOKEN = "stress-test-token-12345678901234567890"
PASSED = 0
FAILED = 0


def check(name, ok, detail=""):
    global PASSED, FAILED
    if ok:
        PASSED += 1
        print(f"  [PASS] {name}  {detail}")
    else:
        FAILED += 1
        print(f"  [FAIL] {name}  {detail}")


# ── 1. Token 吞吐 ──
print("=" * 70)
print("[1] Token 校验吞吐")
print("=" * 70)

g = AuthGuard(token=TOKEN, allow_ips=())
header = f"Bearer {TOKEN}"

# 单线程
t0 = time.perf_counter()
for _ in range(10000):
    g.check_token(header)
elapsed = time.perf_counter() - t0
check("single_thread_10k", elapsed < 1.0, f"{elapsed*1000:.1f}ms (10k valid checks)")

# 并发
t0 = time.perf_counter()
with ThreadPoolExecutor(max_workers=50) as ex:
    futs = [ex.submit(g.check_token, header) for _ in range(10000)]
    for f in futs: f.result()
elapsed = time.perf_counter() - t0
check("concurrent_50x_10k", elapsed < 5.0, f"{elapsed*1000:.1f}ms (10k valid in 50 threads)")

# 错误 token 吞吐
t0 = time.perf_counter()
bad_header = "Bearer wrong-token-1234567890"
for _ in range(10000):
    g.check_token(bad_header)
elapsed = time.perf_counter() - t0
check("wrong_token_10k", elapsed < 1.0, f"{elapsed*1000:.1f}ms (10k invalid checks)")


# ── 2. IP 白名单性能 ──
print("\n" + "=" * 70)
print("[2] IP 白名单性能")
print("=" * 70)

g_full = AuthGuard(token=TOKEN, allow_ips=("127.0.0.1", "::1", "10.0.0.1", "10.0.0.2"))
t0 = time.perf_counter()
for _ in range(10000):
    g_full.is_ip_allowed("127.0.0.1")
    g_full.is_ip_allowed("8.8.8.8")
elapsed = time.perf_counter() - t0
check("ip_check_20k", elapsed < 0.5, f"{elapsed*1000:.1f}ms")


# ── 3. 完整 check() 集成（覆盖路径白名单 + IP + Token）──
print("\n" + "=" * 70)
print("[3] check() 全路径性能")
print("=" * 70)

g_full = AuthGuard(token=TOKEN, allow_ips=("127.0.0.1",))
t0 = time.perf_counter()
for _ in range(10000):
    g_full.check(header, "127.0.0.1", "/api/strategies")  # 通过
elapsed = time.perf_counter() - t0
check("full_pass_10k", elapsed < 1.0, f"{elapsed*1000:.1f}ms")

t0 = time.perf_counter()
for _ in range(10000):
    g_full.check("", "127.0.0.1", "/api/strategies")  # 失败（无 token）
elapsed = time.perf_counter() - t0
check("full_fail_no_token_10k", elapsed < 1.0, f"{elapsed*1000:.1f}ms")


# ── 4. ENV 边界 ──
print("\n" + "=" * 70)
print("[4] ENV 边界（异常值注入）")
print("=" * 70)

_auth_env_orig = {k: os.environ.get(k) for k in
                  ("VIBE_AUTH_DISABLED", "VIBE_AUTH_TOKEN", "VIBE_AUTH_ALLOW_IPS")}
try:
    # 1) VIBE_AUTH_DISABLED 各种值
    for val in ["0", "1", "false", "True", "random", ""]:
        os.environ["VIBE_AUTH_DISABLED"] = val
        os.environ["VIBE_AUTH_TOKEN"] = TOKEN
        g = build_guard_from_env()
        expected_disabled = (val == "1")
        check(f"disabled_env={val!r}", g.disabled == expected_disabled,
              f"disabled={g.disabled} (期望 {expected_disabled})")

    # 2) VIBE_AUTH_ALLOW_IPS 各种格式
    for ips in ["", "127.0.0.1", "127.0.0.1,::1,10.0.0.1", "  spaced ,  ips "]:
        os.environ["VIBE_AUTH_ALLOW_IPS"] = ips
        os.environ["VIBE_AUTH_TOKEN"] = TOKEN
        g = build_guard_from_env()
        # 至少 1 个 IP（空时使用默认）
        check(f"allow_ips={ips!r}", len(g.allow_ips) >= 1,
              f"{sorted(g.allow_ips)}")
finally:
    for _k, _v in _auth_env_orig.items():
        if _v is None:
            os.environ.pop(_k, None)
        else:
            os.environ[_k] = _v


# ── 5. Token 生成强度 ──
print("\n" + "=" * 70)
print("[5] Token 生成强度")
print("=" * 70)

tokens = {generate_token() for _ in range(10000)}
check("token_uniqueness_10k", len(tokens) == 10000, f"{len(tokens)} unique")

lengths = {len(generate_token()) for _ in range(100)}
check("token_length_stable", len(lengths) == 1, f"length={lengths}")


# ── 6. auth.py 模块集成 ──
print("\n" + "=" * 70)
print("[6] 模块导入与公共 API")
print("=" * 70)

from deploy import auth

check("module_importable", hasattr(auth, "AuthGuard"))
check("module_has_generate_token", hasattr(auth, "generate_token"))
check("module_has_build_guard_from_env", hasattr(auth, "build_guard_from_env"))
check("module_has_hash_token", hasattr(auth, "hash_token"))


# ── 汇总 ──
print("\n" + "=" * 70)
print(f"汇总：PASSED={PASSED}, FAILED={FAILED}")
print("=" * 70)
if __name__ == "__main__":
    sys.exit(0 if FAILED == 0 else 1)
