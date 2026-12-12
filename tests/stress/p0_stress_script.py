"""P0 压力测试脚本（独立可执行）。

注：本文件为有意改名。旧名 test_p0_stress.py 因带 test_ 前缀会被 pytest
收集导致断言风格不兼容，故改名 p0_stress_script.py 并移除 pytest.ini 的 --ignore。
"""
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, '.')
os.environ['SNAPSHOT_FORCE'] = '1'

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

# ── 1. 并发安全 ──
print("\n" + "="*70)
print("[1] 并发调用 dry-run（50 次，20 线程）")
print("="*70)
from home.snapshot_worker.daily_scheduler import run

os.environ['SNAPSHOT_DRY_RUN'] = '1'

from concurrent.futures import ThreadPoolExecutor, as_completed


def worker(i):
    return run(force=True, dry_run=True)

t0 = time.time()
with ThreadPoolExecutor(max_workers=20) as ex:
    futs = [ex.submit(worker, i) for i in range(50)]
    results = [f.result() for f in as_completed(futs)]
elapsed = time.time() - t0

ok = all(rc == 0 for rc in results)
check("concurrent_dry_run", ok, f"all rc=0, {elapsed*1000:.0f}ms")

# ── 2. ENV 边界 ──
print("\n" + "="*70)
print("[2] ENV 解析鲁棒性")
print("="*70)
for val in ['1', '0', '2', '', 'false', 'True', 'random']:
    os.environ['SNAPSHOT_DRY_RUN'] = val
    os.environ['SNAPSHOT_FORCE'] = '1'
    rc = run(force=True, dry_run=True)
    expected_rc = 0
    ok = rc == expected_rc
    check(f"env_value={val!r}", ok, f"rc={rc}")

# ── 3. dry-run 内存与吞吐 ──
print("\n" + "="*70)
print("[3] dry-run 1000 次吞吐")
print("="*70)
os.environ['SNAPSHOT_DRY_RUN'] = '1'
t0 = time.time()
for _i in range(1000):
    rc = run(force=True, dry_run=True)
    if rc != 0:
        break
elapsed = time.time() - t0
ok = rc == 0 and elapsed < 30
check("1000_iterations", ok, f"{elapsed:.2f}s ({elapsed/1000*1000:.2f}ms/iter)")

# ── 4. 超时注入 ──
print("\n" + "="*70)
print("[4] subprocess 超时注入")
print("="*70)
from home.snapshot_worker import daily_scheduler as ds

os.environ['SNAPSHOT_DRY_RUN'] = '0'
os.environ['SNAPSHOT_FORCE'] = '1'

orig_run = subprocess.run
call_count = {'n': 0}
def fake_run_timeout(*args, **kwargs):
    cmd = ' '.join(str(c) for c in (args[0] if args else kwargs.get('args', [])))
    if 'update_sectors.py' in cmd and call_count['n'] == 0:
        call_count['n'] += 1
        raise subprocess.TimeoutExpired(cmd, 300)
    return orig_run(*args, **kwargs)

ds.subprocess.run = fake_run_timeout
rc = ds.run(force=True)
ds.subprocess.run = orig_run
check("step1_timeout", rc == 1, f"rc={rc}")

# ── 5. 非 0 退出码注入 ──
print("\n" + "="*70)
print("[5] subprocess 非 0 退出码注入")
print("="*70)
def fake_run_nonzero(*args, **kwargs):
    class FakeResult:
        returncode = 1
        stderr = "simulated failure\n"
    return FakeResult()

ds.subprocess.run = fake_run_nonzero
rc = ds.run(force=True)
ds.subprocess.run = orig_run
check("nonzero_exit", rc == 1, f"rc={rc}")

# ── 6. 路径异常（不可写目录） ──
print("\n" + "="*70)
print("[6] 不可写目录")
print("="*70)
import tempfile

with tempfile.TemporaryDirectory() as tmp:
    readonly = Path(tmp) / 'readonly'
    readonly.mkdir()
    try:
        readonly.chmod(0o444)
        from home.snapshot_worker.daily_scheduler import step3_create_snapshot
        try:
            result = step3_create_snapshot('2026-09-11')
            check("readonly_dir", result is None, f"result={result}")
        except (PermissionError, OSError) as e:
            # step3_create_snapshot 已捕获 FileNotFoundError 但 PermissionError 会逃逸
            # 这是真实边界 — 应改进为捕获通用 OSError
            check("readonly_dir_catch", False, f"逃逸: {type(e).__name__}")
    finally:
        readonly.chmod(0o755)

# ── 7. 边界日期 ──
print("\n" + "="*70)
print("[7] 异常日期输入")
print("="*70)
from home.snapshot_worker.daily_scheduler import step3_create_snapshot

for bad in ['2026-13-01', 'not-a-date', '', '2026/09/12', '20260912']:
    try:
        result = step3_create_snapshot(bad)
        check(f"date={bad!r}", result is None, f"result={result}")
    except ValueError:
        # ValueError 未被捕获 — 应改进
        check(f"date={bad!r}_catch", False, "ValueError 未捕获")
    except Exception as e:
        check(f"date={bad!r}_escape", False, f"{type(e).__name__} 逃逸")

# ── 汇总 ──
print("\n" + "="*70)
print(f"汇总：PASSED={PASSED}, FAILED={FAILED}")
print("="*70)
sys.exit(0 if FAILED == 0 else 1)
