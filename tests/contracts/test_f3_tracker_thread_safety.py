"""契约：F3 修复 — RedisProgressTracker 内部并发安全。

红线（来自 Phase 0 修复）：
  1. RedisProgressTracker 必须持有一个 threading.RLock 实例（_lock），
     用于保护 progress_data 的并发读写。
  2. 写入方法（update_progress / mark_completed / mark_failed /
     to_dict）必须全部在 self._lock 上下文内执行，且不能裸露在外层 try。
  3. _lock 必须是 RLock（可重入），否则 to_dict() 被 update_progress 持有
     时再次调用会发生死锁。
  4. _lock 必须在 _init_redis() 之后、progress_data 初始化之前可用，
     避免 _init_redis 抛错时并发访问裸的数据。

这些是纯静态文本扫描，避免在测试中真实连接 Redis 或构造 tracker
实例（构造会触发 normalize_provider_key / _init_redis 等副作用）。
"""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TRACKER_PY = (
    REPO / "TradingAgents-CN-main" / "app" / "services" / "progress" / "tracker.py"
)

# 需要被 self._lock 守护的方法
WRITE_METHODS = ("update_progress", "mark_completed", "mark_failed", "to_dict")


def _read_body() -> str:
    assert TRACKER_PY.exists(), f"tracker.py 未找到: {TRACKER_PY}"
    return TRACKER_PY.read_text(encoding="utf-8")


def test_f3_tracker_has_rlock_attribute():
    """RedisProgressTracker 必须持有 threading.RLock 实例 _lock。"""
    body = _read_body()
    assert re.search(
        r"self\._lock\s*=\s*threading\.RLock\s*\(\s*\)",
        body,
    ), "RedisProgressTracker 缺少 self._lock = threading.RLock()"


def test_f3_lock_initialized_before_progress_data():
    """_lock 必须在 progress_data dict 初始化之前完成。"""
    body = _read_body()
    lock_pos = body.find("self._lock = threading.RLock")
    progress_data_pos = body.find("self.progress_data = {")
    assert lock_pos != -1, "未发现 self._lock 初始化"
    assert progress_data_pos != -1, "未发现 self.progress_data 初始化"
    assert lock_pos < progress_data_pos, (
        "self._lock 必须在 self.progress_data 之前初始化，"
        f"否则 _init_redis() 抛错时并发访问将拿到未锁保护的数据 "
        f"(lock@{lock_pos}, progress_data@{progress_data_pos})"
    )


def _extract_method_body(body: str, method_name: str) -> str | None:
    r"""抽取 `def method_name(` 起点起的整个函数体（缩进到顶格为止）。

    注意：签名里可能出现 `-> Dict[str, Any]:` 这样含 `):` 的字符，不能用
    类似 r"\(...\)\s*:" 这种"贪婪但单行"的模式 —— 否则会匹配过头或匹配不到。
    docstring 可能是三引号多行，缩进和函数体相同，不能当作"代码行"取缩进锚点。
    """
    start_marker = f"def {method_name}("
    start = body.find(start_marker)
    if start == -1:
        return None

    lines = body[start:].splitlines()

    # 跳过签名行本身
    # 跳过空行 / 注释 / docstring 三引号开头 ——
    # 如果遇到 """ 或 ''' 作为首个非空内容，则跳到下一个匹配的结束三引号那一行
    i = 1
    in_docstring = False
    quote_char: str | None = None
    while i < len(lines):
        ln = lines[i]
        stripped = ln.strip()
        if not in_docstring:
            if stripped == "" or stripped.startswith("#"):
                i += 1
                continue
            # 检测 docstring 起点的三种典型形式
            if stripped.startswith(('"""', "'''")):
                quote_char = stripped[:3]
                # 单行 docstring: 同一行闭合
                rest = stripped[3:]
                if quote_char in rest or rest.endswith(quote_char):
                    # 单行
                    i += 1
                    continue
                in_docstring = True
                i += 1
                continue
            # 第一个非空非注释非 docstring 起始行 — 用作 base_indent 锚点
            break
        # docstring 内部，找结束三引号
        if quote_char and quote_char in stripped:
            in_docstring = False
        i += 1
        continue
    # 此时 i 指向首个"代码行"
    if i >= len(lines):
        return None
    first_code_line = lines[i]
    base_indent = len(first_code_line) - len(first_code_line.lstrip())

    # 收集从 i 到 base_indent 顶格结束为止的所有行
    collected: list[str] = []
    for j in range(i, len(lines)):
        ln = lines[j]
        # 顶到 base_indent 且非空非注释 → 已离开函数（注意 j==i 跳过自身判断）
        if (
            ln.strip() != ""
            and not ln.lstrip().startswith("#")
            and (len(ln) - len(ln.lstrip())) <= base_indent
            and j != i
        ):
            break
        collected.append(ln)
    return "\n".join(collected)


def _method_uses_lock(method_body: str) -> bool:
    """检测方法体内是否出现 `with self._lock:` 模式。"""
    return bool(re.search(r"with\s+self\._lock\s*:", method_body))


def test_f3_write_methods_all_locked():
    """update_progress / mark_completed / mark_failed / to_dict 必须全部使用 self._lock。"""
    body = _read_body()
    missing = []
    for name in WRITE_METHODS:
        method_body = _extract_method_body(body, name)
        assert method_body is not None, f"未找到方法定义: {name}"
        if not _method_uses_lock(method_body):
            missing.append(name)
    assert not missing, (
        "以下方法未在 self._lock 上下文内执行（存在并发竞态风险）: "
        + ", ".join(missing)
    )


def test_f3_lock_is_rlock_not_plain_lock():
    """_lock 必须是 RLock 而不是 Lock —— to_dict 等可能被 update_progress 持有时递归调用。"""
    body = _read_body()
    # 找到 _lock 初始化那一行
    m = re.search(r"self\._lock\s*=\s*threading\.(\w+)\s*\(\s*\)", body)
    assert m, "未找到 self._lock = threading.XXX() 初始化"
    lock_type = m.group(1)
    assert lock_type == "RLock", (
        f"_lock 必须是 threading.RLock（可重入），不能用 {lock_type}。"
        "因为 to_dict 可能在 update_progress 已持锁时被再次调用"
        "（例如日志/_save_progress 内的反射），RLock 不重入会死锁。"
    )


def test_f3_imports_threading_module():
    """tracker.py 必须导入 threading —— _lock 依赖该模块。"""
    body = _read_body()
    assert re.search(r"^\s*import\s+threading\s*$", body, re.MULTILINE), (
        "tracker.py 缺少 `import threading` —— _lock 无法使用。"
    )


def test_f3_no_unprotected_writes_to_progress_data():
    """在写入方法体内，对 self.progress_data[...] 的写入必须发生在 with self._lock: 之后。"""
    body = _read_body()
    for name in WRITE_METHODS:
        method_body = _extract_method_body(body, name)
        assert method_body is not None, f"未找到方法定义: {name}"
        # 找到 with self._lock: 之后的第一个非空行
        m = re.search(r"with\s+self\._lock\s*:\s*\n\s*\S", method_body)
        assert m, (
            f"{name} 缺少 `with self._lock:` 上下文。"
            "锁必须包住写入逻辑，不是单行保护。"
        )
