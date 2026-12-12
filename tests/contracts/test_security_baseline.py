"""A-3 安全基线扫描工具契约测试。

覆盖 tools.security_baseline 的核心行为：
  1. eval/exec/__import__ 触发 PY_EVAL / PY_DYNAMIC_EXEC
  2. innerHTML 赋值触发 JS_INNERHTML
  3. 注释 / docstring 中的代码不应被误报
  4. Set-Cookie 含 HttpOnly 不应被报（csrftoken 豁免）
  5. Set-Cookie 缺 HttpOnly 命中
  6. --json 写入报告 + 退出码语义
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile

TOOL = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "tools", "security_baseline.py",
)
TOOL = os.path.normpath(TOOL)


def _run(args, tmpdir, stdin_text=None):
    """运行工具，cwd=tmpdir，返回 (returncode, stdout)。"""
    proc = subprocess.run(
        [sys.executable, TOOL] + args,
        cwd=tmpdir,
        input=stdin_text,
        capture_output=True,
        text=True,
        encoding="utf-8",      # 显式 utf-8（Windows 避免 GBK decode crash）
        errors="replace",
        timeout=30,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    return proc.returncode, proc.stdout or "", proc.stderr or ""


def _sample_no_http(name="srv.py"):
    """返回一段含 Set-Cookie 但缺 HttpOnly 的 Python 源字符串。"""
    return (
        "def h(resp):\n"
        "    resp.send_header('Set-Cookie',\n"
        f"                     '{name}=abc; Path=/; SameSite=Strict')\n"
    )


def test_clean_source_passes():
    """干净代码不应报违规。"""
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "good.py"), "w", encoding="utf-8") as f:
            f.write("""
import os
def add(a, b):
    return a + b
""")
        rc, out, _ = _run(["."], tmp)
        assert rc == 0
        assert "clean" in out.lower() or "[OK]" in out


def test_eval_detected():
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "bad.py"), "w", encoding="utf-8") as f:
            f.write("result = eval('1+1')\n")
        rc, out, _ = _run(["."], tmp)
        assert rc == 1
        assert "PY_EVAL" in out


def test_docstring_with_eval_call_not_flagged(tmp_path):
    """A docstring containing eval(expr) is text, not a dynamic call."""
    (tmp_path / "doc.py").write_text(
        'def f():\n    """eval(expr) is forbidden here."""\n', encoding="utf-8"
    )
    rc, out, _ = _run([".", "--strict"], tmp_path)
    assert rc == 0, out


def test_compile_method_definition_not_flagged(tmp_path):
    """A method named compile is not the builtin compile() call."""
    (tmp_path / "parser.py").write_text(
        "class Parser:\n"
        "    def compile(self, expression):\n"
        "        return expression\n",
        encoding="utf-8",
    )
    rc, out, _ = _run(["."], tmp_path)
    assert rc == 0, out


def test_binary_open_does_not_require_text_encoding(tmp_path):
    (tmp_path / "binary.py").write_text(
        "with open('cache.bin', 'wb') as handle:\n    handle.write(b'x')\n",
        encoding="utf-8",
    )
    rc, out, _ = _run(["."], tmp_path)
    assert rc == 0, out


def test_text_open_without_encoding_is_flagged(tmp_path):
    (tmp_path / "text.py").write_text(
        "with open('cache.json', 'w') as handle:\n    handle.write('{}')\n",
        encoding="utf-8",
    )
    rc, out, _ = _run([".", "--strict"], tmp_path)
    assert rc == 1
    assert "PY_OPEN_NO_ENCODING" in out


def test_innerhtml_detected():
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "x.js"), "w", encoding="utf-8") as f:
            f.write("document.getElementById('x').innerHTML = userInput;\n")
        rc, out, _ = _run(["."], tmp)
        assert rc == 1
        assert "JS_INNERHTML" in out


def test_re_compile_not_flagged():
    """re.compile / ast.parse 这种 method call 不应被 PY_EVAL 误报。"""
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "ok.py"), "w", encoding="utf-8") as f:
            f.write(r"""
import re
_CODE_RE = re.compile(r'(?<!\d)(\d{6})(?!\d)')
""")
        rc, out, _ = _run(["."], tmp)
        assert rc == 0


def test_comment_not_flagged():
    """注释行里写的 eval 不应触发。"""
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "doc.py"), "w", encoding="utf-8") as f:
            f.write("""
# 千万别用 eval(input()) — 危险
import os
def safe(): return 1
""")
        rc, out, _ = _run(["."], tmp)
        assert rc == 0


def test_docstring_not_flagged():
    """docstring 里写到的 eval 不应触发。"""
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "doc.py"), "w", encoding="utf-8") as f:
            f.write('''
def f():
    """
    警告：eval/exec 是危险函数，绝不可在生产路径使用。
    """
    return 1
''')
        rc, out, _ = _run(["."], tmp)
        assert rc == 0


def test_cookie_no_httponly_flagged():
    """Set-Cookie 缺 HttpOnly 触发告警。"""
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "srv.py"), "w", encoding="utf-8") as f:
            f.write("""
def h(resp):
    resp.send_header('Set-Cookie',
                     'sess=abc; Path=/; SameSite=Strict')
""")
        rc, out, _ = _run(["."], tmp)
        assert rc == 1
        assert "COOKIE_NO_HTTPONLY" in out


def test_cookie_with_httponly_clean():
    """Set-Cookie 含 HttpOnly 应干净。"""
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "srv.py"), "w", encoding="utf-8") as f:
            f.write("""
def h(resp):
    resp.send_header('Set-Cookie',
                     'sess=abc; Path=/; HttpOnly; SameSite=Strict')
""")
        rc, out, _ = _run(["."], tmp)
        assert rc == 0


def test_csrf_cookie_exempt():
    """csrftoken (Double-Submit 模式) 故意非 HttpOnly，豁免。"""
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "srv.py"), "w", encoding="utf-8") as f:
            f.write("""
def csrf(resp):
    resp.send_header('Set-Cookie',
                     'csrftoken=xyz; Path=/; SameSite=Strict')
""")
        rc, out, _ = _run(["."], tmp)
        assert rc == 0


def test_json_report_written():
    """--json 写入 JSON 报告。"""
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "bad.py"), "w", encoding="utf-8") as f:
            f.write("eval('1')\n")
        report_path = os.path.join(tmp, "r.json")
        rc, _, _ = _run([".", "--json", report_path], tmp)
        assert os.path.exists(report_path)
        with open(report_path, encoding="utf-8") as f:
            data = json.load(f)
        assert data["total"] >= 1
        assert any(f["rule"] == "PY_EVAL" for f in data["findings"])


def test_ignore_rule_skips_findings():
    """--ignore RULE 应屏蔽对应规则。"""
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "bad.py"), "w", encoding="utf-8") as f:
            f.write("eval('1')\n")
        rc, out, _ = _run([".", "--ignore", "PY_EVAL"], tmp)
        # 忽略后退出码 = 0
        assert rc == 0
        assert "PY_EVAL" not in out


def test_pickle_loads_flagged():
    """pickle.loads / yaml.load 不安全反序列化应触发。"""
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "p.py"), "w", encoding="utf-8") as f:
            f.write("import pickle\ndata = pickle.loads(b'\\x80')\n")
        rc, out, _ = _run(["."], tmp)
        assert rc == 1
        assert "PY_PICKLE_LOADS" in out


def test_unverified_tls_detected():
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "bad.py"), "w", encoding="utf-8") as f:
            f.write("import ssl\nctx = ssl._create_unverified_context()\n")
        rc, out, _ = _run(["."], tmp)
        assert rc == 1
        assert "PY_UNVERIFIED_TLS" in out


def test_disabled_request_certificate_verification_detected():
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "bad.py"), "w", encoding="utf-8") as f:
            f.write("requests.get(url, verify=False)\n")
        rc, out, _ = _run(["."], tmp)
        assert rc == 1
        assert "PY_UNVERIFIED_TLS" in out

def test_unsafe_template_property_interpolation_detected():
    """`${对象.属性}` 未显式转义时必须被静态规则拦截。"""
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "bad.js"), "w", encoding="utf-8") as f:
            f.write("const html = `<td>${t.in}</td>`;\n")
        rc, out, _ = _run(["."], tmp)
        assert rc == 1
        assert "JS_TEMPLATE_UNSAFE_INTERPOLATION" in out

def test_unsafe_local_identifier_interpolation_detected():
    """`${裸变量}` 未显式转义时也必须被拦截。"""
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "bad.js"), "w", encoding="utf-8") as f:
            f.write("const html = `<td>${userInput}</td>`;\n")
        rc, out, _ = _run(["."], tmp)
        assert rc == 1
        assert "JS_TEMPLATE_UNSAFE_INTERPOLATION" in out

def test_numeric_and_length_interpolations_are_clean():
    """数值、length 和算术插值不需要 HTML 转义。"""
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "good.js"), "w", encoding="utf-8") as f:
            f.write("const a = `<td>${items.length}</td>`; const b = `<td>${depth * 16}</td>`;\n")
        rc, out, _ = _run(["."], tmp)
        assert rc == 0

def test_central_set_html_helper_is_the_only_innerhtml_allowance():
    """唯一 HTML sink 边界内允许 innerHTML；其他位置仍阻断。"""
    with tempfile.TemporaryDirectory() as tmp:
        helper_dir = os.path.join(tmp, "deploy", "frontend", "js")
        os.makedirs(helper_dir, exist_ok=True)
        with open(os.path.join(helper_dir, "utils.js"), "w", encoding="utf-8") as f:
            f.write("function setHTML(el, html) { el.innerHTML = html; }\n")
        rc, out, _ = _run(["."], tmp)
        assert rc == 0

def test_escaped_template_property_interpolation_clean():
    """`${esc(对象.属性)}` 不应被误报。"""
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "good.js"), "w", encoding="utf-8") as f:
            f.write("const html = `<td>${esc(t.in)}</td>`;\n")
        rc, out, _ = _run(["."], tmp)
        assert rc == 0

def test_frontend_set_html_helper_is_exposed():
    """前端必须提供统一的 VibeUtils.setHTML HTML sink。"""
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    utils_path = os.path.join(repo_root, "deploy", "frontend", "js", "utils.js")
    with open(utils_path, encoding="utf-8") as file:
        text = file.read()
    assert re.search(r"function\s+setHTML\s*\(", text)
    assert "window.VibeUtils = { esc, throttle, fmtAmount, inflowCls, setHTML };" in text
