"""
G7 立法护栏测试。

IFC §6 G7 立法：「内外有别」适用于 engines / stores / policies——
quant/backtest、quant/store、quant/policies.py、quant/integrity.py、
quant/factor、quant/risk 严禁任何形式网络访问；网络只允许出现在
Service 层（quant/services/）与 DataProvider 层（quant/data/）。

本测试做静态扫描：对受约束目录/文件逐行检索网络符号，命中即失败。

扫描器细节：
  - 通过 AST 识别 docstring 所在的行范围，扫描时跳过这些行
    （避免 "akshare" / "tushare" 等出现在说明文字里的合法情况被误杀）
  - docstring 是源码层面的常量字符串，是非可执行区域
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# G7 禁区：决策/存储/策略核心，均不允许出现网络符号
FORBIDDEN_PATHS = [
    ROOT / "quant" / "backtest",
    ROOT / "quant" / "store",
    ROOT / "quant" / "policies.py",
    ROOT / "quant" / "integrity.py",
    ROOT / "quant" / "factor",
    ROOT / "quant" / "risk",
    ROOT / "quant" / "run_service.py",
    ROOT / "quant" / "universe.py",
]

# 网络符号黑名单：标准库联网模块 + 常见数据源 SDK + 本项目已知网关函数
NETWORK_TOKENS = [
    "import requests",
    "requests.get",
    "requests.post",
    "urllib.request",
    "urlopen",
    "socket.",
    "http.client",
    "aiohttp",
    "tencent_klines",
    "akshare",
    "import tushare",
]


def _collect_docstring_lines(tree) -> set:
    """收集所有 docstring 节点的行号范围（用于扫描时跳过）。"""
    import ast
    lines = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef,
                              ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) \
                    and isinstance(first.value.value, str):
                end_ln = getattr(first, "end_lineno", first.lineno) or first.lineno
                for ln in range(first.lineno, end_ln + 1):
                    lines.add(ln)
    return lines


def _scan_file(path: Path) -> list:
    """扫描：仅命中代码（非 docstring）中的网络符号。"""
    import ast
    text = path.read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    docstring_lines = _collect_docstring_lines(tree)
    hits = []
    for token in NETWORK_TOKENS:
        for ln_no, line in enumerate(text.splitlines(), start=1):
            if ln_no in docstring_lines:
                continue
            if token in line:
                hits.append(f"L{ln_no}:{token}")
                break
    return hits


def test_url_parsing_is_not_flagged_as_network_access(tmp_path):
    """urllib.parse 只做本地字符串解析/编码，不属于联网入口。"""
    sample = tmp_path / "url_parsing.py"
    sample.write_text(
        "from urllib.parse import parse_qs, quote, urlparse\n",
        encoding="utf-8",
    )
    assert _scan_file(sample) == []


def test_urllib_request_is_still_flagged_as_network_access(tmp_path):
    """urllib.request 才是 G7 必须阻断的联网入口。"""
    sample = tmp_path / "url_request.py"
    sample.write_text("import urllib.request\n", encoding="utf-8")
    assert _scan_file(sample) == ["L1:urllib.request"]


@pytest.mark.parametrize("target", FORBIDDEN_PATHS, ids=lambda p: p.name)
def test_no_network_access_in_core(target):
    py_files = [target] if target.is_file() else sorted(target.rglob("*.py"))
    if not py_files and not target.exists():
        pytest.skip(f"{target.name} 尚未落地（P1 规划项），存在时本扫描自动生效")
    assert py_files, "禁区路径为空，请检查路径"
    violations = {}
    for f in py_files:
        hits = _scan_file(f)
        if hits:
            violations[str(f.relative_to(ROOT))] = hits
    assert not violations, f"G7 违例：核心模块出现网络访问 -> {violations}"


def test_network_only_in_service_or_provider():
    """反向断言：全 quant 包内，网络符号只允许落在 services/、quant/data/ 或 quant/valuation/。

    说明：
      - quant/data/ 是数据层（provider / registry / factor_providers），
        本就被设计为网络访问入口
      - quant/valuation/ 是估值模块，有自己的 provider (providers.py)
      - services/ 是 Service 层（业务编排可调用数据层）
    """
    allowed_dirs = {"services", "data", "valuation"}
    allowed_files = {"provider.py"}  # 兼容旧约定（其他层级也允许 provider.py）
    offenders = []
    for f in (ROOT / "quant").rglob("*.py"):
        rel = f.relative_to(ROOT)
        rel_parts = set(rel.parts)
        if rel_parts & allowed_dirs or f.name in allowed_files:
            continue
        hits = _scan_file(f)
        if hits:
            offenders.append(f"{rel}: {hits}")
    assert not offenders, f"网络符号越界（应在 services/、quant/data/ 或 quant/valuation/）: {offenders}"


# ── F26：BacktestEngineV2 AST 导入白名单 + 运行时 monkeypatch ───────────────

import ast  # noqa: E402
import socket  # noqa: E402
import urllib.request  # noqa: E402

from quant.context import BacktestContext  # noqa: E402
from quant.engine_v2 import BacktestEngineV2, BacktestResult  # noqa: E402
from quant.lineage import RunLineage  # noqa: E402
from quant.policies import CostPolicy, ExecutionPolicy  # noqa: E402

ENGINE_SRC = ROOT / "quant" / "engine_v2.py"


def test_engine_ast_import_whitelist():
    """F26：引擎模块只允许导入 dataclasses + 本包 context/events/exceptions +
    backtest.slippage。

    W3.3 扩展：slippage 是纯函数（零网络、无副作用），通过
    getattr(cost_policy, '_slippage_config') 单向注入；
    A2 扩展：policies 仅含枚举/目录常量（零网络、无副作用），
    用于未实现时点的显式拒绝；
    引擎核心无网络/IO 依赖（test_no_network_access_in_core 守护）。
    """
    tree = ast.parse(ENGINE_SRC.read_text(encoding="utf-8"))
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
        elif isinstance(node, ast.Import):
            imports.update(a.name for a in node.names)
    assert imports <= {"dataclasses", "context", "events", "exceptions",
                       "backtest.slippage", "policies", "typing"}


PORTFOLIO_ENGINE_SRCS = [
    ROOT / "quant" / "portfolio" / "engine.py",
    ROOT / "quant" / "portfolio" / "engine_types.py",
    ROOT / "quant" / "portfolio" / "engine_config.py",
    ROOT / "quant" / "portfolio" / "engine_execution.py",
    ROOT / "quant" / "portfolio" / "engine_summary.py",
]


def test_portfolio_engine_ast_import_whitelist():
    """F26 扩展（A3/A4/A5/P1）：5 个组合引擎源码文件只允许纯计算依赖。

    允许 dataclasses/typing/exceptions/policies/events、portfolio 的
    risk/target_position/costs、backtest.slippage，以及 engine_* 拆分层。
    其中 costs 是本地成本纯计算模块，不引入网络、数据库或文件 I/O；
    target_position 用于一等 TargetPosition 输入归一。"""
    imports = set()
    for source in PORTFOLIO_ENGINE_SRCS:
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.module == "__future__":
                    continue
                if node.module:
                    imports.add(node.module)
                else:
                    imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
    assert imports <= {"dataclasses", "quant.exceptions", "quant.policies",
                       "quant.events", "risk", "target_position",
                       "backtest.slippage", "typing",
                       "costs",
                       "engine_config", "engine_execution",
                       "engine_summary", "engine_types"}


def _f26_context(bars):
    return BacktestContext(
        run_id="F26", strategy_id="noop", strategy_version="1",
        snapshot_id="SNAP-F26", universe_id="U", universe_version="1",
        calendar_id="CN_A", timezone="Asia/Shanghai",
        start_date=bars[0]["date"], end_date=bars[-1]["date"],
        execution_policy=ExecutionPolicy(), cost_policy=CostPolicy(),
        random_seed=0, simulation_time=bars[0]["date"] + "T15:00:00",
        data={"bars": bars},
        lineage=RunLineage(run_id="F26", created_at=bars[0]["date"] + "T00:00:00"),
    )


def _f26_bars():
    return [
        {"date": "2018-01-02", "open": 10.0, "close": 10.0},
        {"date": "2018-01-03", "open": 10.5, "close": 10.5},
        {"date": "2018-01-04", "open": 11.0, "close": 11.0},
    ]


def test_engine_run_with_network_blocked(monkeypatch):
    """F26 运行时断言：封死 socket/urlopen 后引擎照常完成。"""
    bars = _f26_bars()
    calls = []

    def _boom(*a, **k):
        calls.append((a, k))
        raise AssertionError("引擎尝试网络访问")

    monkeypatch.setattr(socket.socket, "connect", _boom)
    monkeypatch.setattr(socket, "create_connection", _boom)
    monkeypatch.setattr(urllib.request, "urlopen", _boom)

    result = BacktestEngineV2().run(
        context=_f26_context(bars),
        strategy_config={"signals": [1, 0, 0], "cash": 100000})
    assert isinstance(result, BacktestResult)
    assert calls == []


def test_engine_result_is_frozen_and_versioned():
    bars = _f26_bars()
    result = BacktestEngineV2().run(
        context=_f26_context(bars),
        strategy_config={"signals": [1, 0, 0], "cash": 100000})
    assert isinstance(result.nav, tuple) and isinstance(result.trades, tuple)
    assert result.engine_version == BacktestEngineV2.engine_version
    assert result.run_id == "F26"


def test_engine_rejects_bad_strategy_config():
    from quant.exceptions import ConfigurationError
    bars = _f26_bars()
    eng = BacktestEngineV2()
    with pytest.raises(ConfigurationError, match="signals"):
        eng.run(context=_f26_context(bars), strategy_config={})
    with pytest.raises(ConfigurationError, match="不一致"):
        eng.run(context=_f26_context(bars),
                strategy_config={"signals": [1, 0]})
