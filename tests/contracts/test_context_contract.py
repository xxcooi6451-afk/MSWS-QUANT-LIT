"""IFC-R3 §4：BacktestContext 反 Service Locator 契约。"""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CONTEXT_CANDIDATES = [ROOT / "quant" / "context.py", ROOT / "deploy" / "context.py"]

# 白名单：运行身份 + 不可变配置 + 数据入口（IFC §4）
ALLOWED_FIELDS = {
    "run_id", "strategy_id", "strategy_version", "snapshot_id",
    "universe_id", "universe_version", "trading_calendar", "calendar",
    "calendar_id", "timezone", "simulation_time", "cost_policy",
    "price_limit_policy",
    "execution_policy", "execution_timing", "random_seed", "code_commit",
    "reproducibility", "data", "config_hash", "environment_hash",
    "start_date", "end_date", "run_lineage", "lineage",   # IFC §3.13 RunLineage
}
# 黑名单：出现即 Service Locator 化
FORBIDDEN_FIELDS = {
    "db", "conn", "connection", "factor_engine", "signal_engine",
    "execution_engine", "knowledge_store", "portfolio", "risk_engine",
    "ledger", "performance_engine",
}


def test_context_not_service_locator():
    existing = [p for p in CONTEXT_CANDIDATES if p.exists()]
    if not existing:
        pytest.skip("BacktestContext 未实现（P0-04）；解除后静态校验字段白名单")
    for path in existing:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and "Context" in node.name:
                fields = set()
                for stmt in node.body:
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                        fields.add(stmt.target.id)
                bad = fields & FORBIDDEN_FIELDS
                assert not bad, f"{path.name} 出现 Service Locator 字段: {bad}"
                unknown = fields - ALLOWED_FIELDS
                assert not unknown, f"{path.name} 出现白名单外字段: {unknown}（IFC §4）"
