"""quant/services/__init__.py

M0 服务层：BacktestService 是回测的唯一入口（app_server → Service → run_service）。
后续迁移 engine_v2 替换 core.run_engine 时，路由不变，仅 BacktestService 内部切换。
"""
from .backtest_service import BacktestService

__all__ = ["BacktestService"]
