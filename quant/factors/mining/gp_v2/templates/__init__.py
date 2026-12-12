"""GP v2.0 Factor Template Registry

可扩展的因子模板系统，支持：
- FactorTemplate 类：模板定义、参数约束、分类、描述
- TemplateRegistry：注册、查找、版本管理、导入导出
- JSON/YAML 持久化
- 前端配方编辑器数据结构
"""

from .registry import TemplateRegistry, get_default_registry
from .template import FactorTemplate, ParameterSpec, TemplateCategory

__all__ = [
    "FactorTemplate",
    "ParameterSpec",
    "TemplateCategory",
    "TemplateRegistry",
    "get_default_registry",
]
