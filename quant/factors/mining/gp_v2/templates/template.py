"""FactorTemplate 类：模板定义、参数约束、分类、描述"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TemplateCategory(Enum):
    """Template category enumeration."""
    MOMENTUM = "momentum"
    MEAN_REVERSION = "mean_reversion"
    VOLATILITY = "volatility"
    VOLUME = "volume"
    REVERSAL = "reversal"
    TREND = "trend"
    CROSS_SECTIONAL = "cross_sectional"
    TIME_SERIES = "time_series"
    MACHINE_LEARNING = "ml"
    CUSTOM = "custom"

@dataclass
class ParameterSpec:
    """参数规格定义。

    约束示例：
        int/float: {"min": 1, "max": 252, "step": 1, "log": False}
        categorical: {"choices": ["a", "b", "c"]}
        bool: {}
    """
    name: str
    param_type: str  # "int", "float", "categorical", "bool"
    default: Any = None
    description: str = ""
    constraints: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "param_type": self.param_type,
            "default": self.default,
            "description": self.description,
            "constraints": self.constraints,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParameterSpec:
        return cls(
            name=data["name"],
            param_type=data["param_type"],
            default=data.get("default"),
            description=data.get("description", ""),
            constraints=data.get("constraints", {}),
        )

    def validate(self, value: Any) -> bool:
        """验证参数值是否符合约束"""
        if self.param_type == "int":
            if not isinstance(value, int):
                try:
                    value = int(value)
                except (ValueError, TypeError):
                    return False
            if "min" in self.constraints and value < self.constraints["min"]:
                return False
            if "max" in self.constraints and value > self.constraints["max"]:
                return False
            return not (
                "step" in self.constraints
                and self.constraints["step"] > 0
                and (value - self.constraints.get("min", 0)) % self.constraints["step"] != 0
            )
        if self.param_type == "float":
            try:
                value = float(value)
            except (ValueError, TypeError):
                return False
            if "min" in self.constraints and value < self.constraints["min"]:
                return False
            return not ("max" in self.constraints and value > self.constraints["max"])
        if self.param_type == "categorical":
            choices = self.constraints.get("choices", [])
            return value in choices
        if self.param_type == "bool":
            return isinstance(value, bool)
        return True


@dataclass
class FactorTemplate:
    """因子模板定义

    包含：
    - 基本信息：名称、分类、描述、版本
    - 参数规格：ParameterSpec 列表
    - 表达式模板：DSL 表达式字符串，含 {param} 占位符
    - 标签、示例、作者等元数据
    """
    name: str
    category: TemplateCategory
    description: str = ""
    version: str = "1.0.0"
    expression: str = ""  # 含 {param} 占位符的 DSL 表达式
    parameters: list[ParameterSpec] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    examples: list[dict[str, Any]] = field(default_factory=list)
    author: str = ""
    created_at: str = ""
    updated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.category, str):
            self.category = TemplateCategory(self.category)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category.value,
            "description": self.description,
            "version": self.version,
            "expression": self.expression,
            "parameters": [p.to_dict() for p in self.parameters],
            "tags": self.tags,
            "examples": self.examples,
            "author": self.author,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FactorTemplate:
        return cls(
            name=data["name"],
            category=TemplateCategory(data["category"]),
            description=data.get("description", ""),
            version=data.get("version", "1.0.0"),
            expression=data.get("expression", ""),
            parameters=[ParameterSpec.from_dict(p) for p in data.get("parameters", [])],
            tags=data.get("tags", []),
            examples=data.get("examples", []),
            author=data.get("author", ""),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )

    def get_param_names(self) -> list[str]:
        return [p.name for p in self.parameters]

    def get_default_params(self) -> dict[str, Any]:
        return {p.name: p.default for p in self.parameters}

    def validate_params(self, params: dict[str, Any]) -> dict[str, str]:
        """验证参数，返回错误信息字典"""
        errors = {}
        for param in self.parameters:
            if param.name not in params:
                if param.default is None and "required" not in param.constraints:
                    errors[param.name] = f"Missing required parameter: {param.name}"
                continue
            if not param.validate(params[param.name]):
                errors[param.name] = f"Invalid value for {param.name}: {params[param.name]}"
        return errors

    def instantiate(self, params: dict[str, Any]) -> str:
        """实例化模板，替换占位符生成完整表达式"""
        errors = self.validate_params(params)
        if errors:
            raise ValueError(f"Parameter validation failed: {errors}")

        expr = self.expression
        for param in self.parameters:
            value = params.get(param.name, param.default)
            if value is not None:
                placeholder = f"{{{param.name}}}"
                if placeholder in expr:
                    if isinstance(value, str):
                        expr = expr.replace(placeholder, f"""{value}""")
                    else:
                        expr = expr.replace(placeholder, str(value))
        return expr

    def clone(self, **overrides: Any) -> FactorTemplate:
        """克隆模板并应用覆盖"""
        data = self.to_dict()
        data.update(overrides)
        return FactorTemplate.from_dict(data)
