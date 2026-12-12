"""Factor Template Registry - DSL 模板化系统."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TemplateParameter:
    name: str
    param_type: str
    default: Any
    description: str = ""
    constraints: dict[str, Any] = field(default_factory=dict)
    required: bool = False


@dataclass
class FactorTemplate:
    name: str
    expression: str
    parameters: list[TemplateParameter]
    category: str
    description: str = ""
    version: str = "1.0"
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        result = {}
        for param in self.parameters:
            value = params.get(param.name, param.default)
            if param.required and param.name not in params:
                raise ValueError(f"Template '{self.name}': required parameter '{param.name}' missing")
            if param.param_type == "int":
                value = int(value)
            elif param.param_type == "float":
                value = float(value)
            elif param.param_type == "bool":
                value = bool(value)
            elif param.param_type == "list" and isinstance(value, str):
                value = [v.strip() for v in value.split(",")]
            if "min" in param.constraints and value < param.constraints["min"]:
                raise ValueError(f"Template '{self.name}': parameter '{param.name}' must be >= {param.constraints['min']}")
            if "max" in param.constraints and value > param.constraints["max"]:
                raise ValueError(f"Template '{self.name}': parameter '{param.name}' must be <= {param.constraints['max']}")
            if "choices" in param.constraints and value not in param.constraints["choices"]:
                raise ValueError(f"Template '{self.name}': parameter '{param.name}' must be one of {param.constraints['choices']}")
            result[param.name] = value
        return result

    def instantiate(self, params: dict[str, Any]) -> str:
        validated = self.validate_params(params)
        expr = self.expression
        for key, value in validated.items():
            placeholder = "{" + key + "}"
            expr = expr.replace(placeholder, str(value))
        remaining = re.findall(r'\{([^}]+)\}', expr)
        if remaining:
            raise ValueError(f"Template '{self.name}': unfilled placeholders: {remaining}")
        return expr

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "expression": self.expression,
            "parameters": [asdict(p) for p in self.parameters],
            "category": self.category,
            "description": self.description,
            "version": self.version,
            "tags": self.tags,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FactorTemplate:
        params = [TemplateParameter(**p) for p in data.get("parameters", [])]
        return cls(
            name=data["name"],
            expression=data["expression"],
            parameters=params,
            category=data["category"],
            description=data.get("description", ""),
            version=data.get("version", "1.0"),
            tags=data.get("tags", []),
            metadata=data.get("metadata", {}),
        )


class TemplateRegistry:
    def __init__(self) -> None:
        self._templates: dict[str, FactorTemplate] = {}
        self._categories: dict[str, set[str]] = {}
        self._version_history: dict[str, list[FactorTemplate]] = {}

    def register(self, template: FactorTemplate, overwrite: bool = False) -> None:
        if template.name in self._templates and not overwrite:
            raise ValueError(f"Template '{template.name}' already exists. Use overwrite=True to replace.")
        if template.name in self._templates:
            if template.name not in self._version_history:
                self._version_history[template.name] = []
            self._version_history[template.name].append(self._templates[template.name])
        self._templates[template.name] = template
        if template.category not in self._categories:
            self._categories[template.category] = set()
        self._categories[template.category].add(template.name)

    def unregister(self, name: str) -> bool:
        if name not in self._templates:
            return False
        template = self._templates[name]
        self._categories[template.category].discard(name)
        del self._templates[name]
        return True

    def get(self, name: str) -> FactorTemplate | None:
        return self._templates.get(name)

    def list_templates(self, category: str | None = None) -> list[FactorTemplate]:
        if category:
            names = self._categories.get(category, set())
            return [self._templates[n] for n in names]
        return list(self._templates.values())

    def get_categories(self) -> list[str]:
        return list(self._categories.keys())

    def instantiate(self, template_name: str, params: dict[str, Any]) -> str:
        template = self.get(template_name)
        if not template:
            raise KeyError(f"Template '{template_name}' not found")
        return template.instantiate(params)

    def search(self, query: str) -> list[FactorTemplate]:
        query = query.lower()
        return [
            template
            for template in self._templates.values()
            if (query in template.name.lower() or
                query in template.description.lower() or
                query in template.category.lower() or
                any(query in tag.lower() for tag in template.tags))
        ]

    def export_json(self, path: str | Path) -> None:
        data = {
            "templates": [t.to_dict() for t in self._templates.values()],
            "version": "1.0"
        }
        with Path(path).open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def import_json(self, path: str | Path, overwrite: bool = False) -> int:
        with Path(path).open(encoding="utf-8") as f:
            data = json.load(f)
        count = 0
        for t_data in data.get("templates", []):
            template = FactorTemplate.from_dict(t_data)
            self.register(template, overwrite=overwrite)
            count += 1
        return count

    def get_version_history(self, name: str) -> list[FactorTemplate]:
        return self._version_history.get(name, [])


def create_builtin_templates() -> TemplateRegistry:
    registry = TemplateRegistry()

    registry.register(FactorTemplate(
        name="momentum",
        expression="close / close.shift({n}) - 1",
        parameters=[
            TemplateParameter("n", "int", 20, "回望窗口期", {"min": 1, "max": 252}, required=True),
        ],
        category="momentum",
        description="标准动量因子：n日收益率",
        tags=["momentum", "price", "basic"],
    ))

    registry.register(FactorTemplate(
        name="momentum_log",
        expression="(close / close.shift({n})).log()",
        parameters=[
            TemplateParameter("n", "int", 20, "回望窗口期", {"min": 1, "max": 252}, required=True),
        ],
        category="momentum",
        description="对数动量因子",
        tags=["momentum", "price", "log"],
    ))

    registry.register(FactorTemplate(
        name="roc",
        expression="close.pct_change({n})",
        parameters=[
            TemplateParameter("n", "int", 20, "变化周期", {"min": 1, "max": 252}, required=True),
        ],
        category="momentum",
        description="变化率因子",
        tags=["momentum", "price", "roc"],
    ))

    registry.register(FactorTemplate(
        name="mean_reversion",
        expression="(close - close.rolling({n}).mean()) / close.rolling({n}).std()",
        parameters=[
            TemplateParameter("n", "int", 20, "窗口期", {"min": 5, "max": 120}, required=True),
        ],
        category="mean_reversion",
        description="标准均值回归因子 (Z-Score)",
        tags=["mean_reversion", "stat", "zscore"],
    ))

    registry.register(FactorTemplate(
        name="bollinger_position",
        expression="(close - close.rolling({n}).mean()) / (2 * close.rolling({n}).std())",
        parameters=[
            TemplateParameter("n", "int", 20, "窗口期", {"min": 5, "max": 120}, required=True),
        ],
        category="mean_reversion",
        description="布林带位置因子",
        tags=["mean_reversion", "bollinger", "position"],
    ))

    registry.register(FactorTemplate(
        name="volatility",
        expression="close.pct_change().rolling({n}).std() * (252 ** 0.5)",
        parameters=[
            TemplateParameter("n", "int", 20, "窗口期", {"min": 5, "max": 120}, required=True),
        ],
        category="volatility",
        description="年化历史波动率",
        tags=["volatility", "risk", "annualized"],
    ))

    registry.register(FactorTemplate(
        name="realized_vol",
        expression="(close.pct_change() ** 2).rolling({n}).sum() * (252 / {n})",
        parameters=[
            TemplateParameter("n", "int", 20, "窗口期", {"min": 5, "max": 120}, required=True),
        ],
        category="volatility",
        description="已实现波动率 (RV)",
        tags=["volatility", "realized_vol"],
    ))

    registry.register(FactorTemplate(
        name="vp_corr",
        expression="close.rolling({n}).corr(volume)",
        parameters=[
            TemplateParameter("n", "int", 20, "窗口期", {"min": 5, "max": 120}, required=True),
        ],
        category="volume",
        description="量价滚动相关性",
        tags=["volume", "correlation", "price_volume"],
    ))

    registry.register(FactorTemplate(
        name="volume_momentum",
        expression="volume / volume.shift({n}) - 1",
        parameters=[
            TemplateParameter("n", "int", 20, "窗口期", {"min": 1, "max": 120}, required=True),
        ],
        category="volume",
        description="成交量动量",
        tags=["volume", "momentum"],
    ))

    registry.register(FactorTemplate(
        name="turnover",
        expression="volume / shares_outstanding * 100",
        parameters=[
            TemplateParameter("n", "int", 20, "窗口期 (平滑)", {"min": 1, "max": 60}, required=False),
        ],
        category="volume",
        description="换手率因子",
        tags=["volume", "turnover"],
    ))

    registry.register(FactorTemplate(
        name="trend_score",
        expression="(close - close.rolling({n}).min()) / (close.rolling({n}).max() - close.rolling({n}).min())",
        parameters=[
            TemplateParameter("n", "int", 20, "窗口期", {"min": 5, "max": 120}, required=True),
        ],
        category="trend",
        description="趋势强度评分 (0-1)",
        tags=["trend", "strength", "ts_score"],
    ))

    registry.register(FactorTemplate(
        name="macd",
        expression="close.ewm(span={fast}).mean() - close.ewm(span={slow}).mean()",
        parameters=[
            TemplateParameter("fast", "int", 12, "快线周期", {"min": 3, "max": 50}, required=True),
            TemplateParameter("slow", "int", 26, "慢线周期", {"min": 10, "max": 100}, required=True),
            TemplateParameter("signal", "int", 9, "信号线周期", {"min": 3, "max": 30}, required=False),
        ],
        category="trend",
        description="MACD 指标",
        tags=["trend", "macd", "technical"],
    ))

    registry.register(FactorTemplate(
        name="rsi",
        expression="delta = close.diff(); gain = delta.where(delta > 0, 0).rolling({n}).mean(); loss = -delta.where(delta < 0, 0).rolling({n}).mean(); rs = gain / loss; 100 - (100 / (1 + rs))",
        parameters=[
            TemplateParameter("n", "int", 14, "RSI周期", {"min": 5, "max": 50}, required=True),
        ],
        category="trend",
        description="相对强弱指标 RSI",
        tags=["trend", "rsi", "oscillator"],
    ))

    registry.register(FactorTemplate(
        name="reversal",
        expression="-close.pct_change({n})",
        parameters=[
            TemplateParameter("n", "int", 20, "反转周期", {"min": 1, "max": 60}, required=True),
        ],
        category="reversal",
        description="短期反转因子 (负动量)",
        tags=["reversal", "short_term"],
    ))

    registry.register(FactorTemplate(
        name="reversal_weekly",
        expression="-close.pct_change({n} * 5)",
        parameters=[
            TemplateParameter("n", "int", 4, "周数", {"min": 1, "max": 12}, required=True),
        ],
        category="reversal",
        description="周频反转因子",
        tags=["reversal", "weekly", "medium_term"],
    ))

    registry.register(FactorTemplate(
        name="momentum_reversal_combo",
        expression="(close / close.shift({n_mom}) - 1) * (-close.pct_change({n_rev}))",
        parameters=[
            TemplateParameter("n_mom", "int", 20, "动量窗口", {"min": 5, "max": 120}, required=True),
            TemplateParameter("n_rev", "int", 5, "反转窗口", {"min": 1, "max": 20}, required=True),
        ],
        category="composite",
        description="动量x反转组合因子",
        tags=["composite", "momentum", "reversal"],
    ))

    registry.register(FactorTemplate(
        name="alpha_101_001",
        expression="(-1 * (close - close.rolling({n}).min()) / (close.rolling({n}).max() - close.rolling({n}).min()) * volume)",
        parameters=[
            TemplateParameter("n", "int", 20, "窗口期", {"min": 5, "max": 60}, required=True),
        ],
        category="alpha101",
        description="Alpha101 #001",
        tags=["alpha101", "classic"],
    ))

    return registry


DEFAULT_REGISTRY = create_builtin_templates()


def get_default_registry() -> TemplateRegistry:
    return DEFAULT_REGISTRY


def list_templates(category: str | None = None) -> list[FactorTemplate]:
    return DEFAULT_REGISTRY.list_templates(category)

def get_template(name: str) -> FactorTemplate | None:
    return DEFAULT_REGISTRY.get(name)

def instantiate_template(template_name: str, params: dict[str, Any]) -> str:
    return DEFAULT_REGISTRY.instantiate(template_name, params)

def search_templates(query: str) -> list[FactorTemplate]:
    return DEFAULT_REGISTRY.search(query)
