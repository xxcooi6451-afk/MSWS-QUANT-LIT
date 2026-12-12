"""Factor Template Engine - M1: DSL & Template System."""
from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

import yaml

from quant.factors.mining.dsl.parser import (
    compile_expression,
)
from quant.factors.mining.operators import OperatorSpec

LOGGER = logging.getLogger(__name__)


class TemplateCategory(Enum):
    MOMENTUM = "momentum"
    MEAN_REVERSION = "mean_reversion"
    VOLATILITY = "volatility"
    VOLUME = "volume"
    TECHNICAL = "technical"
    FUNDAMENTAL = "fundamental"
    ALTERNATIVE = "alternative"
    CUSTOM = "custom"

class ParameterType(Enum):
    INT = "int"
    FLOAT = "float"
    STRING = "string"
    BOOL = "bool"
    CHOICE = "choice"
    RANGE = "range"

@dataclass(frozen=True)
class TemplateParameter:
    name: str
    param_type: ParameterType
    default: Any
    description: str = ""
    min_value: int | float | None = None
    max_value: int | float | None = None
    choices: list[Any] | None = None

    def _validate_bounds(self, value: Any) -> Any:
        if self.min_value is not None and value < self.min_value:
            raise ValueError(f"{self.name} must be >= {self.min_value}")
        if self.max_value is not None and value > self.max_value:
            raise ValueError(f"{self.name} must be <= {self.max_value}")
        return value

    def _validate_choice(self, value: Any) -> None:
        if self.choices and value not in self.choices:
            raise ValueError(f"{self.name} must be one of {self.choices}")

    def validate(self, value: Any) -> Any:
        if value is None:
            return self.default
        if self.param_type == ParameterType.INT:
            value = int(value)
            return self._validate_bounds(value)
        if self.param_type == ParameterType.FLOAT:
            value = float(value)
            return self._validate_bounds(value)
        if self.param_type == ParameterType.STRING:
            value = str(value)
            self._validate_choice(value)
            return value
        if self.param_type == ParameterType.BOOL:
            if isinstance(value, str):
                value = value.lower() in ("true", "1", "yes", "on")
            return bool(value)
        if self.param_type == ParameterType.CHOICE:
            self._validate_choice(value)
            return value
        if self.param_type == ParameterType.RANGE:
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError(f"{self.name} must be a [min, max] pair")
            return tuple(value)
        return value

@dataclass
class FactorTemplate:
    """Factor template with parameterized DSL expression."""

    # Identity
    name: str
    version: str = "1.0.0"
    category: TemplateCategory = TemplateCategory.CUSTOM

    # DSL Expression (with {{param}} placeholders)
    expression: str = ""

    # Parameters
    parameters: dict[str, TemplateParameter] = field(default_factory=dict)

    # Metadata
    description: str = ""
    author: str = ""
    tags: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())

    # Validation
    required_features: list[str] = field(default_factory=lambda: ["close"])
    optional_features: list[str] = field(default_factory=lambda: ["volume"])

    # Example/default parameter sets for quick testing
    examples: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self):
        if isinstance(self.category, str):
            self.category = TemplateCategory(self.category)
        # Convert parameter dicts to TemplateParameter objects
        params = {}
        for k, v in self.parameters.items():
            if isinstance(v, dict):
                params[k] = TemplateParameter(**v)
            elif isinstance(v, TemplateParameter):
                params[k] = v
            else:
                raise TypeError(f"Parameter {k} must be dict or TemplateParameter")
        self.parameters = params

    def render(self, params: dict[str, Any]) -> str:
        """Render template with parameter values (Jinja2-style)."""
        validated = self._validate_params(params)

        # Simple template rendering - replace {{param}} with value
        rendered = self.expression
        for name, value in validated.items():
            placeholder = f"{{{{{name}}}}}"
            rendered = rendered.replace(placeholder, str(value))

        return rendered

    def _validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Validate parameters, fill defaults, and return validated dict."""
        validated = {}
        for name, param in self.parameters.items():
            validated[name] = param.validate(params.get(name))

        # Check required parameters
        for name, param in self.parameters.items():
            if name not in params and param.default is None:
                raise ValueError(f"Required parameter '{name}' not provided")

        return validated

    def compile(self, params: dict[str, Any],
                preprocessing: str = "winsorize+standardize") -> OperatorSpec:
        """Compile template to OperatorSpec for mining pipeline."""
        # Preprocessing is applied downstream; retain the public argument for compatibility.
        del preprocessing
        rendered_expr = self.render(params)

        try:
            compiled = compile_expression(rendered_expr)
            need_vol = "volume" in rendered_expr.lower()

            def make_apply(compiled_expr):
                def apply(close, volume=None):
                    data = {"close": close}
                    if volume is not None:
                        data["volume"] = volume
                    return compiled_expr(data)
                return apply

            # Generate name from validated params
            validated = self._validate_params(params)
            name_parts = [str(v) for v in validated.values()]
            return OperatorSpec(
                name=f"{self.name}_{'_'.join(name_parts)}",
                family="template",
                n_range=(1, 1),
                default_n=1,
                need_volume=need_vol,
                panel_apply=make_apply(compiled),
                metadata={
                    "template_name": self.name,
                    "template_version": self.version,
                    "parameters": params,
                    "rendered_expression": rendered_expr,
                }
            )
        except Exception:
            LOGGER.exception("Failed to compile template %s", self.name)
            raise

    def get_default_params(self) -> dict[str, Any]:
        """Get default parameter values."""
        return {name: param.default for name, param in self.parameters.items()}

    def to_dict(self) -> dict[str, Any]:
        """Serialize template to dictionary."""
        return {
            "name": self.name,
            "version": self.version,
            "category": self.category.value,
            "expression": self.expression,
            "parameters": {k: {
                "name": p.name,
                "param_type": p.param_type.value,
                "default": p.default,
                "description": p.description,
                "min_value": p.min_value,
                "max_value": p.max_value,
                "choices": p.choices,
            } for k, p in self.parameters.items()},
            "description": self.description,
            "author": self.author,
            "tags": self.tags,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "required_features": self.required_features,
            "optional_features": self.optional_features,
            "examples": self.examples,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FactorTemplate:
        """Deserialize template from dictionary."""
        params = {}
        for k, v in data.get("parameters", {}).items():
            params[k] = TemplateParameter(
                name=v["name"],
                param_type=ParameterType(v["param_type"]),
                default=v["default"],
                description=v.get("description", ""),
                min_value=v.get("min_value"),
                max_value=v.get("max_value"),
                choices=v.get("choices"),
            )
        return cls(
            name=data["name"],
            version=data.get("version", "1.0.0"),
            category=TemplateCategory(data.get("category", "custom")),
            expression=data["expression"],
            parameters=params,
            description=data.get("description", ""),
            author=data.get("author", ""),
            tags=data.get("tags", []),
            created_at=data.get("created_at", datetime.now().isoformat()),
            updated_at=data.get("updated_at", datetime.now().isoformat()),
            required_features=data.get("required_features", ["close"]),
            optional_features=data.get("optional_features", ["volume"]),
            examples=data.get("examples", []),
        )


# =============================================================================
# Template Registry
# =============================================================================

class TemplateRegistry:
    """Central template registry with hot-reload, versioning, and search."""

    def __init__(self, template_dir: str | Path | None = None):
        self._templates: dict[str, FactorTemplate] = {}
        self._lock = threading.RLock()
        self._watchers: list[Callable] = []
        self._template_dir = Path(template_dir) if template_dir else None
        self._file_mtimes: dict[str, float] = {}

        # Load built-in templates
        self._load_builtin_templates()

        # Load from directory if provided
        if self._template_dir and self._template_dir.exists():
            self.load_from_directory(self._template_dir)

    def _load_builtin_templates(self) -> None:
        """Load built-in factor templates."""
        builtins = [
            FactorTemplate(
                name="momentum",
                version="1.0.0",
                category=TemplateCategory.MOMENTUM,
                expression="ts_returns(close, {{lookback}})",
                parameters={
                    "lookback": TemplateParameter(
                        name="lookback",
                        param_type=ParameterType.INT,
                        default=20,
                        description="Lookback period in days",
                        min_value=5,
                        max_value=252,
                    ),
                },
                description="Price momentum factor (rate of change)",
                tags=["momentum", "trend"],
                examples=[
                    {"lookback": 10},
                    {"lookback": 20},
                    {"lookback": 60},
                ],
            ),
            FactorTemplate(
                name="mean_reversion",
                version="1.0.0",
                category=TemplateCategory.MEAN_REVERSION,
                expression="(close - ts_mean(close, {{window}})) / (ts_std(close, {{window}}) + 1e-9)",
                parameters={
                    "window": TemplateParameter(
                        name="window",
                        param_type=ParameterType.INT,
                        default=20,
                        description="Rolling window for mean/std",
                        min_value=5,
                        max_value=100,
                    ),
                },
                description="Z-score mean reversion factor",
                tags=["mean_reversion", "zscore"],
                examples=[
                    {"window": 10},
                    {"window": 20},
                    {"window": 30},
                ],
            ),
            FactorTemplate(
                name="volatility",
                version="1.0.0",
                category=TemplateCategory.VOLATILITY,
                expression="ts_std(ts_returns(close, 1), {{window}})",
                parameters={
                    "window": TemplateParameter(
                        name="window",
                        param_type=ParameterType.INT,
                        default=20,
                        description="Rolling window for volatility",
                        min_value=5,
                        max_value=100,
                    ),
                },
                description="Realized volatility factor",
                tags=["volatility", "risk"],
                examples=[
                    {"window": 10},
                    {"window": 20},
                    {"window": 60},
                ],
            ),
            FactorTemplate(
                name="volume_price_corr",
                version="1.0.0",
                category=TemplateCategory.VOLUME,
                expression="ts_corr(close, volume, {{window}})",
                parameters={
                    "window": TemplateParameter(
                        name="window",
                        param_type=ParameterType.INT,
                        default=20,
                        description="Rolling correlation window",
                        min_value=10,
                        max_value=100,
                    ),
                },
                description="Volume-price correlation factor",
                tags=["volume", "correlation"],
                examples=[
                    {"window": 20},
                    {"window": 60},
                ],
            ),
            FactorTemplate(
                name="ts_momentum_score",
                version="1.0.0",
                category=TemplateCategory.TECHNICAL,
                expression="ts_rank(ts_returns(close, {{lookback}}), {{rank_window}})",
                parameters={
                    "lookback": TemplateParameter(
                        name="lookback",
                        param_type=ParameterType.INT,
                        default=20,
                        description="Return lookback period",
                        min_value=5,
                        max_value=100,
                    ),
                    "rank_window": TemplateParameter(
                        name="rank_window",
                        param_type=ParameterType.INT,
                        default=60,
                        description="Rank window",
                        min_value=20,
                        max_value=252,
                    ),
                },
                description="Time-series momentum with rank normalization",
                tags=["momentum", "rank"],
                examples=[
                    {"lookback": 20, "rank_window": 60},
                    {"lookback": 60, "rank_window": 120},
                ],
            ),
            FactorTemplate(
                name="rsi_factor",
                version="1.0.0",
                category=TemplateCategory.TECHNICAL,
                expression="ts_mean(if(ts_delta(close, 1) > 0, ts_delta(close, 1), 0), {{window}}) / (ts_mean(if(ts_delta(close, 1) < 0, -ts_delta(close, 1), 0), {{window}}) + 1e-8) * 100",
                parameters={
                    "window": TemplateParameter(
                        name="window",
                        param_type=ParameterType.INT,
                        default=14,
                        description="RSI period",
                        min_value=7,
                        max_value=30,
                    ),
                },
                description="RSI-like factor using DSL conditional",
                tags=["rsi", "technical"],
                examples=[
                    {"window": 14},
                    {"window": 21},
                ],
            ),
        ]

        for tmpl in builtins:
            self.register(tmpl)

    def register(self, template: FactorTemplate) -> None:
        """Register a template."""
        with self._lock:
            key = f"{template.category.value}/{template.name}"
            self._templates[key] = template
            LOGGER.info("Registered template: %s v%s", key, template.version)
            self._notify_watchers("register", template)

    def unregister(self, category: str, name: str) -> bool:
        """Unregister a template."""
        with self._lock:
            key = f"{category}/{name}"
            if key in self._templates:
                del self._templates[key]
                self._notify_watchers("unregister", key)
                return True
            return False

    def get(self, category: str, name: str) -> FactorTemplate | None:
        """Get template by category and name."""
        with self._lock:
            key = f"{category}/{name}"
            return self._templates.get(key)

    def get_by_name(self, name: str) -> FactorTemplate | None:
        """Get template by name (any category)."""
        with self._lock:
            for tmpl in self._templates.values():
                if tmpl.name == name:
                    return tmpl
            return None

    def list_templates(self, category: str | None = None,
                       tags: list[str] | None = None) -> list[FactorTemplate]:
        """List templates with optional filters."""
        with self._lock:
            results = list(self._templates.values())
            if category:
                results = [t for t in results if t.category.value == category]
            if tags:
                results = [t for t in results if any(tag in t.tags for tag in tags)]
            return results

    def search(self, query: str) -> list[FactorTemplate]:
        """Search templates by name, description, or tags."""
        query = query.lower()
        with self._lock:
            return [
                tmpl
                for tmpl in self._templates.values()
                if (
                    query in tmpl.name.lower()
                    or query in tmpl.description.lower()
                    or any(query in tag.lower() for tag in tmpl.tags)
                )
            ]

    def load_from_directory(self, directory: str | Path) -> int:
        """Load templates from YAML/JSON files in directory."""
        directory = Path(directory)
        if not directory.exists():
            LOGGER.warning("Template directory not found: %s", directory)
            return 0

        count = 0
        for ext in (".yaml", ".yml", ".json"):
            for file_path in directory.glob(f"*{ext}"):
                try:
                    if ext == ".json":
                        with file_path.open(encoding="utf-8") as f:
                            data = json.load(f)
                    else:
                        with file_path.open(encoding="utf-8") as f:
                            data = yaml.safe_load(f)

                    # Support both single template and list of templates
                    if isinstance(data, list):
                        for item in data:
                            tmpl = FactorTemplate.from_dict(item)
                            self.register(tmpl)
                            count += 1
                    else:
                        tmpl = FactorTemplate.from_dict(data)
                        self.register(tmpl)
                        count += 1
                except Exception:
                    LOGGER.exception("Failed to load template from %s", file_path)

        LOGGER.info("Loaded %d templates from %s", count, directory)
        return count

    def save_to_file(self, category: str, name: str,
                     filepath: str | Path) -> bool:
        """Save template to YAML/JSON file."""
        tmpl = self.get(category, name)
        if not tmpl:
            return False

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        try:
            if filepath.suffix == ".json":
                with filepath.open("w", encoding="utf-8") as f:
                    json.dump(tmpl.to_dict(), f, ensure_ascii=False, indent=2)
            else:
                with filepath.open("w", encoding="utf-8") as f:
                    yaml.dump(tmpl.to_dict(), f, allow_unicode=True, sort_keys=False)
        except Exception:
            LOGGER.exception("Failed to save template to %s", filepath)
            return False
        else:
            return True

    def watch(self, callback: Callable[[str, Any], None]) -> None:
        """Register a watcher for template changes."""
        self._watchers.append(callback)

    def _notify_watchers(self, event: str, data: Any) -> None:
        for watcher in self._watchers:
            try:
                watcher(event, data)
            except Exception:
                LOGGER.exception("Template watcher error")

    def check_reload(self) -> list[str]:
        """Check for file changes and reload if needed. Returns reloaded templates."""
        if not self._template_dir or not self._template_dir.exists():
            return []

        reloaded = []
        for ext in (".yaml", ".yml", ".json"):
            for file_path in self._template_dir.glob(f"*{ext}"):
                try:
                    mtime = file_path.stat().st_mtime
                    if file_path not in self._file_mtimes or mtime > self._file_mtimes[file_path]:
                        # Reload
                        if ext == ".json":
                            with file_path.open(encoding="utf-8") as f:
                                data = json.load(f)
                        else:
                            with file_path.open(encoding="utf-8") as f:
                                data = yaml.safe_load(f)

                        if isinstance(data, list):
                            for item in data:
                                tmpl = FactorTemplate.from_dict(item)
                                self.register(tmpl)
                                reloaded.append(f"{tmpl.category.value}/{tmpl.name}")
                        else:
                            tmpl = FactorTemplate.from_dict(data)
                            self.register(tmpl)
                            reloaded.append(f"{tmpl.category.value}/{tmpl.name}")

                        self._file_mtimes[file_path] = mtime
                except Exception:
                    LOGGER.exception("Failed to reload template from %s", file_path)

        return reloaded


# =============================================================================
# Template Builder (Fluent API)
# =============================================================================

class TemplateBuilder:
    """Fluent builder for creating factor templates."""

    def __init__(self, name: str):
        self._name = name
        self._version = "1.0.0"
        self._category = TemplateCategory.CUSTOM
        self._expression = ""
        self._parameters = {}
        self._description = ""
        self._author = ""
        self._tags = []
        self._required_features = ["close"]
        self._optional_features = ["volume"]
        self._examples = []

    def version(self, v: str) -> TemplateBuilder:
        self._version = v
        return self

    def category(self, cat: TemplateCategory | str) -> TemplateBuilder:
        if isinstance(cat, str):
            self._category = TemplateCategory(cat)
        else:
            self._category = cat
        return self

    def expression(self, expr: str) -> TemplateBuilder:
        self._expression = expr
        return self

    def param(self, name: str, param_type: ParameterType | str,
              default: Any, description: str = "",
              min_value: int | float | None = None,
              max_value: int | float | None = None,
              choices: list[Any] | None = None) -> TemplateBuilder:
        if isinstance(param_type, str):
            param_type = ParameterType(param_type)
        self._parameters[name] = TemplateParameter(
            name=name,
            param_type=param_type,
            default=default,
            description=description,
            min_value=min_value,
            max_value=max_value,
            choices=choices,
        )
        return self

    def description(self, desc: str) -> TemplateBuilder:
        self._description = desc
        return self

    def author(self, author: str) -> TemplateBuilder:
        self._author = author
        return self

    def tags(self, *tags: str) -> TemplateBuilder:
        self._tags.extend(tags)
        return self

    def required_features(self, *features: str) -> TemplateBuilder:
        self._required_features = list(features)
        return self

    def optional_features(self, *features: str) -> TemplateBuilder:
        self._optional_features = list(features)
        return self

    def example(self, params: dict[str, Any]) -> TemplateBuilder:
        self._examples.append(params)
        return self

    def build(self) -> FactorTemplate:
        return FactorTemplate(
            name=self._name,
            version=self._version,
            category=self._category,
            expression=self._expression,
            parameters=self._parameters,
            description=self._description,
            author=self._author,
            tags=self._tags,
            required_features=self._required_features,
            optional_features=self._optional_features,
            examples=self._examples,
        )

    def register(self, registry: TemplateRegistry | None = None) -> FactorTemplate:
        tmpl = self.build()
        if registry:
            registry.register(tmpl)
        return tmpl


# =============================================================================
# Mining Pipeline Integration
# =============================================================================

def build_template_candidates(
    registry: TemplateRegistry,
    param_grid: dict[str, list[Any]] | None = None,
    category_filter: str | None = None,
    max_per_template: int = 10,
) -> list[OperatorSpec]:
    """Build operator candidates from registered templates with parameter grid search.

    Args:
        registry: Template registry
        param_grid: Optional parameter grid {param_name: [values]} for grid search.
                    If None, uses template examples + defaults.
        category_filter: Filter by template category
        max_per_template: Max candidates per template

    Returns:
        List of OperatorSpec ready for mining pipeline
    """
    candidates = []
    templates = registry.list_templates(category=category_filter)

    for tmpl in templates:
        # Determine parameter combinations to test
        if param_grid:
            # Grid search over provided parameters
            import itertools
            param_names = list(param_grid.keys())
            param_values = [param_grid[n] for n in param_names]
            for combo in itertools.product(*param_values):
                params = dict(zip(param_names, combo, strict=False))
                try:
                    op = tmpl.compile(params)
                    candidates.append(op)
                    if len(candidates) >= max_per_template:
                        break
                except Exception as e:
                    LOGGER.warning("Failed to compile %s with %s: %s", tmpl.name, params, e)
        else:
            # Use examples + default
            test_params = [tmpl.get_default_params()] + tmpl.examples
            seen = set()
            for params in test_params:
                # Create hash of params to deduplicate
                param_hash = tuple(sorted(params.items()))
                if param_hash in seen:
                    continue
                seen.add(param_hash)

                try:
                    op = tmpl.compile(params)
                    candidates.append(op)
                    if len(candidates) >= max_per_template:
                        break
                except Exception as e:
                    LOGGER.warning("Failed to compile %s with %s: %s", tmpl.name, params, e)

    return candidates


# =============================================================================
# Global Registry Instance
# =============================================================================

_default_registry: TemplateRegistry | None = None


def get_default_registry(template_dir: str | Path | None = None) -> TemplateRegistry:
    """Get or create the default template registry."""
    global _default_registry
    if _default_registry is None:
        _default_registry = TemplateRegistry(template_dir)
    return _default_registry


def reset_default_registry() -> None:
    """Reset the default registry (useful for testing)."""
    global _default_registry
    _default_registry = None


# =============================================================================
# Exports
# =============================================================================

__all__ = [
    # Types
    "TemplateCategory",
    "ParameterType",
    "TemplateParameter",
    "FactorTemplate",
    "TemplateRegistry",
    "TemplateBuilder",
    # Functions
    "build_template_candidates",
    "get_default_registry",
    "reset_default_registry",
]
