"""TemplateRegistry：注册、查找、版本管理、导入导出、JSON/YAML 持久化"""""

from __future__ import annotations

import contextlib
import copy
import json
import threading
from collections.abc import Callable
from typing import Any
from datetime import datetime
from pathlib import Path

from .template import FactorTemplate, ParameterSpec, TemplateCategory


class TemplateRegistry:
    """因子模板注册表
    功能：
    - 模板注册、查找、删除、版本管理
    - 按分类、标签、作者索引
    - JSON/YAML 导入导出
    - 线程安全
    - 变更通知/回调
    """

    def __init__(self, storage_path: str | Path | None = None):
        self._templates: dict[str, FactorTemplate] = {}  # name -> template
        self._versions: dict[str, list[FactorTemplate]] = {}  # name -> [versions]
        self._by_category: dict[TemplateCategory, set[str]] = {}
        self._by_tag: dict[str, set[str]] = {}
        self._by_author: dict[str, set[str]] = {}
        self._lock = threading.RLock()
        self._callbacks: list[Callable[..., Any]] = []

        self.storage_path = Path(storage_path) if storage_path else None
        if self.storage_path:
            self.storage_path.mkdir(parents=True, exist_ok=True)

    def register(self, template: FactorTemplate, replace: bool = False) -> bool:
        """注册模板"""
        with self._lock:
            if template.name in self._templates and not replace:
                return False

            # 保存旧版本
            if template.name in self._templates:
                old = self._templates[template.name]
                if template.name not in self._versions:
                    self._versions[template.name] = []
                self._versions[template.name].append(copy.deepcopy(old))

            self._templates[template.name] = template
            self._update_indexes(template)
            self._notify_callbacks("register", template)
            return True

    def unregister(self, name: str) -> bool:
        """注销模板"""
        with self._lock:
            if name not in self._templates:
                return False
            template = self._templates.pop(name)
            self._remove_from_indexes(template)
            self._notify_callbacks("unregister", template)
            return True

    def get(self, name: str) -> FactorTemplate | None:
        """获取模板"""
        with self._lock:
            return self._templates.get(name)

    def get_version(self, name: str, version: str) -> FactorTemplate | None:
        """获取特定版本"""
        with self._lock:
            if name in self._versions:
                for t in self._versions[name]:
                    if t.version == version:
                        return t
            if name in self._templates and self._templates[name].version == version:
                return self._templates[name]
            return None

    def list_all(self) -> list[FactorTemplate]:
        """列出所有模板"""
        with self._lock:
            return list(self._templates.values())

    def list_by_category(self, category: TemplateCategory) -> list[FactorTemplate]:
        """按分类查找"""
        with self._lock:
            names = self._by_category.get(category, set())
            return [self._templates[n] for n in names if n in self._templates]

    def list_by_tag(self, tag: str) -> list[FactorTemplate]:
        """按标签查找"""
        with self._lock:
            names = self._by_tag.get(tag, set())
            return [self._templates[n] for n in names if n in self._templates]

    def list_by_author(self, author: str) -> list[FactorTemplate]:
        """按作者查找"""
        with self._lock:
            names = self._by_author.get(author, set())
            return [self._templates[n] for n in names if n in self._templates]

    def search(self, query: str) -> list[FactorTemplate]:
        """搜索：名称、描述、标签、表达式模糊匹配"""
        with self._lock:
            query = query.lower()
            return [
                template
                for template in self._templates.values()
                if (
                    query in template.name.lower()
                    or query in template.description.lower()
                    or query in template.expression.lower()
                    or any(query in tag.lower() for tag in template.tags)
                )
            ]

    def get_versions(self, name: str) -> list[FactorTemplate]:
        """获取所有版本"""
        with self._lock:
            versions = self._versions.get(name, [])
            current = self._templates.get(name)
            if current:
                versions = [current] + versions
            return versions

    def register_callback(self, callback: Callable[..., Any]) -> None:
        """注册变更回调"""
        with self._lock:
            self._callbacks.append(callback)

    def _notify_callbacks(self, event: str, template: FactorTemplate) -> None:
        for cb in self._callbacks:
            with contextlib.suppress(Exception):
                cb(event, template)

    def _update_indexes(self, template: FactorTemplate) -> None:
        # category
        cat = template.category
        if cat not in self._by_category:
            self._by_category[cat] = set()
        self._by_category[cat].add(template.name)

        # tags
        for tag in template.tags:
            if tag not in self._by_tag:
                self._by_tag[tag] = set()
            self._by_tag[tag].add(template.name)

        # author
        if template.author:
            if template.author not in self._by_author:
                self._by_author[template.author] = set()
            self._by_author[template.author].add(template.name)

    def _remove_from_indexes(self, template: FactorTemplate) -> None:
        cat = template.category
        if cat in self._by_category:
            self._by_category[cat].discard(template.name)
        for tag in template.tags:
            if tag in self._by_tag:
                self._by_tag[tag].discard(template.name)
        if template.author and template.author in self._by_author:
            self._by_author[template.author].discard(template.name)

    # =========================================================================
    # JSON/YAML persistence
    # =========================================================================

    def save_json(self, path: str | Path | None = None) -> None:
        """保存到 JSON"""
        path = Path(path) if path else self.storage_path
        if not path:
            raise ValueError("No storage path specified")

        with self._lock:
            data = {
                "version": "1.0",
                "saved_at": datetime.now().isoformat(),
                "templates": [t.to_dict() for t in self._templates.values()],
                "versions": {
                    name: [v.to_dict() for v in vers]
                    for name, vers in self._versions.items()
                }
            }
        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load_json(self, path: str | Path | None = None) -> None:
        """从 JSON 加载"""
        path = Path(path) if path else self.storage_path
        if not path or not path.exists():
            return

        with path.open(encoding="utf-8") as f:
            data = json.load(f)

        with self._lock:
            self._templates.clear()
            self._versions.clear()
            self._by_category.clear()
            self._by_tag.clear()
            self._by_author.clear()

            for t_data in data.get("templates", []):
                template = FactorTemplate.from_dict(t_data)
                self._templates[template.name] = template
                self._update_indexes(template)

            for name, vers in data.get("versions", {}).items():
                self._versions[name] = [FactorTemplate.from_dict(v) for v in vers]

    def save_yaml(self, path: str | Path | None = None) -> None:
        """保存到 YAML (需要 PyYAML)"""
        try:
            import yaml
        except ImportError as exc:
            raise ImportError("PyYAML required for YAML support: pip install pyyaml") from exc

        path = Path(path) if path else self.storage_path
        if not path:
            raise ValueError("No storage path specified")

        with self._lock:
            data = {
                "version": "1.0",
                "saved_at": datetime.now().isoformat(),
                "templates": [t.to_dict() for t in self._templates.values()],
                "versions": {
                    name: [v.to_dict() for v in vers]
                    for name, vers in self._versions.items()
                }
            }
        with path.open("w", encoding="utf-8") as f:
            yaml.dump(data, f, allow_unicode=True, sort_keys=False)

    def load_yaml(self, path: str | Path | None = None) -> None:
        """从 YAML 加载 (需要 PyYAML)"""
        try:
            import yaml
        except ImportError as exc:
            raise ImportError("PyYAML required for YAML support: pip install pyyaml") from exc

        path = Path(path) if path else self.storage_path
        if not path or not path.exists():
            return

        with path.open(encoding="utf-8") as f:
            data = yaml.safe_load(f)

        with self._lock:
            self._templates.clear()
            self._versions.clear()
            self._by_category.clear()
            self._by_tag.clear()
            self._by_author.clear()

            for t_data in data.get("templates", []):
                template = FactorTemplate.from_dict(t_data)
                self._templates[template.name] = template
                self._update_indexes(template)

            for name, vers in data.get("versions", {}).items():
                self._versions[name] = [FactorTemplate.from_dict(v) for v in vers]

    # =========================================================================
    # Default Templates Initialization
    # =========================================================================

    def load_default_templates(self) -> None:
        """加载内置默认模板"""
        defaults = create_default_templates()
        for t in defaults:
            self.register(t, replace=True)


# =========================================================================
# Default Templates Factory
# =========================================================================

def create_default_templates() -> list[FactorTemplate]:
    """创建内置默认模板库"""
    templates = []

    # 1. Momentum
    templates.append(FactorTemplate(
        name="momentum",
        category=TemplateCategory.MOMENTUM,
        description="价格动量因子：计算过去 n 期的累计收益率",
        expression="close_t / close_{t-n} - 1",
        parameters=[
            ParameterSpec("n", "int", default=20, description="回看窗口",
                         constraints={"min": 1, "max": 252, "step": 1}),
        ],
        tags=["momentum", "price", "trend"],
        examples=[{"n": 20, "expr": "close_t / close_{t-20} - 1"}],
    ))

    # 2. Mean Reversion
    templates.append(FactorTemplate(
        name="mean_reversion",
        category=TemplateCategory.MEAN_REVERSION,
        description="均值回归因子：价格偏离移动平均的标准化程度",
        expression="(close_t - ts_mean(close, n)) / ts_std(close, n)",
        parameters=[
            ParameterSpec("n", "int", default=20, description="窗口长度",
                         constraints={"min": 5, "max": 120, "step": 5}),
        ],
        tags=["mean_reversion", "zscore", "statistical"],
    ))

    # 3. Volatility
    templates.append(FactorTemplate(
        name="volatility",
        category=TemplateCategory.VOLATILITY,
        description="波动率因子：收益率的滚动标准差",
        expression="ts_std(ts_returns(close, 1), n)",
        parameters=[
            ParameterSpec("n", "int", default=20, description="窗口长度",
                         constraints={"min": 5, "max": 120, "step": 5}),
        ],
        tags=["volatility", "risk", "std"],
    ))

    # 4. VP Correlation
    templates.append(FactorTemplate(
        name="vp_corr",
        category=TemplateCategory.VOLUME,
        description="量价相关性因子：收盘价与成交量的滚动相关性",
        expression="ts_corr(close, volume, n)",
        parameters=[
            ParameterSpec("n", "int", default=20, description="窗口长度",
                         constraints={"min": 5, "max": 120, "step": 5}),
        ],
        tags=["volume", "correlation", "vp"],
    ))

    # 5. TS Score (Stochastic-like)
    templates.append(FactorTemplate(
        name="ts_score",
        category=TemplateCategory.TIME_SERIES,
        description="随机指标类因子：价格在过去 n 期区间中的相对位置",
        expression="(close_t - ts_min(close, n)) / (ts_max(close, n) - ts_min(close, n))",
        parameters=[
            ParameterSpec("n", "int", default=20, description="窗口长度",
                         constraints={"min": 5, "max": 120, "step": 5}),
        ],
        tags=["stochastic", "range", "position"],
    ))

    # 6. Reversal
    templates.append(FactorTemplate(
        name="reversal",
        category=TemplateCategory.REVERSAL,
        description="短期反转因子：过去 n 期收益率的负值",
        expression="-ts_returns(close, n)",
        parameters=[
            ParameterSpec("n", "int", default=5, description="回看期数",
                         constraints={"min": 1, "max": 20, "step": 1}),
        ],
        tags=["reversal", "short_term", "contrarian"],
    ))

    # 7. Volume-Weighted Momentum
    templates.append(FactorTemplate(
        name="vw_momentum",
        category=TemplateCategory.MOMENTUM,
        description="成交量加权动量：动量 * 成交量标准化",
        expression="(close_t / close_{t-n} - 1) * cs_zscore(volume, 1)",
        parameters=[
            ParameterSpec("n", "int", default=20, description="动量窗口",
                         constraints={"min": 5, "max": 120, "step": 5}),
        ],
        tags=["momentum", "volume", "weighted"],
    ))

    # 8. Conditional Momentum
    templates.append(FactorTemplate(
        name="cond_momentum",
        category=TemplateCategory.MOMENTUM,
        description="条件动量：成交量放大时的动量信号",
        expression="if(volume > ts_mean(volume, n), close_t / close_{t-n} - 1, 0)",
        parameters=[
            ParameterSpec("n", "int", default=20, description="窗口长度",
                         constraints={"min": 5, "max": 120, "step": 5}),
        ],
        tags=["momentum", "conditional", "volume_filter"],
    ))

    # 9. Trend Strength
    templates.append(FactorTemplate(
        name="trend_strength",
        category=TemplateCategory.TREND,
        description="趋势强度：价格相对移动平均的斜率",
        expression="ts_beta(close, ts_mean(close, n), n)",
        parameters=[
            ParameterSpec("n", "int", default=20, description="窗口长度",
                         constraints={"min": 10, "max": 120, "step": 5}),
        ],
        tags=["trend", "beta", "slope"],
    ))

    # 10. Cross-sectional Rank Momentum
    templates.append(FactorTemplate(
        name="cs_momentum",
        category=TemplateCategory.CROSS_SECTIONAL,
        description="截面动量：横截面动量排名",
        expression="cs_rank(ts_returns(close, n), 1)",
        parameters=[
            ParameterSpec("n", "int", default=20, description="动量窗口",
                         constraints={"min": 5, "max": 120, "step": 5}),
        ],
        tags=["cross_sectional", "momentum", "rank"],
    ))

    return templates


# =========================================================================
# Global Registry Instance
# =========================================================================

_default_registry: TemplateRegistry | None = None


def get_default_registry(storage_path: str | Path | None = None) -> TemplateRegistry:
    """获取全局默认注册表实例"""
    global _default_registry
    if _default_registry is None:
        default_path = Path(storage_path) if storage_path else Path("./templates/factor_templates.json")
        _default_registry = TemplateRegistry(default_path)
        _default_registry.load_default_templates()
        # 尝试从磁盘加载
        # Defensive: the path may be a directory or unreadable; never let that
        # break construction of the default registry.
        try:
            if default_path.is_file():
                _default_registry.load_json(default_path)
        except Exception:
            pass
    return _default_registry
