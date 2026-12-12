"""GP v2.0 启发式种子生成

模板 40% + Alpha101/158 30% + 技术指标 20% + 随机 10%
"""

import random
from dataclasses import dataclass
from typing import Any, Optional, TYPE_CHECKING
from typing import Tuple, List, Union

import numpy as np
import numpy.typing as npt
import pandas as pd


def _coerce(token: Any) -> Any:
    """Convert a Lisp leaf token to int/float when possible, else keep str."""
    if not isinstance(token, str):
        return token
    try:
        if '.' in token or 'e' in token.lower():
            return float(token)
        return int(token)
    except (TypeError, ValueError):
        return token

@dataclass
class SeedingConfig:
    """种子生成配置"""
    template_ratio: float = 0.4
    alpha_ratio: float = 0.3
    technical_ratio: float = 0.2
    random_ratio: float = 0.1
    max_depth: int = 5
    min_depth: int = 2

    def __post_init__(self) -> None:
        total = self.template_ratio + self.alpha_ratio + self.technical_ratio + self.random_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"比例之和必须为 1.0, 得到 {total}")

class ExpressionTree:
    """表达式树基类"""

    def __init__(self, op: Optional[str] = None, children: Optional[list['ExpressionTree']] = None, value: Any = None) -> None:
        self.op = op
        self.children = children or []
        self.value = value

        # 如果是叶子节点且没有op，使用value作为op
        if self.op is None and self.value is not None:
            self.op = str(self.value)

    def get_size(self) -> int:
        return 1 + sum(c.get_size() for c in self.children)

    def get_depth(self) -> int:
        if not self.children:
            return 1
        return 1 + max(c.get_depth() for c in self.children)

    def __str__(self) -> str:
        if self.value is not None:
            return str(self.value)
        if not self.children:
            return self.op or ""
        child_strs = [str(c) for c in self.children]
        return f"({self.op} {' '.join(child_strs)})"

    @staticmethod
    def from_lisp(expr: str) -> 'ExpressionTree':
        """Rebuild an ExpressionTree from a Lisp string like '(neg close)'."""
        tokens: list[str] = []
        buf: list[str] = []
        for ch in expr:
            if ch in '()':
                if buf:
                    tokens.append(''.join(buf))
                    buf = []
                tokens.append(ch)
            elif ch.isspace():
                if buf:
                    tokens.append(''.join(buf))
                    buf = []
                else:
                    buf.append(ch)
        if buf:
            tokens.append(''.join(buf))

        pos = [0]

        def _parse() -> 'ExpressionTree':
            tok = tokens[pos[0]]
            if tok == '(':
                pos[0] += 1
                items: list['ExpressionTree | str'] = []
                while pos[0] < len(tokens) and tokens[pos[0]] != ')':
                    items.append(_parse())
                    pos[0] += 1  # consume ')'
                if not items:
                    return ExpressionTree(value=0.0)
                op = items[0]
                children = items[1:]
                # Fold leaf tokens into value nodes
                norm_children: list['ExpressionTree'] = []
                for c in children:
                    if isinstance(c, str):
                        norm_children.append(
                            ExpressionTree(value=_coerce(c)))
                    else:
                        norm_children.append(c)
                return ExpressionTree(op=str(op), children=norm_children)
            pos[0] += 1
            return ExpressionTree(value=_coerce(tok))

        tree = _parse()
        if isinstance(tree, str):
            return ExpressionTree(value=_coerce(tree))
        return tree

    def evaluate(self, data: dict[str, npt.NDArray[np.float64]]) -> npt.NDArray[np.float64]:
        """评估表达式树"""
        if self.value is not None:
            if isinstance(self.value, str) and self.value in data:
                return data[self.value]
            template = next(iter(data.values()))
            if isinstance(template, pd.DataFrame):
                # numpy.full_like strips the DataFrame axes.  Keeping them is
                # essential when a constant passes through a rolling operator.
                value = 0.0 if isinstance(self.value, str) else self.value
                return pd.DataFrame(
                    value, index=template.index, columns=template.columns,
                    dtype=float,
                )
            # Handle case where value is a string constant
            if isinstance(self.value, str):
                return np.zeros_like(template)
            return np.full_like(template, self.value)

        child_vals: list[npt.NDArray[np.float64]] = [c.evaluate(data) for c in self.children]

        # 一元运算符
        if self.op in ['neg', 'abs', 'log', 'sqrt', 'exp', 'sin', 'cos', 'tan']:
            return self._unary_op(self.op, child_vals[0])
        # 二元运算符
        if self.op in ['add', 'sub', 'mul', 'div', 'pow', 'max', 'min']:
            return self._binary_op(self.op, child_vals[0], child_vals[1])
        # 三元运算符
        if self.op in ['if', 'where']:
            condition, left, right = child_vals
            if isinstance(left, pd.DataFrame):
                return left.where(condition > 0, right)
            return np.where(condition > 0, left, right)
        # 滚动运算符
        if self.op is not None and self.op.startswith('ts_'):
            if child_vals:
                return self._rolling_op(self.op, child_vals[0])
            return np.zeros_like(list(data.values())[0])
        # 截面运算符
        if self.op is not None and self.op.startswith('cs_'):
            return self._cross_section_op(self.op, child_vals[0])
        return child_vals[0] if child_vals else np.array([0.0])

    def _unary_op(self, op: str, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        if isinstance(x, pd.DataFrame):
            if op == 'log':
                return np.log(x.where(x > 0))
            if op == 'sqrt':
                return np.sqrt(x.where(x >= 0))
        elif op == 'log':
            return np.log(np.where(x > 0, x, np.nan))
        elif op == 'sqrt':
            return np.sqrt(np.where(x >= 0, x, np.nan))
        ops = {
            'neg': lambda x: -x,
            'abs': np.abs,
            'exp': lambda x: np.exp(np.clip(x, -10, 10)),
            'sin': np.sin,
            'cos': np.cos,
            'tan': np.tan,
        }
        return ops.get(op, lambda x: x)(x)

    def _binary_op(self, op: str, x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        if op == 'div':
            if isinstance(x, pd.DataFrame):
                from quant.factors_zoo.base import safe_div

                return safe_div(x, y)
            with np.errstate(divide='ignore', invalid='ignore'):
                result = x / (y + 1e-12 * np.sign(y))
            return np.where(np.isfinite(result), result, np.nan)
        ops = {
            'add': lambda x, y: x + y,
            'sub': lambda x, y: x - y,
            'mul': lambda x, y: x * y,
            'pow': lambda x, y: np.power(np.abs(x), np.abs(y) + 1e-8),
            'max': np.maximum,
            'min': np.minimum,
        }
        return ops.get(op, lambda x, y: x)(x, y)

    def _rolling_op(self, op: str, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        # Parse window from op name (e.g., 'ts_mean_20' -> 20)
        parts = op.split('_')
        if len(parts) >= 3 and parts[-1].isdigit():
            window = int(parts[-1])
            base_op = '_'.join(parts[:-1])
        else:
            window = 10  # default window
            base_op = op

        if isinstance(x, pd.DataFrame):
            if base_op == 'ts_delay':
                return x.shift(window)
            if base_op == 'ts_delta':
                return x.diff(window)
            rolling = x.rolling(window)
            ops = {
                'ts_mean': rolling.mean,
                'ts_std': rolling.std,
                'ts_max': rolling.max,
                'ts_min': rolling.min,
                'ts_sum': rolling.sum,
                'ts_rank': lambda: rolling.rank(pct=True),
            }
            return ops[base_op]() if base_op in ops else x

        series = pd.Series(x)
        if base_op == 'ts_delay':
            return series.shift(window).values
        if base_op == 'ts_delta':
            return series.diff(window).values
        rolling = series.rolling(window)
        ops = {
            'ts_mean': rolling.mean,
            'ts_std': rolling.std,
            'ts_max': rolling.max,
            'ts_min': rolling.min,
            'ts_sum': rolling.sum,
            'ts_rank': lambda: rolling.rank(pct=True),
        }
        return ops[base_op]().values if base_op in ops else x

    def _cross_section_op(self, op: str, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        if isinstance(x, pd.DataFrame):
            if op == 'cs_rank':
                return x.rank(axis=1)
            if op == 'cs_zscore':
                std = x.std(axis=1, ddof=1).replace(0, np.nan)
                return x.sub(x.mean(axis=1), axis=0).div(std, axis=0)
            stats = {
                'cs_mean': x.mean,
                'cs_std': x.std,
                'cs_max': x.max,
                'cs_min': x.min,
            }
            if op not in stats:
                return x
            stat = stats[op](axis=1).to_numpy()
            return pd.DataFrame(
                np.broadcast_to(stat[:, None], x.shape),
                index=x.index,
                columns=x.columns,
            )

        ops = {
            'cs_rank': lambda x: pd.Series(x).rank().values,
            'cs_zscore': lambda x: (x - np.nanmean(x)) / np.where(
                np.nanstd(x, ddof=1) > 0, np.nanstd(x, ddof=1), np.nan,
            ),
            'cs_mean': lambda x: np.full_like(x, np.nanmean(x)),
            'cs_std': lambda x: np.full_like(x, np.nanstd(x)),
            'cs_max': lambda x: np.full_like(x, np.nanmax(x)),
            'cs_min': lambda x: np.full_like(x, np.nanmin(x)),
        }
        return ops.get(op, lambda x: x)(x)

class TemplateLibrary:
    """因子模板库"""

    TEMPLATES = [
        # 动量类模板
        ('ts_rank', ['close'], {'window': 20}),
        ('ts_zscore', ['close'], {'window': 20}),
        ('ts_return', ['close'], {'window': 5}),
        ('ts_return', ['close'], {'window': 10}),
        ('ts_return', ['close'], {'window': 20}),
        # 反转类模板
        ('ts_mean', ['close'], {'window': 20}),
        ('ts_rank', ['volume'], {'window': 20}),
        # 成交量类模板
        ('ts_mean', ['volume'], {'window': 20}),
        ('ts_std', ['volume'], {'window': 20}),
        ('cs_rank', ['volume'], {}),
        # 波动率模板
        ('ts_std', ['close'], {'window': 10}),
        ('ts_std', ['close'], {'window': 30}),
        # 相关性模板
        ('ts_mean', ['close'], {'window': 10}),
        ('ts_mean', ['close'], {'window': 30}),
        # 组合模板
        ('add', ['ts_rank_close_20', 'ts_rank_volume_20'], {}),
        ('sub', ['ts_rank_close_20', 'ts_rank_volume_20'], {}),
        ('mul', ['ts_zscore_close_20', 'ts_rank_volume_20'], {}),
    ]

    @classmethod
    def get_template(cls, idx: int) -> Tuple[str, List[str], dict[str, Any]]:
        return cls.TEMPLATES[idx % len(cls.TEMPLATES)]

    @classmethod
    def get_random_template(cls) -> Tuple[str, List[str], dict[str, Any]]:
        return random.choice(cls.TEMPLATES)

    @classmethod
    def build_tree(cls, template: Tuple[str, List[str], dict[str, Any]]) -> ExpressionTree:
        op, features, params = template
        if op in ['ts_rank', 'ts_zscore', 'ts_return', 'ts_mean', 'ts_std', 'ts_max', 'ts_min', 'ts_sum', 'ts_delay', 'ts_delta']:
            window = params.get('window', 20)
            if len(features) == 1:
                return ExpressionTree(f'{op}_{window}', [ExpressionTree(value=features[0])])
            children = [ExpressionTree(value=f) for f in features]
            return ExpressionTree(f'{op}_{window}', children)
        if op in ['cs_rank', 'cs_zscore', 'cs_mean', 'cs_std', 'cs_max', 'cs_min']:
            if len(features) == 1:
                return ExpressionTree(op, [ExpressionTree(value=features[0])])
            children = [ExpressionTree(value=f) for f in features]
            return ExpressionTree(op, children)
        if op in ['add', 'sub', 'mul', 'div']:
            children = [ExpressionTree(value=f) for f in features]
            return ExpressionTree(op, children)
        return ExpressionTree(value=features[0] if features else 'close')

class AlphaLibrary:
    """Alpha101/158 因子库"""

    # Alpha101 经典因子子集
    ALPHA101_SUBSET = [
        # Alpha#1: (close - open) / (high - low)
        ('div', ['sub', 'close', 'open'], ['sub', 'high', 'low']),
        # Alpha#2: (-1 * correlation(close, volume, 10))
        ('neg', ['ts_mean', 'close', 10]),
        # Alpha#3: (-1 * correlation(close, volume, 10))
        ('ts_mean', 'close', 10),
        # Alpha#4: (-1 * rank(correlation(close, volume, 10)))
        ('neg', ['ts_rank', ['ts_mean', 'close', 10]]),
        # Alpha#5: (rank(ts_corr(close, volume, 10)))
        ('ts_rank', ['ts_mean', 'close', 10]),
        # Alpha#6: (-1 * correlation(open, volume, 10))
        ('neg', ['ts_mean', 'open', 10]),
        # Alpha#7: (rank(correlation(open, volume, 10)))
        ('ts_rank', ['ts_mean', 'open', 10]),
        # Alpha#8: (-1 * rank((close - open)))
        ('neg', ['cs_rank', ['sub', 'close', 'open']]),
        # Alpha#9: (rank(ts_corr(close, volume, 10)))
        ('ts_rank', ['ts_mean', 'close', 10]),
        # Alpha#10: rank((close - open))
        ('cs_rank', ['sub', 'close', 'open']),
        # Alpha#11: (rank(ts_mean(volume, 20)))
        ('ts_rank', ['ts_mean', 'volume', 20]),
        # Alpha#12: (rank(ts_std(close, 20)))
        ('ts_rank', ['ts_std', 'close', 20]),
        # Alpha#13: (rank(ts_corr(close, volume, 10)))
        ('ts_rank', ['ts_mean', 'close', 10]),
        # Alpha#14: (rank(ts_delta(close, 10)))
        ('ts_rank', ['ts_delta', 'close', 10]),
        # Alpha#15: (rank(ts_mean(close, 10)))
        ('ts_rank', ['ts_mean', 'close', 10]),
    ]

    @classmethod
    def get_alpha(cls, idx: int) -> Tuple[Any, ...]:
        return cls.ALPHA101_SUBSET[idx % len(cls.ALPHA101_SUBSET)]

    @classmethod
    def get_random_alpha(cls) -> Tuple[Any, ...]:
        return random.choice(cls.ALPHA101_SUBSET)

    @classmethod
    def build_tree(cls, alpha: Tuple[Any, ...]) -> ExpressionTree:
        def build(node: Any) -> ExpressionTree:
            if isinstance(node, str):
                return ExpressionTree(value=node)
            if isinstance(node, (int, float)):
                return ExpressionTree(value=node)
            if isinstance(node, tuple):
                op = node[0]
                # Handle rolling ops with window: ('ts_mean', 'close', 10) -> 'ts_mean_10' with child 'close'
                if op in ['ts_mean', 'ts_std', 'ts_max', 'ts_min', 'ts_sum', 'ts_rank', 'ts_zscore', 'ts_return', 'ts_delay', 'ts_delta']:
                    if len(node) >= 3:
                        feature = node[1]
                        window = node[2]
                        return ExpressionTree(f'{op}_{window}', [ExpressionTree(value=feature)])
                # Handle binary ops
                if op in ['add', 'sub', 'mul', 'div', 'pow', 'max', 'min']:
                    children = [build(n) for n in node[1:]]
                    return ExpressionTree(op, children)
                # Handle unary ops
                if op in ['neg', 'abs', 'log', 'sqrt', 'exp', 'sin', 'cos', 'tan', 'cs_rank', 'cs_zscore']:
                    children = [build(n) for n in node[1:]]
                    return ExpressionTree(op, children)
                # Default: treat as op with children
                children = [build(n) for n in node[1:]]
                return ExpressionTree(op, children)
            if isinstance(node, list):
                # Convert list to tuple and recurse
                return build(tuple(node))
            return ExpressionTree(value=str(node))
        return build(alpha)

class TechnicalIndicatorLibrary:
    """技术指标库"""

    INDICATORS = [
        # 移动平均
        ('ts_mean', 'close', 5),
        ('ts_mean', 'close', 10),
        ('ts_mean', 'close', 20),
        ('ts_mean', 'close', 60),
        # 指数移动平均
        ('ts_ema', 'close', 12),
        ('ts_ema', 'close', 26),
        # RSI
        ('ts_rsi', 'close', 14),
        # MACD
        ('ts_macd', 'close', 12, 26, 9),
        # 布林带
        ('ts_bb_upper', 'close', 20),
        ('ts_bb_lower', 'close', 20),
        # KDJ
        ('ts_kdj_k', 'high', 'low', 'close', 9),
        ('ts_kdj_d', 'high', 'low', 'close', 9),
        # ATR
        ('ts_atr', 'high', 'low', 'close', 14),
        # OBV
        ('ts_obv', 'close', 'volume'),
        # 动量
        ('ts_momentum', 'close', 10),
        ('ts_momentum', 'close', 20),
        # 威廉指标
        ('ts_williams_r', 'high', 'low', 'close', 14),
        # CCI
        ('ts_cci', 'high', 'low', 'close', 20),
    ]

    @classmethod
    def get_indicator(cls, idx: int) -> Tuple[Any, ...]:
        return cls.INDICATORS[idx % len(cls.INDICATORS)]

    @classmethod
    def get_random_indicator(cls) -> Tuple[Any, ...]:
        return random.choice(cls.INDICATORS)

    @classmethod
    def build_tree(cls, indicator: Tuple[Any, ...]) -> ExpressionTree:
        op = indicator[0]
        if op in ['ts_mean', 'ts_ema', 'ts_rsi', 'ts_momentum']:
            feature, window = indicator[1], indicator[2]
            return ExpressionTree(f'{op}_{window}', [ExpressionTree(value=feature)])
        if op == 'ts_macd':
            feature, fast, slow, signal = indicator[1], indicator[2], indicator[3], indicator[4]
            return ExpressionTree(f'{op}_{fast}_{slow}_{signal}', [ExpressionTree(value=feature)])
        if op in ['ts_bb_upper', 'ts_bb_lower']:
            feature, window = indicator[1], indicator[2]
            return ExpressionTree(f'{op}_{window}', [ExpressionTree(value=feature)])
        if op in ['ts_kdj_k', 'ts_kdj_d'] or op == 'ts_atr':
            high, low, close, window = indicator[1], indicator[2], indicator[3], indicator[4]
            children = [ExpressionTree(value=f) for f in [high, low, close]]
            return ExpressionTree(f'{op}_{window}', children)
        if op == 'ts_obv':
            close, volume = indicator[1], indicator[2]
            children = [ExpressionTree(value=f) for f in [close, volume]]
            return ExpressionTree(op, children)
        if op in ['ts_williams_r', 'ts_cci']:
            high, low, close, window = indicator[1], indicator[2], indicator[3], indicator[4]
            children = [ExpressionTree(value=f) for f in [high, low, close]]
            return ExpressionTree(f'{op}_{window}', children)
        return ExpressionTree(value='close')

class RandomTreeGenerator:
    """随机树生成器"""

    UNARY_OPS = ['neg', 'abs', 'log', 'sqrt', 'exp', 'sin', 'cos', 'tan', 'cs_rank', 'cs_zscore']
    BINARY_OPS = ['add', 'sub', 'mul', 'div', 'pow', 'max', 'min']
    ROLLING_OPS = ['ts_mean', 'ts_std', 'ts_max', 'ts_min', 'ts_sum', 'ts_rank', 'ts_delay', 'ts_delta']
    FEATURES: list[str] = ['open', 'high', 'low', 'close', 'volume', 'vwap', 'turnover']
    CONSTANTS: list[str] = ['1', '2', '3', '5', '10', '20', '30', '60', '0.5', '1.5', '2.0']

    @classmethod
    def generate(cls, max_depth: int = 5, min_depth: int = 2) -> ExpressionTree:
        """生成随机表达式树"""
        def build(depth: int) -> ExpressionTree:
            if depth >= max_depth:
                return ExpressionTree(value=random.choice(cls.FEATURES + cls.CONSTANTS))

            if depth < min_depth:
                # 必须继续生长
                op_type = random.choice(['unary', 'binary', 'rolling'])
            else:
                op_type = random.choice(['unary', 'binary', 'rolling', 'leaf'])

            if op_type == 'leaf':
                return ExpressionTree(value=random.choice(cls.FEATURES + cls.CONSTANTS))
            if op_type == 'unary':
                op = random.choice(cls.UNARY_OPS)
                child = build(depth + 1)
                return ExpressionTree(op, [child])
            if op_type == 'binary':
                op = random.choice(cls.BINARY_OPS)
                left = build(depth + 1)
                right = build(depth + 1)
                return ExpressionTree(op, [left, right])
            # rolling
            op = random.choice(cls.ROLLING_OPS)
            window = random.choice([5, 10, 20, 30, 60])
            child = build(depth + 1)
            return ExpressionTree(f'{op}_{window}', [child])

        return build(0)

class HeuristicSeeder:
    """启发式种子生成器"""

    def __init__(self, config: SeedingConfig | None = None,
                 seed_expressions: list[str] | None = None):
        self.config = config or SeedingConfig()
        self.template_lib = TemplateLibrary()
        self.alpha_lib = AlphaLibrary()
        self.tech_lib = TechnicalIndicatorLibrary()
        self.random_gen = RandomTreeGenerator()
        # Optional caller-supplied seeds (Lisp strings), e.g. translated
        # registry templates. They take the place of the first N individuals
        # so the population size is preserved.
        self.seed_expressions = list(seed_expressions or [])

    def generate_population(self, population_size: int) -> list[ExpressionTree]:
        """生成初始种群"""
        population = []

        # 计算各类别数量
        n_template = int(population_size * self.config.template_ratio)
        n_alpha = int(population_size * self.config.alpha_ratio)
        n_tech = int(population_size * self.config.technical_ratio)
        n_random = population_size - n_template - n_alpha - n_tech

        # 1. 模板种子 (40%)
        for i in range(n_template):
            template = self.template_lib.get_template(i)
            tree = self.template_lib.build_tree(template)
            population.append(tree)

        # 2. Alpha因子种子 (30%)
        for i in range(n_alpha):
            alpha = self.alpha_lib.get_alpha(i)
            tree = self.alpha_lib.build_tree(alpha)
            population.append(tree)

        # 3. 技术指标种子 (20%)
        for i in range(n_tech):
            indicator = self.tech_lib.get_indicator(i)
            tree = self.tech_lib.build_tree(indicator)
            population.append(tree)

    # 4. 随机种子 (10%)
        for _ in range(n_random):
            tree = self.random_gen.generate(self.config.max_depth, self.config.min_depth)
            population.append(tree)

        # Inject caller-supplied seeds (e.g. translated registry templates),
        # replacing the first N individuals to keep the population size.
        if self.seed_expressions and population:
            injected = []
            for expr in self.seed_expressions:
                try:
                    injected.append(ExpressionTree.from_lisp(expr))
                except Exception:
                    continue
            k = min(len(injected), population_size)
            if k:
                population[:k] = injected[:k]

        # 打乱顺序
        random.shuffle(population)
        return population

    def generate_from_template(self, template_idx: int) -> ExpressionTree:
        """从指定模板生成"""
        template = self.template_lib.get_template(template_idx)
        return self.template_lib.build_tree(template)

    def generate_from_alpha(self, alpha_idx: int) -> ExpressionTree:
        """从指定Alpha因子生成"""
        alpha = self.alpha_lib.get_alpha(alpha_idx)
        return self.alpha_lib.build_tree(alpha)

    def generate_from_indicator(self, indicator_idx: int) -> ExpressionTree:
        """从指定技术指标生成"""
        indicator = self.tech_lib.get_indicator(indicator_idx)
        return self.tech_lib.build_tree(indicator)

    def get_template_count(self) -> int:
        return len(self.template_lib.TEMPLATES)

    def get_alpha_count(self) -> int:
        return len(self.alpha_lib.ALPHA101_SUBSET)

    def get_indicator_count(self) -> int:
        return len(self.tech_lib.INDICATORS)

__all__ = [
    "SeedingConfig",
    "ExpressionTree",
    "TemplateLibrary",
    "AlphaLibrary",
    "TechnicalIndicatorLibrary",
    "RandomTreeGenerator",
    "HeuristicSeeder",
]
