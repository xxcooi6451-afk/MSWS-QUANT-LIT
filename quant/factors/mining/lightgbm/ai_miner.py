"""内置因子模板生成、导出与 IC 验证。外部生成代码不直接执行。"""

import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _momentum_20_lagged(df: pd.DataFrame) -> pd.Series:
    """计算按股票分组并滞后一日的 20 日动量。"""
    df = df.sort_values(['ts_code', 'trade_date']).copy()
    df['factor'] = df.groupby('ts_code')['close'].pct_change(20)
    df['factor'] = df.groupby('ts_code')['factor'].shift(1)
    return df['factor']


_FACTOR_TEMPLATES: dict[str, Any] = {
    'momentum_20_lagged': _momentum_20_lagged,
}


class AIFactorMiner:
    """AI辅助因子挖掘器 — 自然语言描述 → 可运行代码 → IC验证"""

    def __init__(self, data_path: str | None = None) -> None:
        self.generated_factors: list[dict[str, Any]] = []
        self.ic_results: dict[str, dict[str, Any]] = {}
        self.data_path = data_path

    def describe_to_code(self, description: str, llm: str = 'deepseek') -> dict[str, Any]:
        """
        将自然语言因子描述转为代码框架
        当前实现返回固定动量模板，不调用外部 API。
        """
        description = str(description)
        description_literal = repr(description)
        print(f'🤖 请求提供方: {llm.upper()}；当前使用内置模板')
        print(f'📝 描述: {description[:100]}...')

        # 示例：返回一个简单动量因子的模板
        code = f'''
def calc_factor(df):
    {description_literal}
    df = df.sort_values(['ts_code', 'trade_date']).copy()
    df['factor'] = df.groupby('ts_code')['close'].pct_change(20)
    df['factor'] = df.groupby('ts_code')['factor'].shift(1)
    return df['factor']
'''
        factor_info = self._parse_code(code, description)
        factor_info['template_id'] = 'momentum_20_lagged'
        return factor_info

    def _parse_code(self, code: str, description: str) -> dict[str, Any]:
        """解析AI返回的代码"""
        # 提取函数名
        func_match = re.search(r'def\s+(\w+)', code)
        func_name = func_match.group(1) if func_match else 'calc_factor'

        factor_info: dict[str, Any] = {
            'name': func_name,
            'description': description,
            'code': code,
            'created_at': datetime.now().isoformat()
        }
        self.generated_factors.append(factor_info)
        return factor_info

    def validate_factor(self, factor_info: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
        """使用内置模板验证因子，拒绝执行外部代码。"""
        template_id = factor_info.get('template_id')
        if template_id is None:
            raise ValueError('仅支持执行已注册的内置模板，外部代码需人工审查')
        if not isinstance(template_id, str):
            raise TypeError('template_id 必须是字符串')
        calc_func = _FACTOR_TEMPLATES.get(template_id)
        if calc_func is None:
            raise ValueError(f'未知内置模板: {template_id}')

        # 计算因子值
        factor_values = calc_func(df)

        # 计算IC（信息系数）
        if 'ret_1d' in df.columns:
            returns = df['ret_1d']
            ic = factor_values.corr(returns.dropna().reindex(factor_values.index))
        else:
            # 用次日收益作为替代
            df['ret_next'] = df.groupby('ts_code')['close'].pct_change().shift(-1)
            ic = factor_values.corr(df['ret_next'])

        result = {
            'factor_name': factor_info['name'],
            'ic': ic if not np.isnan(ic) else 0,
            'valid_samples': factor_values.notna().sum(),
            'mean_value': factor_values.mean(),
            'std_value': factor_values.std()
        }
        self.ic_results[factor_info['name']] = result

        print(
            f'📊 {factor_info["name"]}: IC={ic:.4f} '
            f'有效样本={result["valid_samples"]}'
        )
        return result

    def batch_generate(self, descriptions: list[str], llm: str = 'deepseek') -> None:
        """批量生成因子"""
        print(f'🔧 批量生成 {len(descriptions)} 个因子...')
        for i, desc in enumerate(descriptions):
            factor = self.describe_to_code(desc, llm)
            print(f'  [{i+1}/{len(descriptions)}] ✅ {factor["name"]}')

    def rank_factors(self) -> list[tuple[str, dict[str, Any]]]:
        """按IC排序因子"""
        return sorted(self.ic_results.items(),
                      key=lambda x: abs(x[1]['ic']), reverse=True)

    def export_code(self, path: str = 'generated_factors.py') -> None:
        """导出所有生成的因子代码"""
        with Path(path).open('w', encoding='utf-8') as f:
            f.write('# AI生成因子模块\n')
            f.write(f'# 生成时间: {datetime.now().isoformat()}\n\n')
            f.write('import pandas as pd\n')
            f.write('import numpy as np\n\n')

            for factor in self.generated_factors:
                f.write(factor['code'])
                f.write('\n\n')

            # 生成注册表
            f.write('# 因子注册表\n')
            f.write('FACTOR_REGISTRY = {\n')
            for factor in self.generated_factors:
                f.write(f'    "{factor["name"]}": {factor["name"]},\n')
            f.write('}\n')

        print(f'💾 因子代码已导出: {path}')

    def report(self) -> None:
        """生成因子挖掘报告"""
        print('\n' + '=' * 50)
        print('📊 AI因子挖掘报告')
        print('=' * 50)
        factors = self.rank_factors()
        for name, result in factors:
            ic = result['ic']
            bar = '█' * int(abs(ic) * 100)
            sign = '+' if ic > 0 else '-'
            print(f'  {name:<30s} IC={sign}{abs(ic):.4f} {bar}')

        # 高质量因子数 (|IC| > 0.02)
        good = sum(1 for _, r in factors if abs(r['ic']) > 0.02)
        print(f'\n  高质量因子 (|IC|>0.02): {good}/{len(factors)}')
        print('=' * 50)


# 常用因子描述模板 — 可直接用于批量生成
FACTOR_DESCRIPTIONS = [
    "计算过去20日成交量加权平均价格与收盘价的偏离度",
    "过去5日最高价与最低价的振幅除以20日平均振幅",
    "计算OBV指标与股价的背离程度",
    "过去60日股价与大盘指数的相对强度",
    "计算尾盘30分钟成交量占全天成交量的比例（主力资金行为）",
    "过去10日大单净流入与小单净流入的差值",
    "计算涨停板后第3日的回调幅度",
    "计算突破20日最高价后的持续性（连续站上的天数）",
    "布林带收口后突破方向的动量",
    "计算换手率与股价变动的弹性系数",
]

if __name__ == '__main__':
    miner = AIFactorMiner()
    print('✅ AIFactorMiner 已就绪')
    print(f'\n预置 {len(FACTOR_DESCRIPTIONS)} 个因子描述模板')
    print('\n用法:')
    print('  miner = AIFactorMiner()')
    print('  factor = miner.describe_to_code("计算5日均线和20日均线的乖离率")')
    print('  result = miner.validate_factor(factor, df)')
