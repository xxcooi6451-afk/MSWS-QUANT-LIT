"""GP v2.0 数据适配器

将现有 mining 模块的 panel/forward_returns 格式
转换为 GP v2.0 所需的因子面板/收益面板格式
"""

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass
class PanelData:
    """标准化面板数据"""

    factor_panel: pd.DataFrame  # dates x assets
    returns_panel: pd.DataFrame  # dates x assets
    common_dates: pd.DatetimeIndex
    common_assets: pd.Index
    metadata: dict[str, Any]


class DataAdapter:
    """数据格式适配器

    支持输入格式：
    1. dict: {'close': DataFrame, 'volume': DataFrame, ...}
    2. pd.DataFrame: 宽表格式 (dates x assets)
    3. pd.Panel (已弃用，但兼容)
    """

    def __init__(
        self,
        min_periods: int = 20,
        align_method: str = "inner",  # inner/outer/left/right
        fill_method: str | None = None,  # ffill/bfill/None
    ) -> None:
        self.min_periods = min_periods
        self.align_method = align_method
        self.fill_method = fill_method

    def adapt(
        self,
        panel: dict[str, Any] | pd.DataFrame,
        forward_returns: pd.DataFrame,
    ) -> PanelData:
        """适配数据格式

        Args:
            panel: 原始面板数据 (dict 或 DataFrame)
            forward_returns: 前向收益率 DataFrame (dates x assets)

        Returns:
            PanelData: 标准化后的面板数据
        """
        # 1. 标准化 panel 为 dict
        panel_dict = self._normalize_panel(panel)

        # 2. 对齐日期和资产
        aligned_dict, aligned_returns = self._align_data(panel_dict, forward_returns)

        # 3. 构建因子面板 (使用 close 作为基础，后续由 ExpressionTree 计算因子)
        factor_panel = self._build_factor_panel(aligned_dict)

        # 4. 验证数据质量
        self._validate_data(factor_panel, aligned_returns)

        return PanelData(
            factor_panel=factor_panel,
            returns_panel=aligned_returns,
            common_dates=factor_panel.index,
            common_assets=factor_panel.columns,
            metadata={
                "n_dates": len(factor_panel),
                "n_assets": len(factor_panel.columns),
                "date_range": (factor_panel.index[0], factor_panel.index[-1]),
                "assets": list(factor_panel.columns),
            },
        )

    def _normalize_panel(self, panel: dict[str, Any] | pd.DataFrame) -> dict[str, pd.DataFrame]:
        """标准化 panel 为 dict 格式"""
        if isinstance(panel, dict):
            # 已经是 dict 格式，验证每个值是 DataFrame
            result: dict[str, pd.DataFrame] = {}
            for k, v in panel.items():
                if isinstance(v, pd.DataFrame):
                    result[k] = v
                elif isinstance(v, pd.Series):
                    result[k] = v.to_frame()
                elif hasattr(v, "values"):  # numpy array
                    result[k] = pd.DataFrame(v)
                else:
                    raise ValueError(f"Panel key '{k}': 不支持的数据类型 {type(v)}")
            return result

        if isinstance(panel, pd.DataFrame):
            # 单一 DataFrame，假设是 close
            return {"close": panel}

        raise ValueError(f"不支持的 panel 类型: {type(panel)}")

    def _align_data(
        self,
        panel_dict: dict[str, pd.DataFrame],
        forward_returns: pd.DataFrame,
    ) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
        """对齐所有数据的日期和资产"""
        # 获取所有日期和资产的交集/并集
        all_dates = set(forward_returns.index)
        all_assets = set(forward_returns.columns)

        for df in panel_dict.values():
            all_dates &= (
                set(df.index)
                if self.align_method == "inner"
                else all_dates | set(df.index)
            )
            all_assets &= (
                set(df.columns)
                if self.align_method == "inner"
                else all_assets | set(df.columns)
            )

        # 转为排序后的 Index
        common_dates = pd.DatetimeIndex(sorted(all_dates))
        common_assets = pd.Index(sorted(all_assets))

        if len(common_dates) < self.min_periods:
            raise ValueError(
                f"对齐后日期数 {len(common_dates)} < 最小要求 {self.min_periods}"
            )
        if len(common_assets) < 10:
            raise ValueError(f"对齐后资产数 {len(common_assets)} < 最小要求 10")

        # 重新索引并填充
        aligned_dict = {}
        for name, df in panel_dict.items():
            aligned = df.reindex(index=common_dates, columns=common_assets)
            if self.fill_method == "ffill":
                aligned = aligned.ffill()
            elif self.fill_method == "bfill":
                aligned = aligned.bfill()
            aligned_dict[name] = aligned

        aligned_returns = forward_returns.reindex(
            index=common_dates, columns=common_assets
        )
        if self.fill_method == "ffill":
            aligned_returns = aligned_returns.ffill()
        elif self.fill_method == "bfill":
            aligned_returns = aligned_returns.bfill()

        return aligned_dict, aligned_returns

    def _build_factor_panel(self, panel_dict: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """构建因子计算所需的基础面板

        返回 close 面板，ExpressionTree.evaluate() 会使用这个字典计算因子
        这里返回一个 DataFrame 只是为了保持接口一致，实际因子计算在 ExpressionTree 中
        """
        # 返回 close 价格面板作为基础
        # GPv2Search._get_factor_data() 会将其转为 dict 传给 ExpressionTree
        if "close" in panel_dict:
            return panel_dict["close"]
        # 如果没有 close，使用第一个可用的
        first_key = next(iter(panel_dict))
        return panel_dict[first_key]

    def _validate_data(self, factor_panel: pd.DataFrame, returns_panel: pd.DataFrame) -> None:
        """验证数据质量"""
        # 检查 NaN 比例
        factor_nan_ratio = factor_panel.isna().sum().sum() / (
            factor_panel.shape[0] * factor_panel.shape[1]
        )
        returns_nan_ratio = returns_panel.isna().sum().sum() / (
            returns_panel.shape[0] * returns_panel.shape[1]
        )

        if factor_nan_ratio > 0.5:
            import warnings

            warnings.warn(
                f"因子面板 NaN 比例过高: {factor_nan_ratio:.1%}", stacklevel=2
            )
        if returns_nan_ratio > 0.5:
            import warnings

            warnings.warn(
                f"收益面板 NaN 比例过高: {returns_nan_ratio:.1%}", stacklevel=2
            )

        # 检查是否有全 NaN 的列
        factor_all_nan = factor_panel.columns[factor_panel.isna().all()].tolist()
        returns_all_nan = returns_panel.columns[returns_panel.isna().all()].tolist()

        if factor_all_nan:
            import warnings

            warnings.warn(f"因子面板存在全 NaN 资产: {factor_all_nan}", stacklevel=2)
        if returns_all_nan:
            import warnings

            warnings.warn(f"收益面板存在全 NaN 资产: {returns_all_nan}", stacklevel=2)


def create_adapter(
    min_periods: int = 20,
    align_method: str = "inner",
    fill_method: str | None = "ffill",
) -> DataAdapter:
    """创建数据适配器的工厂函数"""
    return DataAdapter(
        min_periods=min_periods,
        align_method=align_method,
        fill_method=fill_method,
    )


def adapt_panel_data(
    panel: dict[str, Any] | pd.DataFrame,
    forward_returns: pd.DataFrame,
    **kwargs: Any,
) -> PanelData:
    """便捷函数：直接适配数据"""
    adapter = create_adapter(**kwargs)
    return adapter.adapt(panel, forward_returns)


__all__ = [
    "PanelData",
    "DataAdapter",
    "create_adapter",
    "adapt_panel_data",
]
