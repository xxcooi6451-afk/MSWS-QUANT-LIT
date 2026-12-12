"""因子（factors）模块：横截面多因子打分/排序/top-N 目标生成（纯库函数，零网络）。

- screener：纯打分原语（zscore / rank_scores / targets_from_ranking）。
- preprocess：预处理三件套（winsorize 去极值 / neutralize 中性化 / standardize
  标准化）+ 因子注册 schema（FactorPrep / apply_recipes），衔接 screener。
- zoo_library：vendored 官方 alpha 库（Qlib158/Alpha101/GTJA191/Academic）接入入口。
- zoo_screener：批量计算适配——把 alpha zoo 计算出的横截面因子值跑进既有
  screener 链路（compute_factors 提取 + screen 端到端）。
"""


from types import ModuleType

# Auto-register the extended factor library (200+ factors) so that
# list_library_factors() returns the full set after importing this package.
_extended_library: ModuleType | None = None
try:  # defensive import: never break unrelated factor imports
    import quant.factors.extended_library as _ext_lib  # noqa: F401
    _extended_library = _ext_lib
except Exception:  # pragma: no cover
    pass
