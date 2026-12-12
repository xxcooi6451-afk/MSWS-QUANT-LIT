"""V2.1 统一异常层级（F01–F02）。

所有新代码统一 `from quant.common.errors import ...`。
旧入口 `quant.exceptions` 以及存量局部异常（SnapshotError / UniverseViolation）
通过 alias / 子类化保持兼容，不删除旧名字。
"""


def _default_error_code(exception_type: type) -> str:
    """Convert DataLookAheadError to DATA_LOOK_AHEAD_ERROR-style codes."""
    name = exception_type.__name__
    if name.endswith("UnavailableError"):
        name = name[:-5]
    chars: list[str] = []
    for char in name:
        if char.isupper() and chars:
            chars.append("_")
        chars.append(char.upper())
    return "".join(chars)


class QuantError(Exception):
    """quant 系统所有受控异常的根。"""

    def __init__(self, *args, error_code: str | None = None):
        super().__init__(*args)
        self.error_code = error_code or _default_error_code(type(self))


class DataError(QuantError, ValueError):
    """数据/存储层错误基类。"""


class DataProviderUnavailableError(DataError):
    """数据源不可用或健康检查失败。"""


class ExecutionError(QuantError):
    """执行/撮合错误基类。"""


class LedgerViolation(ExecutionError):
    """账本不变量违反：现金不足、超卖、非法价格、公式不平衡。"""


class DataQualityError(DataError):
    pass


class SnapshotIntegrityError(DataError):
    """快照 checksum 失败 / 结构损坏 / 不允许覆盖时抛出。"""


class FactorStoreError(DataError):
    """因子存储层错误：文件缺失 / checksum 不匹配 / 增量回填列不一致。"""


class PITViolation(DataError):
    """违反 Point-in-Time 可见性（as_of > simulation_time 等）。"""


class DataLookAheadError(PITViolation):
    """历史遗留命名：数据前视。语义归入 PITViolation。"""


class LookAheadViolation(ExecutionError):
    """信号/订单/成交时间序或价格来源违反无未来数据约束。"""


class SurvivorshipViolation(QuantError):
    """用当前 Universe 回放历史等幸存者偏差违规。"""


class ReproducibilityError(QuantError):
    """复现失败：metadata/events/results 任一级 mismatch。"""


class ContractViolation(QuantError):
    """接口契约违反（协议缺能力声明、字段类型不符等）。"""


class IntegrityFailure(QuantError):
    """Integrity Gate 硬性失败汇总异常。"""


class UnknownState(QuantError):
    """检查无法完成（Gate=UNKNOWN，UNKNOWN != PASS）。"""


class ConfigurationError(QuantError, ValueError):
    pass


SnapshotError = SnapshotIntegrityError
