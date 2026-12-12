"""
主力资金雷达 V2.0 — 指标计算规范
=====================================

版本: V2.0
日期: 2026-09-11
状态: 实现完成

一、核心定位
------------
本模块实现「主力资金相对强弱」量化分析体系，作为资金面行为信号因子
接入量化因子库、回测框架和 AI 复盘智能体。

二、指标层级架构
----------------
┌─────────────────────────────────────────────────────┐
│  五级指标体系                                        │
├─────────────────────────────────────────────────────┤
│  一级：原始数据（Primary Data）                       │
│    MAIN_FLOW     主力净流入（亿）= 超大单 + 大单      │
│    RETAIL_FLOW   散户净流入（亿）                    │
│    TURNOVER      板块成交额（亿）                    │
│    PRICE_CHANGE  涨跌幅（%）                         │
│                                                      │
│  二级：衍生指标（Derived Indicators）                 │
│    MAIN_RETAIL_DIFF  主散资金差（亿）                │
│                    = MAIN_FLOW − RETAIL_FLOW          │
│    MRS           主力相对强度（%）                   │
│                    = MAIN_RETAIL_DIFF / TURNOVER × 100│
│                                                      │
│  三级：时间序列指标（Temporal Indicators）            │
│    MRS_3D / MRS_5D / MRS_10D  MRS的3/5/10日均值    │
│    FLOW_3D / FLOW_5D         主力净流入N日累计       │
│    MRS_TREND                  MRS趋势（加速/平稳/减速）│
│                                                      │
│  四级：关系指标（Relational Indicators）             │
│    PRICE_MONEY_RELATION   价量资金关系               │
│    VOLUME_STATE           量能状态                    │
│                                                      │
│  五级：解释层（Interpretation Layer）                │
│    FUND_STATE      资金状态（综合行为）               │
│    CONFIDENCE      信号可信度（高/中/低）            │
│    EVIDENCE        支撑证据列表                      │
└─────────────────────────────────────────────────────┘

三、⚠️ 关键约束
---------------
1. MRS 是二次衍生指标，不代表主力真实交易意图
2. "主散资金差" 仅表示大单/机构相对小单的资金流向优势
3. 不得将 MRS > 0 解读为 "主力正在建仓/拉升"
4. 行为判定必须结合：MRS + 涨幅 + 成交额变化 + 持续性
5. AI 解释层输出 "资金结构呈现XXX特征"，而非 "主力意图为XXX"
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

# ─────────────────────────────────────────────────────────────
# 第一级：原始数据
# ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PrimaryData:
    """
    一级：原始数据
    直接从行情数据源读取，不做计算变换。
    """
    trade_date: str
    board_code: str
    board_name: str
    board_type: str  # "industry" | "concept"

    # 成交与价格
    amount: float    # 成交额（亿）
    pct: float       # 涨跌幅（%）

    # 资金流（各档分类由数据供应商根据单量阈值推断）
    super_inflow: float  # 超大单净流入（亿）
    big_inflow: float    # 大单净流入（亿）
    small_inflow: float  # 小单净流入（亿）

    # 元数据
    source: str = "market_data_provider"
    indicator_type: str = "primary"

    @property
    def main_flow(self) -> float:
        """主力净流入 = 超大单 + 大单"""
        return self.super_inflow + self.big_inflow

    @property
    def retail_flow(self) -> float:
        """散户净流入"""
        return self.small_inflow


# ─────────────────────────────────────────────────────────────
# 第二级：衍生指标
# ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class DerivedIndicators:
    """
    二级：衍生指标
    由一级数据计算得出。

    注意：
    - indicator_type = "derived" 明确标注为衍生指标
    - intent_flag = "NOT_REAL_INTENT" 明确标注非真实意图
    """
    primary: PrimaryData

    # 主散资金差（亿）
    # 含义：主力净流入 − 散户净流入
    # 解释：衡量主力资金相对于散户的资金流向优势
    main_retail_diff: float = field(init=False)
    # 主力相对强度 MRS（%）
    # 含义：主散资金差占成交额的百分比
    # 解释：标准化后的资金相对强弱指标，可跨板块比较
    mrs: float = field(init=False)

    # 元数据
    indicator_type: str = "derived"
    intent_flag: str = "NOT_REAL_INTENT"  # ⚠️ 明确标注

    def __post_init__(self) -> None:
        p = self.primary
        # 计算主散资金差
        object.__setattr__(
            self, "main_retail_diff",
            round(p.main_flow - p.retail_flow, 4)
        )
        # 计算 MRS（避免除零）
        mrs = self.main_retail_diff / p.amount * 100 if p.amount > 0 else 0.0
        object.__setattr__(self, "mrs", round(mrs, 4))


# ─────────────────────────────────────────────────────────────
# 第三级：时间序列指标
# ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class TemporalIndicators:
    """
    三级：时间序列指标
    由历史二级指标聚合计算。
    """
    current_mrs: float        # 当日 MRS
    mrs_3d_avg: float        # 3日 MRS 均值
    mrs_5d_avg: float        # 5日 MRS 均值
    mrs_10d_avg: float       # 10日 MRS 均值（可选）

    flow_3d_sum: float       # 3日主力净流入累计
    flow_5d_sum: float       # 5日主力净流入累计

    # MRS 趋势方向
    mrs_trend: str           # "加速" | "平稳" | "减速"
    # 持续性
    continuity: str          # "持续" | "反复" | "单日"

    # 元数据
    indicator_type: str = "temporal"
    lookback_days: tuple[int, int, int] = (3, 5, 10)


# ─────────────────────────────────────────────────────────────
# 第四级：关系指标
# ─────────────────────────────────────────────────────────────

class PriceMoneyRelation(Enum):
    """价量资金关系（四级关系指标）"""
    POSITIVE_RESONANCE = "正向共振"      # 上涨 + MRS 多头
    WEAK_PRICE_RISE   = "价涨资弱"      # 上涨 + MRS 空头
    CONTRARIAN_INFLOW = "逆势承接"      # 下跌 + MRS 多头
    NEGATIVE_RESONANCE = "负向共振"     # 下跌 + MRS 空头
    WATCH = "观望整理"                  # 中性


class VolumeState(Enum):
    """量能状态"""
    EXPAND = "放量"   # 成交额环比 +30%+
    CONTRACT = "缩量"  # 成交额环比 -30%-
    STABLE = "持平"   # 其他


@dataclass(frozen=True)
class RelationalIndicators:
    """
    四级：关系指标
    """
    price_money_relation: PriceMoneyRelation
    volume_state: VolumeState
    amount_change_pct: float  # 成交额环比变化（%）

    # 涨幅分段
    pct_level: str  # "大涨(≥3%)" / "小涨" / "小跌" / "大跌(≤-3%)"

    indicator_type: str = "relational"


# ─────────────────────────────────────────────────────────────
# 绝对规模 × 相对强度 二维矩阵
# ─────────────────────────────────────────────────────────────

class FlowScale(Enum):
    """主力绝对规模等级"""
    LARGE = "高"      # 主力净流入占成交额 ≥ 3%
    MEDIUM = "中"     # 1% ~ 3%
    LOW = "低"       # < 1%
    SMALL = "低"  # noqa: PIE796 - 兼容旧命名的 Enum alias


class StrengthLevel(Enum):
    """MRS 强度等级"""
    HIGH = "高"       # |MRS| ≥ 3
    MEDIUM = "中"     # 1 ≤ |MRS| < 3
    LOW = "低"        # |MRS| < 1


# 绝对规模 × 相对强度 矩阵
# 用于补充单纯 MRS 判定的信息量
FLOW_SCALE_MATRIX = {
    # (FlowScale, StrengthLevel) → 含义
    (FlowScale.LOW,   StrengthLevel.LOW):    "观望",
    (FlowScale.LOW,   StrengthLevel.MEDIUM): "小规模建仓",
    (FlowScale.LOW,   StrengthLevel.HIGH):    "小规模抢筹",
    (FlowScale.MEDIUM, StrengthLevel.LOW):    "分歧整理",
    (FlowScale.MEDIUM, StrengthLevel.MEDIUM): "正常吸筹",
    (FlowScale.MEDIUM, StrengthLevel.HIGH):   "强势抢筹",
    (FlowScale.LARGE,  StrengthLevel.LOW):   "⚠️ 高位派发风险",
    (FlowScale.LARGE,  StrengthLevel.MEDIUM): "强资金博弈",
    (FlowScale.LARGE,  StrengthLevel.HIGH):  "🔴 核心资金流入",
}


def get_scale_level(main_flow: float, amount: float) -> FlowScale:
    """计算主力绝对规模等级"""
    if amount <= 0:
        return FlowScale.LOW
    ratio = main_flow / amount * 100
    if ratio >= 3:
        return FlowScale.LARGE
    if ratio >= 1:
        return FlowScale.MEDIUM
    return FlowScale.LOW


def get_strength_level(mrs: float) -> StrengthLevel:
    """计算 MRS 强度等级"""
    abs_mrs = abs(mrs)
    if abs_mrs >= 3:
        return StrengthLevel.HIGH
    if abs_mrs >= 1:
        return StrengthLevel.MEDIUM
    return StrengthLevel.LOW


# ─────────────────────────────────────────────────────────────
# 第五级：解释层
# ─────────────────────────────────────────────────────────────

class FundState(Enum):
    """
    综合资金状态（五级解释层）

    判定优先级：
    1. 先看 MRS 方向和强度
    2. 结合持续性
    3. 结合价量共振
    4. 结合规模矩阵
    """
    # 强势信号
    CORE_INFLOW   = "核心资金流入"    # 高规模 + 高 MRS + 正向共振 + 持续
    STRONG_ACCUM  = "强势抢筹"       # 高 MRS + 持续 + 正向共振
    CONTRARIAN_IN = "逆势低吸"       # MRS 多头 + 下跌（背离）

    # 中性信号
    NORMAL_ACCUM  = "正常吸筹"       # 中 MRS + 中规模
    SMALL_ACCUM   = "小规模建仓"     # 中 MRS + 低规模
    SMALL_MOMENTUM = "小规模抢筹"    # 高 MRS + 低规模
    WATCH         = "观望整理"       # MRS 弱 / 信号不一致

    # 弱势信号
    DISTRIBUTION  = "高位派发"       # 高规模 + MRS 空头 + 上涨（背离）
    WEAK_OUTFLOW  = "弱势出货"       # 高 MRS 空头 + 持续 + 负向共振
    RISK_SIGNAL   = "⚠️ 高位派发风险"  # 高规模 + MRS 空头


class Confidence(Enum):
    """信号可信度"""
    HIGH   = "高"    # 多维信号一致，持续性确认
    MEDIUM = "中"    # 部分信号一致
    LOW    = "低"    # 单日信号 / 信号矛盾


@dataclass(frozen=True)
class EvidenceRecord:
    """
    证据记录 — 每个证据必须有原始数据支撑
    AI 解释时不得凭空生成证据
    """
    field: str       # 证据字段名
    value: str       # 原始数值
    description: str # 证据描述（机器可读）


@dataclass(frozen=True)
class InterpretationLayer:
    """
    五级：解释层

    ⚠️ 重要约束：
    - 此层为 AI 可读输出层，非直接计算
    - CONFIDENCE 和 EVIDENCE 必须来源于下层指标的数值判定
    - 不得由语言模型凭空生成
    """
    # 综合资金状态
    fund_state: FundState

    # 信号可信度
    confidence: Confidence

    # 证据列表（每个证据必须可反向追溯到一/二级数据）
    evidence: tuple[EvidenceRecord, ...]

    # 警示信号（额外提示，不影响行为判定）
    warnings: tuple[str, ...]

    # AI 解读文本（结构化，非自由文本）
    ai_interpretation: str  # 如："资金流入、主散资金差、价格上涨及量能扩张形成一致性信号"

    # 元数据
    indicator_type: str = "behavior_signal"
    intent_flag: str = "NOT_REAL_INTENT"


# ─────────────────────────────────────────────────────────────
# 完整输出：主力资金雷达
# ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class MainForceRadar:
    """
    主力资金雷达 V2.0 — 完整输出格式

    用于：
    - 量化因子库存储
    - AI 复盘智能体输入
    - 回测框架信号源

    设计原则：
    1. 所有字段均可反向追溯到原始数据（一级）
    2. 指标类型明确标注（primary / derived / temporal / relational / behavior_signal）
    3. intent_flag 双保险，防止误解读
    4. CONFIDENCE 和 EVIDENCE 独立存储，不依赖 LLM 猜测
    """

    # === 板块基础信息 ===
    trade_date: str
    board_code: str
    board_name: str
    board_type: str

    # === 一级：原始数据 ===
    primary: PrimaryData

    # === 二级：衍生指标 ===
    derived: DerivedIndicators

    # === 三级：时间序列 ===
    temporal: TemporalIndicators

    # === 四级：关系指标 ===
    relational: RelationalIndicators

    # === 五级：综合解释 ===
    interpretation: InterpretationLayer

    # === 绝对规模 × 相对强度矩阵 ===
    scale_level: FlowScale
    strength_level: StrengthLevel
    scale_matrix_result: str  # 矩阵含义描述

    # === 元数据 ===
    version: str = "V2.0"
    constitution_compliant: bool = True


# ─────────────────────────────────────────────────────────────
# 核心计算引擎
# ─────────────────────────────────────────────────────────────

class MRSThresholds:
    """
    MRS 四阶段阈值（V2.0 修正：无重叠互斥区间）

    原始版本：1~3 建仓 / -1~1 洗盘 / ≥3 抢筹 / ≤-1 出货
    问题：边界重叠（1 和 -1 同时属于两段）

    V2.0 修正：
    S ≥ 3    → 抢筹
    1 ≤ S < 3 → 建仓
    -1 < S < 1 → 观望
    S ≤ -1   → 出货
    """

    TAKING = 3.0      # 抢筹阈值
    BUILDING = 1.0    # 建仓阈值（下界）
    SHIPPING = -1.0   # 出货阈值（上界）

    @classmethod
    def classify_raw(cls, mrs: float) -> str:
        """原始四阶段分类（区间互斥）"""
        if mrs >= cls.TAKING:
            return "抢筹"
        if mrs >= cls.BUILDING:
            return "建仓"
        if mrs > cls.SHIPPING:
            return "观望"
        return "出货"


class MainForceEngineV2:
    """
    主力资金雷达 V2.0 引擎

    宪法约束：
    1. PIT 检查：资金流数据 T 日收盘后可用
    2. LookAhead 检查：回溯时不得引用未来数据
    3. 数据源声明：所有原始数据必须标注 source
    4. intent_flag 标注：衍生指标标注 NOT_REAL_INTENT
    5. RunRecord：每次计算结果可追溯
    """

    def __init__(self) -> None:
        self.mrs_thresholds = MRSThresholds()

    def compute_from_primary(
        self,
        primary: PrimaryData,
        history: list[PrimaryData] | None = None,
    ) -> MainForceRadar:
        """
        从一级数据计算主力资金雷达完整输出

        参数：
            primary: 当日原始数据
            history: 历史原始数据（N日，均已按日期排序）
        """

        # ── Step 1: 二级衍生指标 ──
        derived = DerivedIndicators(primary)

        # ── Step 2: 三级时间序列 ──
        temporal = self._compute_temporal(derived, history)

        # ── Step 3: 四级关系指标 ──
        relational = self._compute_relational(primary, history)

        # ── Step 4: 规模矩阵 ──
        scale = get_scale_level(primary.main_flow, primary.amount)
        strength = get_strength_level(derived.mrs)
        matrix_result = FLOW_SCALE_MATRIX.get(
            (scale, strength), "观望"
        )

        # ── Step 5: 五级综合解释 ──
        interpretation = self._compute_interpretation(
            primary, derived, temporal, relational, scale, strength
        )

        return MainForceRadar(
            trade_date=primary.trade_date,
            board_code=primary.board_code,
            board_name=primary.board_name,
            board_type=primary.board_type,
            primary=primary,
            derived=derived,
            temporal=temporal,
            relational=relational,
            scale_level=scale,
            strength_level=strength,
            scale_matrix_result=matrix_result,
            interpretation=interpretation,
        )

    def _compute_temporal(
        self,
        derived: DerivedIndicators,
        history: list[PrimaryData] | None,
    ) -> TemporalIndicators:
        """计算时间序列指标（三级）"""
        mrs_list = self._history_mrs(history)

        return TemporalIndicators(
            current_mrs=derived.mrs,
            mrs_3d_avg=round(
                self._mrs_average(mrs_list, 3, derived.mrs), 4),
            mrs_5d_avg=round(
                self._mrs_average(mrs_list, 5, derived.mrs), 4),
            mrs_10d_avg=round(
                self._mrs_average(mrs_list, 10, derived.mrs), 4),
            flow_3d_sum=round(
                self._flow_sum(history, 3, derived.primary.main_flow), 4),
            flow_5d_sum=round(
                self._flow_sum(history, 5, derived.primary.main_flow), 4),
            mrs_trend=self._mrs_trend(mrs_list),
            continuity=self._mrs_continuity(mrs_list),
        )

    @staticmethod
    def _history_derived(
        history: list[PrimaryData] | None,
    ) -> list[DerivedIndicators]:
        if not history:
            return []
        return [
            DerivedIndicators(item)
            for item in sorted(history, key=lambda item: item.trade_date)
        ]

    @classmethod
    def _history_mrs(cls, history: list[PrimaryData] | None) -> list[float]:
        return [item.mrs for item in cls._history_derived(history)]

    @staticmethod
    def _mrs_average(values: list[float], window: int, fallback: float) -> float:
        if not values:
            return fallback
        return sum(values[-window:]) / min(window, len(values))

    @staticmethod
    def _flow_sum(
        history: list[PrimaryData] | None, window: int, fallback: float
    ) -> float:
        if not history:
            return fallback
        return sum(item.main_flow for item in history[-window:])

    @staticmethod
    def _mrs_trend(values: list[float]) -> str:
        if len(values) < 2:
            return "单日"
        recent = values[-1]
        previous = values[-2]
        if recent > previous + 0.5:
            return "加速"
        if recent < previous - 0.5:
            return "减速"
        return "平稳"

    @staticmethod
    def _mrs_continuity(values: list[float]) -> str:
        if not values:
            return "单日"
        positive_ratio = sum(value > 0 for value in values) / len(values)
        if positive_ratio >= 0.7 or positive_ratio <= 0.3:
            return "持续"
        return "反复"

    def _compute_relational(
        self,
        primary: PrimaryData,
        history: list[PrimaryData] | None,
    ) -> RelationalIndicators:
        """计算关系指标（四级）"""
        pct = primary.pct
        amount_change = self._amount_change_pct(primary, history)
        mrs = self._raw_mrs(primary)

        return RelationalIndicators(
            price_money_relation=self._price_money_relation(mrs, pct),
            volume_state=self._volume_state(amount_change),
            amount_change_pct=round(amount_change, 2),
            pct_level=self._price_level(pct),
        )

    @staticmethod
    def _price_level(pct: float) -> str:
        if pct >= 3:
            return "大涨(≥3%)"
        if pct >= 0:
            return "小涨"
        if pct >= -3:
            return "小跌"
        return "大跌(≤-3%)"

    @staticmethod
    def _amount_change_pct(
        primary: PrimaryData, history: list[PrimaryData] | None
    ) -> float:
        if not history:
            return 0.0
        prev_amount = history[-1].amount
        if prev_amount <= 0:
            return 0.0
        return (primary.amount - prev_amount) / prev_amount * 100

    @staticmethod
    def _volume_state(amount_change: float) -> VolumeState:
        if amount_change >= 30:
            return VolumeState.EXPAND
        if amount_change <= -30:
            return VolumeState.CONTRACT
        return VolumeState.STABLE

    @staticmethod
    def _raw_mrs(primary: PrimaryData) -> float:
        if primary.amount <= 0:
            return 0.0
        return (
            (primary.main_flow - primary.retail_flow) / primary.amount * 100
        )

    @staticmethod
    def _price_money_relation(mrs: float, pct: float) -> PriceMoneyRelation:
        if mrs > 1:
            if pct >= 3:
                return PriceMoneyRelation.POSITIVE_RESONANCE
            if pct >= 0:
                return PriceMoneyRelation.WEAK_PRICE_RISE
            return PriceMoneyRelation.CONTRARIAN_INFLOW
        if mrs < -1:
            if pct <= -3:
                return PriceMoneyRelation.NEGATIVE_RESONANCE
            if pct > 0:
                return PriceMoneyRelation.CONTRARIAN_INFLOW  # 复用：逆势
            if pct < 0:
                return PriceMoneyRelation.NEGATIVE_RESONANCE
        return PriceMoneyRelation.WATCH

    def _compute_interpretation(
        self,
        primary: PrimaryData,
        derived: DerivedIndicators,
        temporal: TemporalIndicators,
        relational: RelationalIndicators,
        scale: FlowScale,
        strength: StrengthLevel,
    ) -> InterpretationLayer:
        """计算综合解释层（五级）"""
        del strength  # 保留旧调用签名；方向与强度由 derived.mrs 统一计算
        direction, intensity = self._interpretation_direction_intensity(derived.mrs)
        supporting = self._interpretation_evidence(
            primary, derived, temporal, relational, direction
        )
        fund_state, confidence, warnings = self._classify_interpretation(
            direction, intensity, temporal, relational, scale
        )
        confidence = self._degrade_single_day_confidence(
            temporal, confidence, warnings
        )

        return InterpretationLayer(
            fund_state=fund_state,
            confidence=confidence,
            evidence=tuple(supporting),
            warnings=tuple(warnings),
            ai_interpretation=self._build_interpretation_text(
                fund_state, direction, intensity, relational, temporal, confidence
            ),
        )

    @staticmethod
    def _interpretation_direction_intensity(mrs: float) -> tuple[str, str]:
        direction = "多头" if mrs > 0 else ("空头" if mrs < 0 else "中性")
        intensity = "强" if abs(mrs) >= 3 else ("中" if abs(mrs) >= 1 else "弱")
        return direction, intensity

    def _interpretation_evidence(
        self,
        primary: PrimaryData,
        derived: DerivedIndicators,
        temporal: TemporalIndicators,
        relational: RelationalIndicators,
        direction: str,
    ) -> list[EvidenceRecord]:
        mrs = derived.mrs
        raw_behavior = self.mrs_thresholds.classify_raw(mrs)
        return [
            EvidenceRecord(
                field="MRS",
                value=f"{mrs:.2f}",
                description=f"MRS={mrs:.2f}，原始行为判定为{raw_behavior}",
            ),
            EvidenceRecord(
                field="MAIN_RETAIL_DIFF",
                value=f"{derived.main_retail_diff:.2f}亿",
                description=f"主散资金差={derived.main_retail_diff:.2f}亿，方向={direction}",
            ),
            EvidenceRecord(
                field="MAIN_FLOW",
                value=f"{primary.main_flow:.2f}亿",
                description=f"主力净流入={primary.main_flow:.2f}亿",
            ),
            EvidenceRecord(
                field="CONTINUITY",
                value=temporal.continuity,
                description=(
                    f"资金持续性={temporal.continuity}，3日均值={temporal.mrs_3d_avg:.2f}"
                ),
            ),
            EvidenceRecord(
                field="PRICE_MONEY_RELATION",
                value=relational.price_money_relation.value,
                description=f"价量关系={relational.price_money_relation.value}",
            ),
        ]

    def _classify_interpretation(
        self,
        direction: str,
        intensity: str,
        temporal: TemporalIndicators,
        relational: RelationalIndicators,
        scale: FlowScale,
    ) -> tuple[FundState, Confidence, list[str]]:
        if direction == "多头":
            return self._classify_bullish_interpretation(
                intensity, temporal, relational, scale
            )
        if direction == "空头":
            return self._classify_bearish_interpretation(
                intensity, temporal, relational, scale
            )
        return FundState.WATCH, Confidence.LOW, ["多维度信号不一致，建议观望"]

    @staticmethod
    def _classify_bullish_interpretation(
        intensity: str,
        temporal: TemporalIndicators,
        relational: RelationalIndicators,
        scale: FlowScale,
    ) -> tuple[FundState, Confidence, list[str]]:
        if (intensity == "强"
                and temporal.continuity == "持续"
                and relational.price_money_relation == PriceMoneyRelation.POSITIVE_RESONANCE
                and relational.volume_state == VolumeState.EXPAND
                and scale != FlowScale.LOW):
            return FundState.CORE_INFLOW, Confidence.HIGH, []
        if intensity == "强" and temporal.continuity in ("持续", "反复"):
            return FundState.STRONG_ACCUM, Confidence.HIGH, []
        if relational.price_money_relation == PriceMoneyRelation.CONTRARIAN_INFLOW:
            return FundState.CONTRARIAN_IN, Confidence.MEDIUM, []
        if intensity == "中" and temporal.continuity == "持续":
            return FundState.NORMAL_ACCUM, Confidence.MEDIUM, []
        return FundState.WATCH, Confidence.LOW, ["多维度信号不一致，建议观望"]

    @staticmethod
    def _classify_bearish_interpretation(
        intensity: str,
        temporal: TemporalIndicators,
        relational: RelationalIndicators,
        scale: FlowScale,
    ) -> tuple[FundState, Confidence, list[str]]:
        if (intensity == "强"
                and temporal.continuity == "持续"
                and relational.price_money_relation == PriceMoneyRelation.NEGATIVE_RESONANCE):
            return FundState.WEAK_OUTFLOW, Confidence.HIGH, []
        if (intensity == "强"
                and relational.price_money_relation == PriceMoneyRelation.POSITIVE_RESONANCE):
            return FundState.DISTRIBUTION, Confidence.HIGH, ["⚠️ 主力流出但价格上涨，警惕高位派发"]
        if scale == FlowScale.LARGE:
            return FundState.RISK_SIGNAL, Confidence.MEDIUM, ["⚠️ 高规模 + 资金流出，关注派发风险"]
        return FundState.WATCH, Confidence.LOW, ["多维度信号不一致，建议观望"]

    @staticmethod
    def _degrade_single_day_confidence(
        temporal: TemporalIndicators,
        confidence: Confidence,
        warnings: list[str],
    ) -> Confidence:
        if temporal.continuity != "单日":
            return confidence
        if confidence == Confidence.HIGH:
            confidence = Confidence.MEDIUM
        elif confidence == Confidence.MEDIUM:
            confidence = Confidence.LOW
        warnings.append("⚠️ 单日信号，置信度降级，需后续确认")
        return confidence

    def _build_interpretation_text(
        self,
        fund_state: FundState,
        direction: str,
        intensity: str,
        relational: RelationalIndicators,
        temporal: TemporalIndicators,
        confidence: Confidence,
    ) -> str:
        """
        构建结构化 AI 解读文本
        ⚠️ 禁止自由生成，必须基于计算结果组合
        """
        del direction, intensity, relational, temporal  # 兼容旧调用签名
        state_map = {
            FundState.CORE_INFLOW: "资金流入、主散资金差、价格上涨及量能扩张形成一致性信号",
            FundState.STRONG_ACCUM: "资金持续流入，主力相对优势显著，量价配合良好",
            FundState.CONTRARIAN_IN: "主力逆势流入，价跌资涨，存在潜在承接",
            FundState.NORMAL_ACCUM: "主力温和流入，资金结构偏多",
            FundState.SMALL_ACCUM: "小规模资金流入，持续性待观察",
            FundState.SMALL_MOMENTUM: "相对强度高但绝对规模小，短期博弈特征",
            FundState.DISTRIBUTION: "主力流出但价格上涨，⚠️ 高位派发风险",
            FundState.WEAK_OUTFLOW: "资金持续流出，主力相对弱势明显",
            FundState.RISK_SIGNAL: "高规模资金流出，需关注后续派发风险",
            FundState.WATCH: "多维度信号不一致，建议等待明确信号",
        }

        base = state_map.get(fund_state, "观望整理")
        confidence_text = f"信号可信度{confidence.value}"

        return f"{base}。{confidence_text}"


# ─────────────────────────────────────────────────────────────
# 累计曲线计算（用于图表展示）
# ─────────────────────────────────────────────────────────────

@dataclass
class CumulativePoint:
    """累计曲线上的单个数据点"""
    date: str
    # 原始数据累计
    cum_main_flow: float      # 主力净流入累计（亿）
    cum_retail_flow: float    # 散户净流入累计（亿）
    cum_amount: float         # 成交额累计（亿）
    # 计算后指标累计
    cum_main_retail_diff: float  # 主散资金差累计（亿）
    cum_mrs: float            # MRS 累计均值（%）
    cum_net_flow: float       # 净流入累计 = 主散资金差累计（亿）


@dataclass
class CumulativeSeries:
    """单板块累计曲线数据"""
    board_code: str
    board_name: str
    board_type: str
    points: list[CumulativePoint]
    # 汇总统计
    total_main_flow: float    # 区间主力净流入合计
    total_mrs_avg: float      # 区间 MRS 平均值
    total_mrs_max: float      # 区间 MRS 最大值
    total_mrs_min: float      # 区间 MRS 最小值
    peak_date: str            # MRS 峰值日期
    valley_date: str          # MRS 谷值日期








def _snapshot_number(item: dict[str, Any], key: str) -> float:
    return float(item.get(key, 0) or 0)


def _group_snapshots_by_date(
    daily_data: list[dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    by_date: dict[str, dict[str, dict[str, Any]]] = {}
    for snapshot in daily_data:
        date = str(snapshot.get("trade_date", ""))
        items_by_code = by_date.setdefault(date, {})
        for item in snapshot.get("items", []):
            items_by_code[str(item.get("code", ""))] = item
    return by_date


def _cumulative_codes(
    by_date: dict[str, dict[str, dict[str, Any]]],
) -> list[str]:
    return sorted({code for items in by_date.values() for code in items})


def _normalized_cumulative_item(
    item: dict[str, Any], date: str
) -> dict[str, Any]:
    amount = _snapshot_number(item, "amount")
    super_inflow = _snapshot_number(item, "super_inflow")
    big_inflow = _snapshot_number(item, "big_inflow")
    small_inflow = _snapshot_number(item, "small_inflow")
    main_flow = super_inflow + big_inflow
    main_retail_diff = main_flow - small_inflow
    mrs = (main_retail_diff / amount * 100) if amount > 0 else 0.0
    return {
        "date": date,
        "name": item.get("name", ""),
        "amount": amount,
        "main_flow": main_flow,
        "retail_flow": small_inflow,
        "main_retail_diff": main_retail_diff,
        "mrs": mrs,
    }


def _collect_code_history(
    by_date: dict[str, dict[str, dict[str, Any]]],
    dates: list[str],
    code: str,
) -> list[dict[str, Any]]:
    return [
        _normalized_cumulative_item(item, date)
        for date in dates
        if (item := by_date.get(date, {}).get(code)) is not None
    ]


def _build_cumulative_points(
    observations: list[dict[str, Any]],
) -> list[CumulativePoint]:
    cum_main_flow = 0.0
    cum_retail_flow = 0.0
    cum_amount = 0.0
    cum_diff = 0.0
    cum_mrs_sum = 0.0
    points: list[CumulativePoint] = []

    for observation in observations:
        cum_main_flow += observation["main_flow"]
        cum_retail_flow += observation["retail_flow"]
        cum_amount += observation["amount"]
        cum_diff += observation["main_retail_diff"]
        cum_mrs_sum += observation["mrs"]
        cum_mrs = cum_mrs_sum / (len(points) + 1)
        points.append(
            CumulativePoint(
                date=observation["date"],
                cum_main_flow=round(cum_main_flow, 4),
                cum_retail_flow=round(cum_retail_flow, 4),
                cum_amount=round(cum_amount, 4),
                cum_main_retail_diff=round(cum_diff, 4),
                cum_mrs=round(cum_mrs, 4),
                cum_net_flow=round(cum_diff, 4),
            )
        )
    return points


def _cumulative_summary(points: list[CumulativePoint]) -> dict[str, Any]:
    mrs_values = [point.cum_mrs for point in points]
    if not points:
        return {
            "total_main_flow": 0.0,
            "total_mrs_avg": 0.0,
            "total_mrs_max": 0.0,
            "total_mrs_min": 0.0,
            "peak_date": "",
            "valley_date": "",
        }

    total_mrs_max = max(mrs_values)
    total_mrs_min = min(mrs_values)
    return {
        "total_main_flow": round(points[-1].cum_main_flow, 4),
        "total_mrs_avg": round(sum(mrs_values) / len(mrs_values), 4),
        "total_mrs_max": round(total_mrs_max, 4),
        "total_mrs_min": round(total_mrs_min, 4),
        "peak_date": points[mrs_values.index(total_mrs_max)].date,
        "valley_date": points[mrs_values.index(total_mrs_min)].date,
    }


def _build_cumulative_series(
    code: str,
    observations: list[dict[str, Any]],
    points: list[CumulativePoint],
    by_date: dict[str, dict[str, dict[str, Any]]],
    dates: list[str],
) -> CumulativeSeries:
    first_snapshot = by_date[dates[0]] if dates else {}
    first_item = first_snapshot.get(code, {})
    summary = _cumulative_summary(points)
    return CumulativeSeries(
        board_code=code,
        board_name=observations[0].get("name") or first_item.get("name", code),
        board_type=first_item.get("type", "行业"),
        points=points,
        total_main_flow=summary["total_main_flow"],
        total_mrs_avg=summary["total_mrs_avg"],
        total_mrs_max=summary["total_mrs_max"],
        total_mrs_min=summary["total_mrs_min"],
        peak_date=summary["peak_date"],
        valley_date=summary["valley_date"],
    )


def _cumulative_sort_value(
    series: CumulativeSeries,
    sort_by: Literal["cum_main_flow", "cum_main_retail_diff", "cum_mrs"],
) -> float:
    if not series.points:
        return 0.0
    point = series.points[-1]
    if sort_by == "cum_main_flow":
        return point.cum_main_flow
    if sort_by == "cum_main_retail_diff":
        return point.cum_main_retail_diff
    return point.cum_mrs


def compute_cumulative_series(
    daily_data: list[dict[str, Any]],
    sort_by: Literal["cum_main_flow", "cum_main_retail_diff", "cum_mrs"] = "cum_main_flow",
    ascending: bool = False,
) -> list[CumulativeSeries]:
    """
    计算多板块累计曲线

    参数：
        daily_data: 每日快照列表，每项为 {trade_date, items: [{code, name, type, amount, pct, super_inflow, big_inflow, small_inflow, ...}]}
        sort_by: 排序字段
        ascending: 升序/降序
    返回：
        按排序字段排序的累计曲线列表
    """
    by_date = _group_snapshots_by_date(daily_data)
    dates = sorted(by_date)
    if not dates:
        return []

    results: list[CumulativeSeries] = []
    for code in _cumulative_codes(by_date):
        observations = _collect_code_history(by_date, dates, code)
        if not observations:
            continue
        points = _build_cumulative_points(observations)
        results.append(
            _build_cumulative_series(code, observations, points, by_date, dates)
        )

    results.sort(
        key=lambda series: _cumulative_sort_value(series, sort_by),
        reverse=not ascending,
    )
    return results


# ─────────────────────────────────────────────────────────────
# 输出格式化（用于 AI 智能体 / Dify）
# ─────────────────────────────────────────────────────────────

def to_ai_summary(radar: MainForceRadar) -> dict[str, Any]:
    """
    将雷达输出转换为 AI 智能体可读的标准化 JSON
    用于 Dify / 复盘系统的结构化输入
    """
    return {
        "board_name": radar.board_name,
        "trade_date": radar.trade_date,

        "【资金状态】": radar.interpretation.fund_state.value,

        "【资金规模-一级】": {
            "主力净流入": f"{radar.primary.main_flow:.2f}亿",
            "散户净流入": f"{radar.primary.retail_flow:.2f}亿",
            "成交额": f"{radar.primary.amount:.2f}亿",
            "涨跌幅": f"{radar.primary.pct:+.2f}%",
        },

        "【主散资金差-二级】": {
            "MAIN_RETAIL_DIFF": f"{radar.derived.main_retail_diff:.2f}亿",
            "MRS": f"{radar.derived.mrs:.2f}",
            "indicator_type": "derived",
            "intent_flag": "NOT_REAL_INTENT",
        },

        "【时间序列-三级】": {
            "MRS_3D均值": f"{radar.temporal.mrs_3d_avg:.2f}",
            "MRS_5D均值": f"{radar.temporal.mrs_5d_avg:.2f}",
            "MRS趋势": radar.temporal.mrs_trend,
            "资金持续性": radar.temporal.continuity,
            "主力3日净流入": f"{radar.temporal.flow_3d_sum:.2f}亿",
        },

        "【关系指标-四级】": {
            "价量资金关系": radar.relational.price_money_relation.value,
            "量能状态": radar.relational.volume_state.value,
            "成交额环比": f"{radar.relational.amount_change_pct:+.1f}%",
        },

        "【规模矩阵】": {
            "绝对规模": radar.scale_level.value,
            "相对强度": radar.strength_level.value,
            "矩阵判定": radar.scale_matrix_result,
        },

        "【综合判断-五级】": {
            "资金状态": radar.interpretation.fund_state.value,
            "可信度": radar.interpretation.confidence.value,
            "AI解读": radar.interpretation.ai_interpretation,
            "证据列表": [
                {"field": e.field, "value": e.value, "说明": e.description}
                for e in radar.interpretation.evidence
            ],
            "警示信号": list(radar.interpretation.warnings),
        },

        "【元数据】": {
            "version": radar.version,
            "indicator_type": "behavior_signal",
            "intent_flag": "NOT_REAL_INTENT",
            "constitution_compliant": radar.constitution_compliant,
        }
    }


def to_cumulative_summary(series: CumulativeSeries) -> dict[str, Any]:
    """将累计曲线输出为可序列化的字典"""
    return {
        "board_code": series.board_code,
        "board_name": series.board_name,
        "board_type": series.board_type,
        "total_main_flow": series.total_main_flow,
        "total_mrs_avg": series.total_mrs_avg,
        "total_mrs_max": series.total_mrs_max,
        "total_mrs_min": series.total_mrs_min,
        "peak_date": series.peak_date,
        "valley_date": series.valley_date,
        "points": [
            {
                "date": p.date,
                "cum_main_flow": p.cum_main_flow,
                "cum_retail_flow": p.cum_retail_flow,
                "cum_amount": p.cum_amount,
                "cum_main_retail_diff": p.cum_main_retail_diff,
                "cum_mrs": p.cum_mrs,
            }
            for p in series.points
        ],
    }
