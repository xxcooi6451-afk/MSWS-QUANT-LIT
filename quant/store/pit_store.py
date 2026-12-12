"""quant/store/pit_store.py

P0-03 PIT（Point-In-Time）持久化层（IFC-R3 §2 / P0 实施文档 §3）。

PIT 语义：
  observation_time  →  事件实际发生时间（如财报披露日期）
  announcement_time →  信息公开时间（如公告发布时间）
  available_time   →  数据可被回测引擎使用的时间（IFC §2.1 主排序键）
  ingestion_time   →  数据入库时间（用于同时间戳版本排序）

查询原则（V2.1-P0 任务书 §4.2 / 裁决附注）：
  SELECT * FROM pit_record
   WHERE entity_id = ?
     AND observation_time = ?
     AND available_time <= ?
     AND (announcement_time IS NULL
          OR announcement_time = ''
          OR announcement_time <= ?)   -- 双条件可见性：available 且（非空）announcement
  ORDER BY announcement_time DESC,     -- 可见版本中按公告最新
           version DESC,               -- 同公告时间按 version
           ingestion_time DESC         -- ingestion 仅稳定 tie-break
  LIMIT 1
  （禁止 max(version) 单独作为选择逻辑）

as_of > simulation_time → 抛 PITViolation（任务书 §4.2 as_of 铁律；
具体实现抛其子类 DataLookAheadError，不得 min(as_of, simulation_time) 静默修正）。
"""
import json
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime
from datetime import time as dtime
from typing import Any, Protocol

from ..db import init_all, now_shanghai
from ..exceptions import DataLookAheadError, PITViolation


class PITDatasetView:
    """PIT 数据集视图（兼容层，原 quant.data_view.PITDatasetView）。

    提供简单的 as_of 合法性检查：as_of 不得晚于 simulation_time。
    """

    def __init__(self, records: list[object]) -> None:
        self._records = records

    def check_as_of(self, as_of: str, simulation_time: str) -> None:
        """检查 as_of 是否晚于 simulation_time。

        Args:
            as_of: 查询时间点
            simulation_time: 模拟/回测时间点

        Raises:
            DataLookAheadError: 如果 as_of > simulation_time
        """
        if as_of > simulation_time:
            raise DataLookAheadError(
                f"as_of={as_of} exceeds simulation_time={simulation_time}"
            )


class TradingCalendar(Protocol):
    """PIT 可用时间派生所需的最小交易日历接口。"""

    def is_trading_day(self, day: date) -> bool: ...
    def next_trading_day(self, day: date) -> date: ...


# ── PIT Record 模型 ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PITRecord:
    """单条 Point-In-Time 记录（IFC §2.1）。"""
    record_id: str
    entity_id: str                       # 如股票代码、分红事件 ID
    observation_time: str                 # 事件发生时间（财报日 / 分红登记日）
    announcement_time: str                 # 信息公开时间
    available_time: str                   # 可用于回测的最早时间（IFC 主排序键）
    ingestion_time: str                   # 数据入库时间
    value_json: str                      # JSON 序列化的值
    version: int = 1
    supersedes: str | None = None        # 上一版本 record_id
    is_correction: bool = False          # 是否为更正数据
    source_id: str | None = None         # 原始数据源 ID
    confidence: float | None = None      # 数据可信度 0~1

    def __getitem__(self, key: str) -> Any:
        """dict 风格只读访问（PR-05b 契约测试兼容）。
        'value' 特殊映射为 value_json 反序列化结果；其余键走字段。"""
        if key == 'value':
            return json.loads(self.value_json) if self.value_json else None
        return getattr(self, key)


# ── PITStore ──────────────────────────────────────────────────────────────────

class PITStore:
    """PIT 记录持久化（SQLite 实现）。

    PR-S3-WAL: __init__ 委托 init_all() —— 与 SnapshotStore 行为一致。
    """

    def __init__(self, db_path: str, calendar: TradingCalendar | None = None):
        self.db_path = db_path
        # PR-05b：交易日历（可选注入）。有 announcement_time 而缺 available_time 的
        # 记录在 append 时须经日历派生；无日历则抛 PITViolation（拒绝猜测）。
        self.calendar = calendar
        init_all(self.db_path)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def append_revision(self, record: dict[str, Any]) -> str:
        """PR-05b 兼容层：接受 dict，落库前自动补字段。

        兼容：
          - dict → PITRecord 转换（自动生成 record_id）
          - value/record_id 缺失自动补齐
          - available_time 缺省时用 announcement_time 兜底（因为 DDL NOT NULL）

        Returns:
            写入后的 record_id（用于回写 supersedes 链）。
        """
        # 0. PR-05b 门径：available_time 派生/拒绝猜测（Finding-1 修复）
        record = normalize_record_available_time(
            record, calendar=getattr(self, 'calendar', None))
        return self.insert(self._assemble_record(record))

    def append_revisions(self, records: list[dict[str, Any]]) -> int:
        """F-1 批量入口：等价于逐条 append_revision 的语义，单事务批量落库。

        与逐条调用 append_revision 的语义差异（刻意设计）：
          - 全部先执行 normalize（任一记录需派生而无日历 → 整体抛 PITViolation，
            零写入，不产生半回填状态）；
          - 落库走单事务 insert_bulk 路径（重复 record_id 跳过，不报错）；
          - record_id 的回写顺序与输入一致，返回值为「实际写入条数」
            （record_id 本身由各条记录字段决定，通过 query 可查）。

        Args:
            records: dict 列表（与 append_revision 入参同构）。

        Returns:
            实际插入的行数（重复 record_id 不计）。
        """
        cal = getattr(self, 'calendar', None)
        recs = [self._assemble_record(
            normalize_record_available_time(r, calendar=cal)) for r in records]
        return self.insert_bulk(recs)

    def _assemble_record(self, record: dict[str, Any]) -> "PITRecord":
        """dict → PITRecord 装配（append_revision / append_revisions 共用）。

        调用前必须已执行 normalize_record_available_time。
        """
        d = dict(record)
        if not d.get('record_id'):
            import uuid
            d['record_id'] = 'PR-' + uuid.uuid4().hex[:12]

        # 2. value_json 处理（value dict/标量 → JSON 字符串）
        if 'value_json' not in d and 'value' in d:
            import json as _json
            v = d['value']
            d['value_json'] = _json.dumps(v, ensure_ascii=False)

        # 3. ingestion_time 缺省用 observation_time 兜底
        if not d.get('ingestion_time'):
            d['ingestion_time'] = d.get('observation_time') or now_shanghai()

        # 4. announcement_time 兜底（DDL NOT NULL）
        d.setdefault('announcement_time', d.get('announcement_time') or '')

        # 4b. F-2：时间戳格式归一（字典序比较一致性；空值豁免）
        #     observation_time 不做归一——它是日期等值键（'YYYY-MM-DD'）。
        for k in ('announcement_time', 'available_time', 'ingestion_time'):
            if d.get(k):
                d[k] = _canon_ts(d[k])

        # 5. available_time 兜底（DDL NOT NULL）
        # 注意：normalize_record_available_time 已先行处理——
        #   - 显式 available_time：保持不变；
        #   - 有 announcement 无 available：已派生或已抛 PITViolation（拒绝猜测）；
        #   能走到这里的只剩 REALTIME（announcement 空）记录，
        #   用 observation_time 补齐以满足 DDL NOT NULL，语义=立即可见。
        if not d.get('available_time'):
            d['available_time'] = d.get('announcement_time') or d.get('observation_time')

        # 6. 构造 PITRecord（frozen dataclass：用 fields 构造）
        return PITRecord(
            record_id=d['record_id'],
            entity_id=d['entity_id'],
            observation_time=d['observation_time'],
            announcement_time=d.get('announcement_time') or '',
            available_time=d.get('available_time') or '',
            ingestion_time=d['ingestion_time'],
            value_json=d.get('value_json', '{}'),
            version=int(d.get('version', 1)),
            supersedes=d.get('supersedes'),
            is_correction=bool(d.get('is_correction', False)),
            source_id=d.get('source_id'),
            confidence=d.get('confidence'),
        )

    def insert(self, record: PITRecord) -> str:
        """写入单条 PIT 记录（幂等：同一 record_id 重复写入被 PRIMARY KEY 拦截）。"""
        conn = self._connect()
        try:
            conn.execute(
                "INSERT OR IGNORE INTO pit_record "
                "(record_id, entity_id, observation_time, announcement_time,"
                " available_time, ingestion_time, value_json, version,"
                " supersedes, is_correction, source_id, confidence) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (record.record_id,
                 record.entity_id,
                 record.observation_time,
                 record.announcement_time,
                 record.available_time,
                 record.ingestion_time,
                 record.value_json,
                 record.version,
                 record.supersedes,
                 1 if record.is_correction else 0,
                 record.source_id,
                 record.confidence))
            conn.commit()
            return record.record_id
        finally:
            conn.close()

    def insert_bulk(self, records: list[PITRecord]) -> int:
        """批量写入（用于财报/公告批量导入）。"""
        conn = self._connect()
        inserted = 0
        try:
            conn.execute("BEGIN")
            for rec in records:
                try:
                    conn.execute(
                        "INSERT INTO pit_record "
                        "(record_id, entity_id, observation_time, announcement_time,"
                        " available_time, ingestion_time, value_json, version,"
                        " supersedes, is_correction, source_id, confidence) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (rec.record_id, rec.entity_id, rec.observation_time,
                         rec.announcement_time, rec.available_time, rec.ingestion_time,
                         rec.value_json, rec.version, rec.supersedes,
                         1 if rec.is_correction else 0,
                         rec.source_id, rec.confidence))
                    inserted += 1
                except sqlite3.IntegrityError:
                    pass  # 已存在，跳过
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        else:
            return inserted
        finally:
            conn.close()

    def query(self,
              entity_id: str,
              observation_time: str,
              as_of: str,
              simulation_time: str = "") -> PITRecord | None:
        """PIT 查询（IFC §2.1 语义）。

        Args:
            entity_id: 标的 ID
            observation_time: 事件发生时间
            as_of: 查询截止时间（即 simulation_time）。
                向后兼容：simulation_time 缺省时取 as_of（PR-05b）。
            simulation_time: 当前模拟时间（默认 "" → 与 as_of 相同，
                即天然不开启越界检查；旧调用方/测试可用）

        Returns:
            最新版本的 PITRecord（available_time <= as_of）

        Raises:
            PITViolation: as_of > simulation_time（任务书 §4.2 铁律，
                实际抛出其子类 DataLookAheadError，不可降级、不可静默截断）
        """
        # PR-05b 兼容：simulation_time 缺省时使用 as_of（不开启越界检查）
        # F-2：比较前归一时间戳格式（与写入侧装配一致）
        as_of = _canon_ts(as_of)
        simulation_time = _canon_ts(simulation_time) if simulation_time else as_of

        if as_of > simulation_time:
            raise DataLookAheadError(
                f"as_of={as_of} > simulation_time={simulation_time}，"
                " 数据查询越界（IFC §2.2：禁止静默截断）"
            )

        conn = self._connect()
        try:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                """SELECT * FROM pit_record
                   WHERE entity_id = ?
                     AND observation_time = ?
                     AND (available_time <= ? OR REPLACE(available_time,'T',' ') <= ?)
                     AND (announcement_time IS NULL
                          OR announcement_time = ''
                          OR announcement_time <= ?
                          OR REPLACE(announcement_time,'T',' ') <= ?)
                   ORDER BY REPLACE(announcement_time,'T',' ') DESC,
                            version DESC,
                            ingestion_time DESC
                   LIMIT 1""",
                (entity_id, observation_time, as_of, as_of, as_of, as_of)).fetchone()
            if row is None:
                return None
            return _row_to_record(row)
        finally:
            conn.close()

    def query_range(self,
                    entity_id: str,
                    start_observation: str,
                    end_observation: str,
                    as_of: str,
                    simulation_time: str) -> list[PITRecord]:
        """区间查询：某标的所有 observation_time 在 [start, end] 内的 PIT 记录。"""
        as_of = _canon_ts(as_of)
        simulation_time = _canon_ts(simulation_time)
        if as_of > simulation_time:
            raise DataLookAheadError(
                f"as_of={as_of} > simulation_time={simulation_time}"
            )
        conn = self._connect()
        try:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """SELECT * FROM pit_record
                   WHERE entity_id = ?
                     AND observation_time >= ?
                     AND observation_time <= ?
                     AND (available_time <= ? OR REPLACE(available_time,'T',' ') <= ?)
                     AND (announcement_time IS NULL
                          OR announcement_time = ''
                          OR announcement_time <= ?
                          OR REPLACE(announcement_time,'T',' ') <= ?)
                   ORDER BY observation_time ASC,
                            REPLACE(announcement_time,'T',' ') DESC,
                            version DESC,
                            ingestion_time DESC""",
                (entity_id, start_observation, end_observation, as_of, as_of, as_of, as_of)).fetchall()
            return [_row_to_record(r) for r in rows]
        finally:
            conn.close()

    def get_latest(self, entity_id: str, as_of: str, simulation_time: str) -> PITRecord | None:
        """查询某标的在 as_of 时刻的最新版本（不限制 observation_time）。"""
        as_of = _canon_ts(as_of)
        simulation_time = _canon_ts(simulation_time)
        if as_of > simulation_time:
            raise DataLookAheadError(
                f"as_of={as_of} > simulation_time={simulation_time}"
            )
        conn = self._connect()
        try:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                """SELECT * FROM pit_record
                   WHERE entity_id = ?
                     AND (available_time <= ? OR REPLACE(available_time,'T',' ') <= ?)
                     AND (announcement_time IS NULL
                          OR announcement_time = ''
                          OR announcement_time <= ?
                          OR REPLACE(announcement_time,'T',' ') <= ?)
                   ORDER BY REPLACE(announcement_time,'T',' ') DESC,
                            version DESC,
                            ingestion_time DESC
                   LIMIT 1""",
                (entity_id, as_of, as_of, as_of, as_of)).fetchone()
            return _row_to_record(row) if row else None
        finally:
            conn.close()


# ── 模块级便捷入口（任务书 §4.2 对外稳定接口） ─────────────────────────────────

def pit_query(entity_id: str,
              observation_time: str,
              as_of: str,
              *,
              simulation_time: str | None = None,
              store: "PITStore | None" = None,
              db_path: str | None = None) -> PITRecord | None:
    """便捷 PIT 查询入口：与 PITStore.query 同一套可见性/排序规则。

    - store 与 db_path 至少给一个（优先使用 store）。
    - simulation_time 缺省时取 as_of（即天然不满足 as_of > simulation_time，
      不产生越界；引擎侧请显式传入 simulation_time 以启用越界检查）。
    """
    if store is None:
        if db_path is None:
            raise PITViolation(
                "pit_query 需要 store 或 db_path 之一（禁止隐式全局库）"
            )
        store = PITStore(db_path)
    if simulation_time is None:
        simulation_time = as_of
    return store.query(entity_id, observation_time, as_of, simulation_time)


# ── 辅助 ─────────────────────────────────────────────────────────────────────

def _row_to_record(row: sqlite3.Row) -> PITRecord:
    return PITRecord(
        record_id=row["record_id"],
        entity_id=row["entity_id"],
        observation_time=row["observation_time"],
        announcement_time=row["announcement_time"],
        available_time=row["available_time"],
        ingestion_time=row["ingestion_time"],
        value_json=row["value_json"],
        version=row["version"],
        supersedes=row["supersedes"],
        is_correction=bool(row["is_correction"]),
        source_id=row["source_id"],
        confidence=row["confidence"],
    )


# ── 数据类型校验策略 ─────────────────────────────────────────────────────────

class DataTypePolicy:
    """P0 实施文档 §3.3：按数据类型配置校验规则。"""

    # 财报/公告类：严格偏序
    FINANCIAL_REPORT = "financial_report"
    # 行情/宏观实时类：仅要求 available_time
    REALTIME = "realtime"
    # 分红/公告类
    CORPORATE_ACTION = "corporate_action"

    def __init__(self, policy_type: str = FINANCIAL_REPORT):
        self.policy_type = policy_type

    def validate(self, record: PITRecord) -> None:
        """校验 PIT record 是否满足策略要求。

        规则：
          - FINANCIAL_REPORT: observation <= announcement <= available
          - REALTIME: available_time 必填
          - CORPORATE_ACTION: observation <= announcement <= available
        """
        if self.policy_type == self.REALTIME:
            if not record.available_time:
                raise PITViolation(
                    f"REALTIME 数据缺少 available_time（record_id={record.record_id}）"
                )
            return

        # 财报/公告类：observation <= announcement <= available
        if not (record.observation_time <= record.announcement_time <= record.available_time):
            raise PITViolation(
                f"时间偏序违规: observation={record.observation_time} "
                f"announcement={record.announcement_time} "
                f"available={record.available_time} "
                f"(record_id={record.record_id})"
            )

        if not record.announcement_time:
            raise PITViolation(
                f"announcement_time 为空（record_id={record.record_id}）"
            )
        if not record.source_id:
            raise PITViolation(
                f"source_id 为空（record_id={record.record_id}）"
            )
        if record.version < 1:
            raise PITViolation(
                f"version={record.version} < 1（record_id={record.record_id}）"
            )


# ── Available-Time 门径（PR-05b / EXEC-03 修订① / 审计 Finding-1）─────────────
#
# 业务规则（任务书 §4.2/§17）：
#   - 时段内（09:30~15:00）公告 → 当日 15:00 可用
#   - 收盘后（≥ 15:00）/ 非交易日公告 → 下一交易日 09:00 可用
#   - REALTIME（双空 announcement 与 available）→ 直接当作已可用
#   - 有 announcement_time 但缺 calendar → 拒绝派生（PITViolation），
#     严禁猜测（"不许把数据的活路堵死"——但也不许猜）。

# 交易时段常量（A 股，北京时间；PR-05b 规范片段）
SESSION_OPEN = dtime(9, 30)
SESSION_CLOSE = dtime(15, 0)
INTRADAY_AVAILABLE = dtime(15, 0)      # 时段内公告 → 当日 15:00 后可得
NEXT_DAY_AVAILABLE = dtime(9, 0)       # 收盘后/非交易日 → 次一交易日 09:00 可得


def _to_dt(value: str | datetime) -> datetime:
    """'YYYY-MM-DD HH:MM:SS' / 'YYYY-MM-DDTHH:MM:SS' / datetime → datetime。"""
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value).replace('T', ' ').split('.')[0])


def _canon_ts(value: str) -> str:
    """F-2：时间戳格式归一化 → 'YYYY-MM-DD HH:MM:SS'。

    可见性门径依赖 ISO 字符串字典序比较；'T' 分隔 / 小数秒等异构
    格式会破坏排序一致性，必须在写入与比较两侧统一。
    None / '' 原样返回（REALTIME 豁免语义）。
    """
    if value == '':
        return value
    return _to_dt(value).isoformat(sep=' ')


def derive_available_time(
    announcement_time: str | None, calendar: TradingCalendar
) -> datetime | None:
    """按公告时间 + 交易日历派生 available_time（datetime）。

    calendar 需实现 is_trading_day(date)->bool 与 next_trading_day(date)->date。
    规则见模块 docstring。announcement_time 为 None/空 → 返回 None（REALTIME 豁免）。
    """
    if announcement_time is None or announcement_time == '':
        return None
        return None
    ann = _to_dt(announcement_time)
    if SESSION_OPEN <= ann.time() < SESSION_CLOSE and calendar.is_trading_day(ann.date()):
        return datetime.combine(ann.date(), INTRADAY_AVAILABLE)
    nxt = calendar.next_trading_day(ann.date())
    return datetime.combine(nxt, NEXT_DAY_AVAILABLE)


def normalize_record_available_time(
    record: dict[str, Any], calendar: TradingCalendar | None = None
) -> dict[str, Any]:
    """append 路径调用：为缺 available_time 的非 REALTIME 记录派生。

    - REALTIME（双空）：原样返回（豁免）。
    - 有 announcement、缺 available：有日历 → 派生补全；无日历 → PITViolation。
    - 已有 available：原样返回（显式值优先于派生）。
    不修改入参 dict：内部先浅拷贝，返回新字典（附带补全的 available_time）。
    """
    ann = record.get('announcement_time')
    avail = record.get('available_time')
    if avail not in (None, ''):
        return record
    if ann in (None, ''):
        return record                      # REALTIME 豁免
    if calendar is None:
        raise PITViolation(
            'available_time 缺失且无交易日历，拒绝猜测派生（IFC-EXEC §17）：%r'
            % {k: record.get(k) for k in ('entity_id', 'observation_time', 'announcement_time')})
    out = dict(record)
    available = derive_available_time(ann, calendar)
    if available is None:
        raise PITViolation("available_time 派生结果为空，拒绝猜测")
    out['available_time'] = available.isoformat(sep=' ')
    return out


# ---- 可见性 SQL（query / query_range / get_latest 三处均已内联，F-2 起为
# REPLACE(col,'T',' ') <= as_of 的归一比较形态；原 _VISIBLE_GATE_SQL 常亮
# 自 F-2 起与现实语义漂移，故在 F-3 清理中删除，仅以注释记载设计意图） ----
# 双门径：
#   AND available 空 OR available <= as_of
#   AND announcement 空 OR announcement <= as_of
# query_range 排序保持 observation ASC 为先（PR-05 不变）。
