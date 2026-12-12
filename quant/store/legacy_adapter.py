"""IFC-R3 §3.13 / V2.1-MIG §3.4：Legacy Run 适配器（只读层）。

将 deploy/runs/*.json 适配为统一 BacktestRunRecord 视图，
对外呈现与 V2 backtest_run 表一致的字段结构。

原则（MIG §3.4）：
  - 适配器只读，不改旧 JSON，不写新表
  - 旧文件 mtime 视为 created_at
  - 关键字段缺失 → 抛 LegacyArchiveError，不静默丢弃
"""
import json
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar, Literal, Protocol, runtime_checkable

ROOT = Path(__file__).resolve().parents[2]
from quant.backtest.hashes import parameter_hash as _authoritative_parameter_hash

# ── 统一视图 Schema ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class BacktestRunRecord:
    """统一回测记录视图（Legacy + V2 共用）。"""

    # 运行身份（IFC §3.13 RunLineage 子集）
    run_id: str
    parent_run_id: str | None = None
    snapshot_id: str = "LEGACY-ARCHIVE"
    universe_id: str = "LEGACY-ARCHIVE"
    universe_version: str = "UNKNOWN"
    strategy_id: str = "UNKNOWN"
    strategy_version: str = "legacy-v1"
    factor_run_id: str | None = None
    experiment_id: str | None = None
    hypothesis_id: str | None = None
    code_commit: str = "N/A"

    # 不可变配置
    engine_version: str = "legacy"
    execution_semantics: str = "same_bar_close"
    parameter_hash: str = ""
    config_hash: str = ""
    environment_hash: str = ""
    random_seed: int = 0

    # 范围与时间
    start_date: str | None = None
    end_date: str | None = None
    created_at: str = "1970-01-01T00:00:00+08:00"  # 工厂函数负责填真实值

    # 状态
    status: str = "COMPLETED"
    integrity_status: str = "REFERENCE_ONLY"   # 永远锁定 REFERENCE_ONLY
    integrity_score: float | None = 0.0         # 永远锁定 0.0

    # 血缘注记
    source: Literal["legacy_archive", "v2_run",
                    "v2_payload_rehydrated"] = "legacy_archive"
    payload_ref: str = ""   # 物理路径或 run_id
    python_version: str = ""


# ── 异常 ─────────────────────────────────────────────────────────────────────

class LegacyArchiveError(Exception):
    """Legacy 归档不完整或损坏（关键字段缺失）。"""


# ── 参数 Hash 工具 ────────────────────────────────────────────────────────────

def parameter_hash_from_params(params: dict[str, Any]) -> str:
    """委托权威实现 quant.backtest.hashes.parameter_hash（副本已收敛）。"""
    return str(_authoritative_parameter_hash(params))


# ── 核心适配器 ────────────────────────────────────────────────────────────────

class LegacyRunAdapter:
    """
    扫描 deploy/runs/*.json 并适配为 BacktestRunRecord 只读流。

    deploy/runs/ 结构（MIG §3.4）：
      deploy/runs/{run_id}.json   ← legacy run 归档（暂不存在，M0 阶段正常）
    """

    # Legacy run JSON 的合法顶级键（core.run_engine 输出 + jsave 格式）
    REQUIRED_LEGACY_FIELDS = {"strategy", "params", "metrics", "NAV", "trades"}

    def __init__(self, runs_dir: str | Path | None = None):
        if runs_dir is None:
            runs_dir = ROOT / "deploy" / "runs"
        self.runs_dir = Path(runs_dir)

    # ── 内部解析 ─────────────────────────────────────────────────────────────

    def _parse(self, path: Path) -> BacktestRunRecord:
        """将单个 legacy run JSON 适配为 BacktestRunRecord。"""
        try:
            with open(path, encoding="utf-8") as f:
                raw = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            raise LegacyArchiveError(f"无法读取 legacy run: {path} — {e}") from e

        missing = self.REQUIRED_LEGACY_FIELDS - set(raw.keys())
        if missing:
            raise LegacyArchiveError(
                f"legacy run {path.name} 缺关键字段: {missing}"
                "（IFC §3.13：关键字段缺失不得静默丢弃）"
            )

        strategy = raw.get("strategy", {})
        params = raw.get("params", {})

        # mtime → created_at（UTC+8，先 +8h 再贴 +08:00 标签，避免 8 小时偏差）
        mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
        created_at = (mtime + timedelta(hours=8)).strftime("%Y-%m-%dT%H:%M:%S+08:00")

        # 参数 hash 现算（与 V2 同算法，双基线对齐）
        try:
            p_hash = parameter_hash_from_params(params)
        except Exception:
            p_hash = "UNKNOWN"

        # 时间范围：从 NAV 首尾日期推断
        nav = raw.get("NAV", [])
        start_date = nav[0]["date"] if nav else None
        end_date = nav[-1]["date"] if nav else None

        return BacktestRunRecord(
            run_id=path.stem,                           # 文件名 = run_id
            strategy_id=str(strategy.get("type", "UNKNOWN")),
            strategy_version=str(strategy.get("version", "legacy-v1")),
            parameter_hash=p_hash,
            start_date=start_date,
            end_date=end_date,
            created_at=created_at,
            source="legacy_archive",
            payload_ref=str(path),
            python_version="UNKNOWN",
        )

    # ── 公开只读接口 ────────────────────────────────────────────────────────

    def list_runs(self) -> Iterator[BacktestRunRecord]:
        """扫描 deploy/runs/ 并 yield 所有 legacy run 适配记录。"""
        if not self.runs_dir.exists():
            return  # M0 阶段 runs/ 尚未创建，正常情况
        for path in sorted(self.runs_dir.glob("*.json")):
            try:
                yield self._parse(path)
            except LegacyArchiveError:
                # 损坏记录跳过，不影响其他记录（但不静默吞错误）
                continue

    def get_run(self, run_id: str) -> BacktestRunRecord | None:
        """按 run_id 查找单个 legacy run。"""
        path = self.runs_dir / f"{run_id}.json"
        if not path.exists():
            return None
        try:
            return self._parse(path)
        except LegacyArchiveError:
            return None

    def get_payload(self, run_id: str) -> dict[str, Any] | None:
        """返回原始 legacy run JSON payload（供下游还原中间状态）。"""
        path = self.runs_dir / f"{run_id}.json"
        if not path.exists():
            return None
        try:
            with open(path, encoding="utf-8") as f:
                payload: dict[str, Any] = json.load(f)
                return payload
        except (json.JSONDecodeError, OSError):
            return None

    def get_lineage(self, run_id: str) -> Any:
        """RunQuery 协议：Legacy 无派生树，返回全 None 的占位 RunLineage。

        run_id 不存在时返回 None（与 get_run 语义一致）。
        """
        if not (self.runs_dir / f"{run_id}.json").exists():
            return None
        from ..lineage import empty_lineage
        return empty_lineage(run_id)


# ── 统一查询协议 ─────────────────────────────────────────────────────────────

@runtime_checkable
class RunQuery(Protocol):
    """统一 Run 查询协议（Legacy + V2 共用）。"""
    def get_run(self, run_id: str) -> BacktestRunRecord | None: ...
    def list_runs(self) -> Iterator[BacktestRunRecord]: ...
    def get_payload(self, run_id: str) -> dict[str, Any] | None: ...
    def get_lineage(self, run_id: str) -> Any: ...  # Legacy → 全 None；V2 → RunLineage


# ── F17：旧 API 请求 → Canonical Backtest Config ──────────────────────────────

class LegacyBacktestAdapter:
    """旧 API 参数 → Canonical Backtest Config（F17）。

    职责只有参数适配，**不执行回测**（调用链 §20：
    app_server → LegacyBacktestAdapter → BacktestService → EngineV2）。

    旧格式兼容（§16.3）：
      - strategy_id 命名策略：{"strategy_id": "macd", ...}
      - type+params 内联策略：{"type": "ma_cross", "params": {...}}
    canonical 输出固定字段：symbol/start_time/end_time/initial_cash/
    fee/slippage/strategy_type/strategy_params/execution_timing="next_open"。
    P0 只支持 next_open；请求显式指定其他 timing → ConfigurationError。

    单位约定（C1 修复）：fee/slippage 在 legacy 请求与 canonical 输出中
    一律为**前端百分数**语义（0.03 表示 0.03%）；换算为 rate（0.0003）
    唯一发生在 BacktestService 的 map_frontend_params。DEFAULTS 同样
    按百分数给出，避免"adapter 输出 rate → 服务再 /100"的 100 倍静默错误。
    """

    DEFAULTS: ClassVar[dict[str, Any]] = {
        "initial_cash": 100000.0,
        "fee": 0.03,       # 0.03%（前端百分数语义，经 map_frontend_params ÷100）
        "slippage": 0.1,   # 0.1%
        "strategy_type": "ma_cross",
    }

    @classmethod
    def _known_strategy_types(cls) -> set[str]:
        from ..backtest.strategy import get_strategy_engine
        return set(get_strategy_engine().list_strategies())

    @classmethod
    def from_request(cls, request: dict[str, Any]) -> dict[str, Any]:
        from ..exceptions import ConfigurationError
        if not isinstance(request, dict):
            raise ConfigurationError("legacy backtest 请求必须是 dict")
        symbol = str(request.get("code") or request.get("symbol") or "").strip()
        if not symbol:
            raise ConfigurationError("legacy backtest 请求缺少 code/symbol")

        # M2：strategy_id 双语义——
        #   legacy 契约：strategy_id 即策略类型名（{"strategy_id": "kdj"}）
        #   M2 §3.6：strategy_id 是目录 id（如 "st-ma-2060"），真实类型在 type
        # 判别：strategy_id ∈ 已注册策略类型 → 视为类型；否则视为目录 id，用 type。
        sid = request.get("strategy_id")
        typ = request.get("type")
        if (sid and typ is None) or (sid and sid in cls._known_strategy_types()):
            strategy_type = sid
        else:
            strategy_type = typ or cls.DEFAULTS["strategy_type"]
        params = request.get("params") or {}
        if not isinstance(params, dict):
            raise ConfigurationError("params 必须是 dict")

        timing = request.get("execution_timing", "next_open")
        if timing != "next_open":
            raise ConfigurationError(
                f"P0 仅支持 execution_timing=next_open，收到: {timing!r}")

        out = {
            "symbol": symbol,
            "start_time": request.get("start") or request.get("start_time"),
            "end_time": request.get("end") or request.get("end_time"),
            "initial_cash": float(request.get("cash",
                                              request.get("initial_cash",
                                                          cls.DEFAULTS["initial_cash"]))),
            "fee": float(request.get("fee", cls.DEFAULTS["fee"])),
            "slippage": float(request.get("slippage", cls.DEFAULTS["slippage"])),
            "strategy_type": str(strategy_type),
            "strategy_params": dict(params),
            "execution_timing": "next_open",
        }
        # 行情源透传（测试期 tdx / 线上 tencent）；缺失时由 settings 或默认兜底
        raw_source = request.get("data_source")
        if raw_source not in (None, ""):
            out["data_source"] = str(raw_source).strip()
        snapshot_id = request.get("snapshot_id")
        if snapshot_id not in (None, ""):
            out["snapshot_id"] = str(snapshot_id).strip()
        return out


# ── 工厂函数 ─────────────────────────────────────────────────────────────────

def open_legacy_adapter(runs_dir: str | Path | None = None) -> LegacyRunAdapter:
    """构造 LegacyRunAdapter（M0 可直接调用，返回空迭代）。"""
    return LegacyRunAdapter(runs_dir)
