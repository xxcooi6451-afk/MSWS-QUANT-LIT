"""POST route handlers for automatic factor mining."""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import threading
import uuid
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from quant.common.runtime_profile import worker_count
from quant.factors.lifecycle import LifecycleApproval, LifecycleTransitionError
from quant.services.factor_mining import (
    TaskCancelled,
    TaskStateError,
    get_default_task_manager,
    mine_generated_factors_async,
)
from quant.services.research_run import get_default_research_run_service

log = logging.getLogger(__name__)

#: 并发挖掘任务的硬上限，可用环境变量覆盖。
_MINING_SLOTS_ENV = "VIBE_MAX_CONCURRENT_MINING"
#: 联网/本地挖掘默认数据源（快照模式不受影响）。测试期默认 tdx，切回腾讯：
#: FACTOR_MINE_DATA_SOURCE=tencent 或请求体 data_source=tencent。
_MINING_DATA_SOURCE_ENV = "FACTOR_MINE_DATA_SOURCE"
_MINING_DATA_SOURCES = frozenset({"tdx", "tencent"})
_RAW_PANEL_FIELDS = (
    "open", "high", "low", "close", "volume", "vwap", "turnover",
)
_mining_slots_lock = threading.Lock()
_mining_slots: threading.BoundedSemaphore | None = None


def _mining_concurrency() -> int:
    """同时运行的挖掘任务数上限。

        请求参数本身已经被限幅（联网 3–5 个、快照 10–100 个标的，120–750 天），
    真正的稀缺资源是 CPU。交互模式默认只运行一个任务，其余任务排队；
    夜间独占机器时可通过环境变量显式提高并发。
    """
    raw = os.environ.get(_MINING_SLOTS_ENV)
    if raw is not None and raw.strip():
        try:
            value = int(raw.strip())
        except ValueError:
            value = 0
        if value > 0:
            return value
    return 1


def _mining_slot_pool() -> threading.BoundedSemaphore:
    global _mining_slots
    with _mining_slots_lock:
        if _mining_slots is None:
            _mining_slots = threading.BoundedSemaphore(_mining_concurrency())
            log.info(
                "[mining] max concurrent tasks = %d (override: %s)",
                _mining_concurrency(), _MINING_SLOTS_ENV)
        return _mining_slots


def _generation_progress_reporter(task_manager, task_id: str,
                                  start: float = 0.3, end: float = 0.95):
    """Map "generation g of N" onto the task progress range [start, end].

    Quantised so repeated generations with the same percentage do not rewrite
    the task (``update_task`` persists to disk when persistence is enabled).
    """
    state = {'value': -1.0}

    def report(generation, max_generations):
        task_manager.raise_if_cancelled(task_id)
        total = max(1, int(max_generations or 1))
        fraction = min(1.0, (int(generation) + 1) / total)
        value = round(start + (end - start) * fraction, 2)
        if value <= state['value']:
            return
        state['value'] = value
        task_manager.update_task(task_id, status='running', progress=value)

    return report


def _validated_dsl_expressions(request):
    """Bounded validation for user supplied DSL expressions."""
    raw = request.get('dsl_expressions') or []
    if not isinstance(raw, list):
        raise TypeError('dsl_expressions must be a list of strings')
    if len(raw) > 20:
        raise ValueError('dsl_expressions supports at most 20 expressions')
    expressions = []
    for item in raw:
        text = str(item or '').strip()
        if not text or len(text) > 500:
            raise ValueError('each dsl_expression must be 1-500 characters')
        expressions.append(text)
    return expressions


def _snapshot_request_mode(request):
    return any(
        name in request and request.get(name) is not None
        for name in ('snapshot_id', 'as_of', 'universe_id')
    )


def _validated_snapshot_identity(request, engine, snapshot_mode):
    if not snapshot_mode:
        return {}
    if engine not in ('gp_v2', 'research'):
        raise ValueError('快照挖掘仅支持 gp_v2 或 research')
    names = ('snapshot_id', 'as_of', 'universe_id')
    if not all(
        request.get(name) is not None and str(request.get(name)).strip()
        for name in names
    ):
        raise ValueError('snapshot_id/as_of/universe_id 必须同时提供')
    identity = {}
    for name in ('snapshot_id', 'universe_id'):
        value = str(request[name]).strip()
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}', value):
            raise ValueError(f'{name} 参数非法')
        identity[name] = value
    as_of = str(request['as_of']).strip()
    try:
        parsed_as_of = date.fromisoformat(as_of)
    except ValueError as exc:
        raise ValueError('as_of 必须是 YYYY-MM-DD') from exc
    if parsed_as_of.isoformat() != as_of:
        raise ValueError('as_of 必须是 YYYY-MM-DD')
    if parsed_as_of > date.today():
        raise ValueError('as_of 不能是未来日期')
    identity['as_of'] = as_of
    return identity


def _snapshot_universe_version(loader, snapshot_id, symbols, as_of):
    securities = loader.load_securities(snapshot_id)
    security_by_code = {str(item.get('code') or ''): item for item in securities}
    members = []
    for symbol in symbols:
        security = security_by_code.get(symbol)
        if security is None:
            raise ValueError(f'快照股票池缺少标的: {symbol}')
        listing_date = str(security.get('listing_date') or '').strip()
        delisting_date = str(security.get('delisting_date') or '').strip()
        if listing_date and date.fromisoformat(listing_date) > as_of:
            raise ValueError(f'股票池成员 {symbol} 在 as_of 时尚未上市')
        if delisting_date and date.fromisoformat(delisting_date) < as_of:
            raise ValueError(f'股票池成员 {symbol} 在 as_of 时已退市')
        members.append({
            'code': symbol,
            'listing_date': listing_date,
            'delisting_date': delisting_date,
        })
    payload = json.dumps(
        sorted(members, key=lambda item: item['code']),
        sort_keys=True, separators=(',', ':'), ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _group_snapshot_rows(records, symbols, start, as_of):
    grouped = {symbol: [] for symbol in symbols}
    for row in records:
        code = str(row.get('code') or row.get('symbol') or '')
        if code not in grouped:
            continue
        row_date = pd.Timestamp(row['date']).date()
        if row_date > as_of:
            raise ValueError('快照包含 as_of 之后的数据，已拒绝潜在未来函数')
        if row_date >= start:
            grouped[code].append(row)
    missing = [symbol for symbol, rows in grouped.items() if not rows]
    if missing:
        raise ValueError('快照缺少标的: ' + ', '.join(missing))
    return grouped


def _snapshot_data_provenance(
    snapshot, mining_request, universe_version, panel, forward_returns,
):
    from quant.common.reproducibility import frame_fingerprint, panel_fingerprint

    payload = {
        'snapshot_id': snapshot.snapshot_id,
        'snapshot_checksum': snapshot.checksum,
        'as_of': mining_request['as_of'],
        'universe_id': mining_request['universe_id'],
        'universe_version': universe_version,
        'universe_membership_hash': universe_version,
        'symbols': list(mining_request['symbols']),
        'panel_fingerprint': panel_fingerprint(panel),
        'forward_returns_fingerprint': frame_fingerprint(forward_returns),
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
    )
    return {
        **payload,
        'data_fingerprint': hashlib.sha256(canonical.encode('utf-8')).hexdigest(),
        'dataset_version': snapshot.dataset_version,
        'raw_fields': list(_RAW_PANEL_FIELDS),
        'validation_mode': 'panel_rank_ic',
        'rows': len(panel['close']),
        'start_date': panel['close'].index.min().date().isoformat(),
        'end_date': panel['close'].index.max().date().isoformat(),
    }


def _raw_symbol_series(frame, symbol, fields, require_raw, as_of):
    index = pd.DatetimeIndex(pd.to_datetime(frame['date'], errors='raise'))
    if require_raw and index.has_duplicates:
        raise ValueError(f'{symbol} 行情日期重复')
    if require_raw and as_of and (index > pd.Timestamp(as_of)).any():
        raise ValueError('行情包含 as_of 之后的数据')
    output = {}
    for field in fields:
        values = pd.to_numeric(frame[field], errors='raise')
        if require_raw and (
            values.isna().any()
            or not np.isfinite(values.to_numpy(dtype=float)).all()
        ):
            raise ValueError(f'{symbol} 字段 {field} 含缺失或非法数值')
        output[field] = pd.Series(values.to_numpy(), index=index)
    return index, output


class FactorPostRouteMixin:
    """Bounded request validation and persistence for factor mining."""

    @staticmethod
    def _validate_factor_mining_request(request):
        """Validate bounded automatic factor-mining inputs."""
        engine = str(request.get('engine', 'legacy') or 'legacy').strip().lower()
        if engine not in ('legacy', 'gp_v2', 'research'):
            raise ValueError('engine 必须是 legacy、gp_v2 或 research')
        snapshot_mode = _snapshot_request_mode(request)
        min_symbols, max_symbols = (10, 100) if snapshot_mode else (3, 5)
        raw_symbols = request.get('symbols')
        if (not isinstance(raw_symbols, list)
                or not min_symbols <= len(raw_symbols) <= max_symbols):
            raise ValueError(
                f'symbols 必须为 {min_symbols} 到 {max_symbols} 个标的'
            )

        symbols = []
        for raw_symbol in raw_symbols:
            symbol = str(raw_symbol or '').strip()
            if not re.fullmatch(r'[A-Za-z0-9._-]{1,20}', symbol):
                raise ValueError('symbol 参数非法')
            if symbol not in symbols:
                symbols.append(symbol)
        if len(symbols) < min_symbols:
            raise ValueError('symbols 不能重复')

        def bounded_int(name, default, minimum, maximum):
            try:
                value = int(request.get(name, default))
            except (TypeError, ValueError) as exc:
                raise ValueError(f'{name} 参数非法') from exc
            if not minimum <= value <= maximum:
                raise ValueError(f'{name} 超出范围')
            return value

        def bounded_float(name, default, minimum, maximum):
            try:
                value = float(request.get(name, default))
            except (TypeError, ValueError) as exc:
                raise ValueError(f'{name} 参数非法') from exc
            if not minimum <= value <= maximum:
                raise ValueError(f'{name} 超出范围')
            return value

        identity = _validated_snapshot_identity(request, engine, snapshot_mode)

        holdout_fraction = bounded_float('holdout_fraction', 0.0, 0.0, 0.5)
        if holdout_fraction >= 0.5:
            raise ValueError('holdout_fraction 必须小于 0.5')

        data_source = FactorPostRouteMixin._resolve_mining_data_source(
            request, snapshot_mode=snapshot_mode
        )

        validated = {
            'engine': engine,
            'symbols': symbols,
            **identity,
            'data_source': data_source,
            'use_panel_ic': snapshot_mode,
            'random_state': bounded_int('random_state', 42, 0, 2**32 - 1),
            'holdout_fraction': holdout_fraction,
            'days': bounded_int('days', 365, 120, 750),
            'forward_days': bounded_int('forward_days', 5, 1, 20),
            'max_factors': bounded_int('max_factors', 10, 1, 20),
            'min_icir': bounded_float('min_icir', 0.15, 0.05, 1.0),
            'max_pair_corr': bounded_float('max_pair_corr', 0.7, 0.1, 1.0),
            'window_step': bounded_int('window_step', 10, 1, 20),
            'validation_ratio': bounded_float('validation_ratio', 0.2, 0.1, 0.5),
            'preprocessing': request.get('preprocessing', 'winsorize+standardize'),
            'holding_periods': request.get('holding_periods', [1, 5, 10, 20]),
            'rolling_window': bounded_int('rolling_window', 252, 10, 1000),
            'dsl_expressions': _validated_dsl_expressions(request),
            'include_templates': bool(request.get('include_templates', False)),
            'template_limit': bounded_int('template_limit', 3, 1, 10),
            # GP v2.0 engine knobs (ignored by the legacy engine)
            'population_size': bounded_int('population_size', 100, 20, 500),
            'max_generations': bounded_int('max_generations', 30, 5, 200),
            'max_depth': bounded_int('max_depth', 5, 2, 8),
            # Upper bound follows the machine (16 on a 20-core box, 1 on a
            # 2-core one); the floor keeps the default of 2 always valid.
            'n_jobs': bounded_int('n_jobs', 2, 1, max(2, worker_count())),
        }
        raw_idempotency_key = request.get('idempotency_key')
        if raw_idempotency_key is not None:
            idempotency_key = str(raw_idempotency_key).strip()
            if (
                not 1 <= len(idempotency_key) <= 128
                or any(char.isspace() for char in idempotency_key)
            ):
                raise ValueError('idempotency_key 必须为 1-128 个可见字符')
            validated['idempotency_key'] = idempotency_key
        nightly = bool(request.get('nightly', False))
        if engine == 'research' and not snapshot_mode:
            raise ValueError('research 任务必须绑定不可变数据快照')
        if engine == 'research' and not request.get('async', False):
            raise ValueError('research 任务必须使用 async 模式')
        validated['nightly'] = nightly
        if nightly:
            if not request.get('async', False):
                raise ValueError('nightly 任务必须使用 async 模式')
            limits = {
                'population_size': 100,
                'max_generations': 30,
                'n_jobs': 4,
                'max_factors': 20,
            }
            for name, limit in limits.items():
                if validated[name] > limit:
                    raise ValueError(f'{name} 超出夜间预算上限 {limit}')
            validated['budget'] = {
                name: validated[name] for name in limits
            }
        if engine == 'research':
            methods = request.get('methods', ['gp'])
            if not isinstance(methods, list) or not methods:
                raise ValueError('methods 必须是非空数组')
            methods = [str(method).strip().lower() for method in methods]
            if (
                len(set(methods)) != len(methods)
                or set(methods) - {'gp', 'bayes', 'mcts', 'greedy'}
            ):
                raise ValueError('methods 包含重复或不支持的研究方法')
            validated['methods'] = methods
            validated['market_context'] = str(
                request.get('market_context') or ''
            ).strip()[:4000] or None
        return validated

    @staticmethod
    def _resolve_mining_data_source(request, *, snapshot_mode: bool) -> str:
        """Resolve live mining source. Snapshot mode always returns ``snapshot``."""
        if snapshot_mode:
            return "snapshot"
        raw = request.get("data_source")
        if raw is None or str(raw).strip() == "":
            raw = os.environ.get(_MINING_DATA_SOURCE_ENV, "tdx")
        source = str(raw).strip().lower()
        if source not in _MINING_DATA_SOURCES:
            raise ValueError("data_source 必须是 tdx 或 tencent")
        return source

    @staticmethod
    def _load_mining_panel(mining_request):
        """Fetch bars and build the aligned panel.

        Returns ``(panel, forward_returns, error)``; ``error`` is a message for
        the caller to surface, ``None`` on success.  ``ValueError`` from the
        panel builder still propagates so both the sync path (HTTP 400) and the
        async path (failed task) report the same text.

        Live sources: ``tdx`` (local vipdoc, default for testing) or ``tencent``.
        Snapshot mode ignores ``data_source``.
        """
        if mining_request.get('snapshot_id'):
            return FactorPostRouteMixin._load_snapshot_mining_panel(mining_request)

        source = str(mining_request.get("data_source") or "tdx").strip().lower()
        if source == "tdx":
            return FactorPostRouteMixin._load_tdx_mining_panel(mining_request)
        if source == "tencent":
            return FactorPostRouteMixin._load_tencent_mining_panel(mining_request)
        return None, None, f"不支持的 data_source: {source}"

    @staticmethod
    def _load_tdx_mining_panel(mining_request):
        """Offline Tongdaxin vipdoc day bars (unadjusted) for mining tests."""
        from quant.data.providers.tdx_local import TdxLocalProvider

        symbols = list(mining_request["symbols"])
        end = date.today()
        start = end - timedelta(days=mining_request["days"])
        provider = TdxLocalProvider()
        if not provider.is_available():
            return None, None, f"TDX vipdoc 不可用: {provider.vipdoc}"

        bars = {}
        for symbol in symbols:
            result = provider.fetch(
                symbol, start.isoformat(), end.isoformat(), period="1d"
            )
            bars[symbol] = list(result.bars or [])

        panel, forward_returns = FactorPostRouteMixin._build_factor_mining_panel(
            bars, mining_request["forward_days"]
        )
        minimum_rows = 60 + mining_request["forward_days"]
        if len(panel["close"]) < minimum_rows:
            return None, None, "行情数据不足"
        mining_request["data_provenance"] = {
            "source": "tdx_local",
            "vipdoc": str(provider.vipdoc),
            "adjust": "none",
            "symbols": symbols,
            "start": start.isoformat(),
            "end": end.isoformat(),
            "rows": int(len(panel["close"])),
        }
        return panel, forward_returns, None

    @staticmethod
    def _load_tencent_mining_panel(mining_request):
        """Online Tencent bars. One provider session for every symbol."""
        from quant.data.providers.tencent import TencentProvider

        symbols = list(mining_request['symbols'])
        end = date.today()
        start = end - timedelta(days=mining_request['days'])

        provider = TencentProvider()
        provider.connect()
        try:
            frames = provider.get_bars(symbols, start.isoformat(), end.isoformat())
        finally:
            provider.disconnect()

        bars = {}
        for symbol in symbols:
            frame = frames.get(symbol) if hasattr(frames, 'get') else None
            if frame is None or getattr(frame, 'empty', True):
                bars[symbol] = []
            else:
                bars[symbol] = frame.reset_index().to_dict('records')

        panel, forward_returns = FactorPostRouteMixin._build_factor_mining_panel(
            bars, mining_request['forward_days'])
        minimum_rows = 60 + mining_request['forward_days']
        if len(panel['close']) < minimum_rows:
            return None, None, '行情数据不足'
        mining_request["data_provenance"] = {
            "source": "tencent",
            "symbols": symbols,
            "start": start.isoformat(),
            "end": end.isoformat(),
            "rows": int(len(panel["close"])),
        }
        return panel, forward_returns, None

    @staticmethod
    def _load_snapshot_mining_panel(mining_request):
        """Load a verified, point-in-time raw panel without network fallback."""
        from quant.data.snapshot import SnapshotLoader

        symbols = list(mining_request['symbols'])
        as_of = date.fromisoformat(mining_request['as_of'])
        start = as_of - timedelta(days=mining_request['days'])
        loader = SnapshotLoader()
        snapshot = loader.load(mining_request['snapshot_id'])
        if not snapshot.checksum:
            raise ValueError('快照缺少 checksum，无法用于因子挖掘')
        records = loader.load_market_data(
            snapshot.snapshot_id, required_fields=_RAW_PANEL_FIELDS
        )
        universe_version = _snapshot_universe_version(
            loader, snapshot.snapshot_id, symbols, as_of
        )
        grouped = _group_snapshot_rows(records, symbols, start, as_of)
        panel, forward_returns = FactorPostRouteMixin._build_factor_mining_panel(
            grouped,
            mining_request['forward_days'],
            require_raw=True,
            as_of=mining_request['as_of'],
        )
        minimum_rows = 60 + mining_request['forward_days']
        if len(panel['close']) < minimum_rows:
            return None, None, '行情数据不足'
        mining_request['data_provenance'] = _snapshot_data_provenance(
            snapshot, mining_request, universe_version, panel, forward_returns
        )
        return panel, forward_returns, None

    @staticmethod
    def _build_factor_mining_panel(
        bars, forward_days, *, require_raw=False, as_of=None,
    ):
        """Build aligned panels; snapshot mode requires all raw GP fields."""
        fields = _RAW_PANEL_FIELDS if require_raw else ('close', 'volume')
        parts = {field: {} for field in fields}
        calendar = None
        for symbol, rows in bars.items():
            frame = pd.DataFrame(rows)
            required = {'date', *fields}
            missing = sorted(required - set(frame.columns))
            if frame.empty or missing:
                detail = ': ' + ', '.join(missing) if missing else ''
                raise ValueError('行情数据缺少必要字段' + detail)
            index, series_by_field = _raw_symbol_series(
                frame, symbol, fields, require_raw, as_of
            )
            if require_raw and calendar is None:
                calendar = index
            elif require_raw and not index.equals(calendar):
                raise ValueError(f'{symbol} 交易日与股票池其他标的不一致')
            for field, series in series_by_field.items():
                parts[field][symbol] = series

        close = pd.concat(parts['close'], axis=1, join='inner').sort_index()
        close = close.dropna(how='any')
        panel = {'close': close}
        for field in fields:
            if field == 'close':
                continue
            aligned = pd.concat(parts[field], axis=1, join='inner').sort_index()
            panel[field] = aligned.reindex(close.index)
        if require_raw:
            for field, values in panel.items():
                if values.isna().any().any():
                    raise ValueError(f'字段 {field} 无法按日期和标完整对齐')
        forward_returns = close.pct_change(forward_days).shift(-forward_days)
        return panel, forward_returns

    @staticmethod
    def _gp_v2_config(mining_request):
        """Map a validated mining request onto AutoMiningPipeline config."""
        from quant.factors.mining import MiningConfig
        return MiningConfig(
            population_size=mining_request.get('population_size', 100),
            max_generations=mining_request.get('max_generations', 30),
            max_depth=mining_request.get('max_depth', 5),
            n_jobs=mining_request.get('n_jobs', 2),
            random_state=mining_request.get('random_state', 42),
            use_panel_ic=mining_request.get('use_panel_ic', False),
            holdout_fraction=mining_request.get('holdout_fraction', 0.0),
            forward_days=mining_request.get('forward_days', 5),
            min_is_icir=mining_request.get('min_icir', 0.15),
            max_factors_per_run=mining_request.get('max_factors', 10),
        )

    @staticmethod
    def _gp_v2_response(task, pipeline):
        """Shape a GP v2.0 result like the legacy response payload."""
        saved = []
        counts = {'strong': 0, 'watch': 0, 'invalid': 0}
        stored = set(task.stored_factors or [])
        try:
            records = pipeline.storage.list_factors(limit=500)
        except Exception:
            records = []
        for f in records:
            if f.factor_id not in stored:
                continue
            status = f.status.value
            if status in ('strong', 'valid'):
                eff = 'strong'
            elif status == 'weak':
                eff = 'watch'
            else:
                eff = 'invalid'
            counts[eff] = counts.get(eff, 0) + 1
            saved.append({
                'id': 'gp_v2/' + f.factor_id,
                'name': f.name,
                'category': 'mined',
                'formula': f.formula.expression,
                'code': f.formula.code,
                'metrics': {
                    'ic_mean': f.metrics.ic_mean,
                    'ic_std': f.metrics.ic_std,
                    'icir': f.metrics.icir,
                    't_stat': f.metrics.t_stat,
                    'p_value': f.metrics.p_value,
                    'turnover': f.metrics.turnover,
                    'composite_score': f.metrics.composite_score,
                    'stability_score': f.metrics.stability,
                    'max_drawdown': f.metrics.max_drawdown,
                },
                'score': f.metrics.composite_score,
                'effectiveness': eff,
                'status': status,
                'grade': f.metrics.grade,
            })
        config = getattr(task, 'config', None)
        provenance = (task.metadata or {}).get('data_provenance')
        return {
            'ok': True,
            'engine': 'gp_v2',
            'task_id': task.task_id,
            'validation_mode': (
                'panel_rank_ic'
                if getattr(config, 'use_panel_ic', False) else 'legacy_mean_ic'
            ),
            'random_state': getattr(config, 'random_state', None),
            'data_provenance': provenance,
            'saved': saved,
            'counts': counts,
            'library': {
                'stored': len(task.stored_factors or []),
                'dedup': (task.metadata or {}).get('dedup'),
            },
        }

    def _run_gp_v2_mining(self, panel, forward_returns, mining_request):
        """Run the GP v2.0 auto-mining pipeline synchronously."""
        from quant.factors.mining import AutoMiningPipeline
        cfg = self._gp_v2_config(mining_request)
        pipeline = AutoMiningPipeline(cfg)
        try:
            task = pipeline.create_task(panel, forward_returns, cfg)
            if mining_request.get('data_provenance'):
                task.metadata['data_provenance'] = dict(
                    mining_request['data_provenance']
                )
            pipeline.run_task(task.task_id)
            return self._gp_v2_response(task, pipeline)
        finally:
            pipeline.close()

    def _submit_research_async(
        self, mining_request, panel=None, forward_returns=None
    ):
        service = get_default_research_run_service()
        method_configs = {
            'gp': {
                'population_size': mining_request['population_size'],
                'generations': mining_request['max_generations'],
                'max_depth': mining_request['max_depth'],
                'random_seed': mining_request['random_state'],
            }
        }
        metadata = dict(mining_request.get('data_provenance') or {})
        for name in ('snapshot_id', 'as_of', 'universe_id'):
            if mining_request.get(name) is not None:
                metadata[name] = mining_request[name]

        def load_panel():
            local_panel, local_returns, error = self._load_mining_panel(
                mining_request
            )
            return local_panel, local_returns, error

        return service.submit(
            panel=panel if panel is not None else {},
            forward_returns=(
                forward_returns
                if forward_returns is not None else pd.DataFrame()
            ),
            panel_loader=load_panel if panel is None else None,
            methods=mining_request['methods'],
            method_configs=method_configs,
            snapshot_metadata=metadata,
            seed=mining_request['random_state'],
            holdout_fraction=mining_request['holdout_fraction'],
            forward_days=mining_request['forward_days'],
            validation_ratio=mining_request['validation_ratio'],
            n_workers=mining_request['n_jobs'],
            market_context=mining_request.get('market_context'),
            budget=mining_request.get('budget'),
            idempotency_key=mining_request.get('idempotency_key'),
        )

    @staticmethod
    def _task_command_id(request):
        task_id = str(request.get('task_id') or '').strip()
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}', task_id):
            raise ValueError('task_id 参数非法')
        return task_id

    def cancel_mining_task(self, request):
        """Request cooperative cancellation; terminal tasks return HTTP 409."""
        try:
            task_id = self._task_command_id(request)
            manager = get_default_task_manager()
            manager.request_cancel(task_id)
            task = manager.get_task(task_id)
            return self._json({
                'ok': True,
                'task_id': task_id,
                'status': task.status,
            })
        except KeyError:
            return self._err(404, '任务不存在')
        except TaskStateError as exc:
            return self._json({
                'ok': False,
                'error': exc.code,
                'status': exc.status,
            }, 409)
        except ValueError as exc:
            return self._err(400, str(exc))

    def retry_mining_task(self, request):
        """Retry a failed task through its process-local recovery closure."""
        try:
            task_id = self._task_command_id(request)
            manager = get_default_task_manager()
            retry_id = manager.retry_task(task_id)
            task = manager.get_task(retry_id)
            return self._json({
                'ok': True,
                'task_id': retry_id,
                'parent_task_id': task_id,
                'root_task_id': task.root_task_id,
                'attempt': task.attempt,
                'status': task.status,
            })
        except KeyError:
            return self._err(404, '任务不存在')
        except TaskStateError as exc:
            return self._json({
                'ok': False,
                'error': exc.code,
                'status': exc.status,
            }, 409)
        except ValueError as exc:
            return self._err(400, str(exc))

    @staticmethod
    def _promotion_request_parts(request):
        run_id = str(request.get('run_id') or '').strip()
        candidate_id = str(request.get('candidate_id') or '').strip()
        if not run_id or not candidate_id:
            raise ValueError('run_id 和 candidate_id 参数必填')
        target = str(request.get('target') or 'simulation').strip().lower()
        if target not in {'simulation', 'active'}:
            raise ValueError('target 必须是 simulation 或 active')
        expected_version = request.get('expected_version')
        if expected_version is not None:
            expected_version = int(expected_version)
            if expected_version < 0:
                raise ValueError('expected_version 参数非法')
        return run_id, candidate_id, target, expected_version

    def promote_research_candidate(self, request):
        """Promote through the lifecycle service using server-side authority."""
        try:
            run_id, candidate_id, target, expected_version = (
                self._promotion_request_parts(request)
            )

            active_authorized = False
            if target == 'active':
                from quant.common.settings import get_secret

                expected_token = get_secret('VIBE_FACTOR_ACTIVE_TOKEN')
                presented_token = str(request.get('active_token') or '')
                if (
                    not expected_token
                    or not presented_token
                    or not hmac.compare_digest(
                        presented_token.encode('utf-8'),
                        expected_token.encode('utf-8'),
                    )
                ):
                    return self._err(403, 'active_permission_required')
                active_authorized = True

            reviewer = os.environ.get(
                'VIBE_FACTOR_REVIEWER', 'factor.research-api'
            ).strip()
            now = datetime.now()
            approval = LifecycleApproval(
                approval_id=str(uuid.uuid4()),
                approved_by=reviewer,
                scope=target,
                approved_at=now,
            )
            detail = get_default_research_run_service().promote(
                run_id,
                candidate_id,
                target=target,
                approval=approval,
                actor=reviewer,
                active_authorized=active_authorized,
                now=now,
                expected_version=expected_version,
            )
            return self._json(detail)
        except PermissionError:
            return self._err(403, 'active_permission_required')
        except LifecycleTransitionError as exc:
            return self._err(409, exc.code)
        except KeyError:
            return self._err(404, '研究候选不存在')
        except (TypeError, ValueError) as exc:
            return self._err(400, str(exc))
        except Exception:
            log.exception('research candidate promotion failed')
            return self._err(500, 'internal_error')

    def _submit_gp_v2_async(self, mining_request, panel=None, forward_returns=None):
        """Bridge the GP v2.0 pipeline into the shared task manager.

        ``panel`` may be ``None``: the market-data fetch then happens inside
        this task, before it takes a mining slot (the fetch is IO-bound and
        must not hold a CPU slot).
        """
        from quant.factors.mining import AutoMiningPipeline
        task_manager = get_default_task_manager()
        params = dict(mining_request)
        task_id, created = task_manager.get_or_create_task(
            params, idempotency_key=params.get('idempotency_key')
        )

        def _worker(current_task_id):
            pipeline = None
            slots = None
            slot_acquired = False
            try:
                task_manager.raise_if_cancelled(current_task_id)
                current_task = task_manager.get_task(current_task_id)
                if current_task is None:
                    return
                request = dict(current_task.input_params)
                task_manager.update_task(
                    current_task_id, status='running', stage='data_fetch',
                    progress=0.05,
                )
                local_panel, local_returns = panel, forward_returns
                if local_panel is None:
                    local_panel, local_returns, error = self._load_mining_panel(
                        request)
                    task_manager.raise_if_cancelled(current_task_id)
                    if error:
                        task_manager.update_task(
                            current_task_id, status='failed', error=error)
                        return
                    if request.get('data_provenance'):
                        task_manager.update_task(
                            current_task_id, input_params=dict(request)
                        )

                # 有界并发：CPU 才是稀缺资源，所以拿到数据之后才排队。
                # 等待槽位不是运行中，保持 pending/queued 让轮询和 SSE 如实展示。
                slots = _mining_slot_pool()
                if not slots.acquire(blocking=False):
                    task_manager.update_task(
                        current_task_id, status='pending', stage='queued',
                        progress=0.1,
                    )
                    log.info('mining task %s queued: all %d slots busy',
                             current_task_id, _mining_concurrency())
                    while not slots.acquire(timeout=0.2):
                        task_manager.raise_if_cancelled(current_task_id)
                slot_acquired = True

                task_manager.raise_if_cancelled(current_task_id)
                task_manager.update_task(
                    current_task_id, status='running', stage='search',
                    progress=0.2,
                )
                cfg = self._gp_v2_config(request)
                pipeline = AutoMiningPipeline(cfg)
                pipeline.progress_callback = _generation_progress_reporter(
                    task_manager, current_task_id)
                mt = pipeline.create_task(local_panel, local_returns, cfg)
                if request.get('data_provenance'):
                    mt.metadata['data_provenance'] = dict(
                        request['data_provenance']
                    )
                task_manager.raise_if_cancelled(current_task_id)
                task_manager.update_task(
                    current_task_id, status='running', progress=0.3
                )
                pipeline.run_task(mt.task_id)
                task_manager.raise_if_cancelled(current_task_id)
                task_manager.update_task(
                    current_task_id, status='running', stage='persist',
                    progress=0.95,
                )
                result = self._gp_v2_response(mt, pipeline)
                task_manager.raise_if_cancelled(current_task_id)
                task_manager.update_task(
                    current_task_id, status='completed', progress=1.0,
                    result=result)
            except TaskCancelled:
                task_manager.update_task(
                    current_task_id, status='cancelled', stage='cancelled'
                )
            except Exception as exc:
                log.exception('async gp_v2 mining failed')
                task_manager.update_task(
                    current_task_id, status='failed', error=str(exc))
            finally:
                try:
                    if pipeline is not None:
                        pipeline.close()
                finally:
                    if slot_acquired:
                        slots.release()

        def start(current_task_id):
            task_manager.register_retry(current_task_id, start)
            threading.Thread(
                target=_worker, args=(current_task_id,), daemon=True
            ).start()

        if created:
            start(task_id)
        return task_id

    def mine_factors(self, request):
        """Mine, evaluate, and persist generated factor candidates."""
        try:
            headers = getattr(self, 'headers', None)
            if (
                headers is not None
                and not request.get('idempotency_key')
                and headers.get('Idempotency-Key')
            ):
                request = {
                    **request,
                    'idempotency_key': headers.get('Idempotency-Key'),
                }
            mining_request = self._validate_factor_mining_request(request)

            # GP v2 异步：连行情拉取也放进任务体，提交立刻返回（前端已经能渲染
            # 失败任务的 error 字段，所以「行情数据不足」等错误由任务状态承载）。
            if request.get('async', False) and mining_request.get('engine') in (
                'gp_v2', 'research'
            ):
                return self.mine_factors_async(request, mining_request)

            panel, forward_returns, error = self._load_mining_panel(mining_request)
            if error:
                return self._err(400, error)

            if mining_request.get('engine') == 'gp_v2':
                return self._json(self._run_gp_v2_mining(
                    panel, forward_returns, mining_request))

            if request.get('async', False):
                return self.mine_factors_async(request, mining_request, panel, forward_returns)

            from quant.services.factor_mining import mine_generated_factors
            result = mine_generated_factors(
                panel,
                forward_returns,
                max_factors=mining_request['max_factors'],
                min_icir=mining_request['min_icir'],
                max_pair_corr=mining_request['max_pair_corr'],
                window_step=mining_request['window_step'],
                validation_ratio=mining_request.get('validation_ratio', 0.2),
                preprocessing=mining_request.get('preprocessing', 'winsorize+standardize'),
                holding_periods=tuple(mining_request.get('holding_periods', [1, 5, 10, 20])),
                rolling_window=mining_request.get('rolling_window', 252),
                dsl_expressions=mining_request.get('dsl_expressions'),
                include_templates=mining_request.get('include_templates', False),
                template_limit=mining_request.get('template_limit', 3),
            )
            return self._json(result)
        except ValueError as exc:
            return self._err(400, str(exc))
        except Exception:
            log.exception('factor mining failed')
            return self._err(502, 'factor_mining_failed')

    def mine_factors_async(self, request, mining_request, panel=None,
                           forward_returns=None):
        """Submit async factor mining task and return task_id immediately.

        ``panel=None`` defers the market-data fetch into the task itself
        (currently the GP v2 engine only; the legacy engine still needs the
        panel up front).
        """
        del request  # mining_request 才是任务配置，保留旧路由签名。
        try:
            if mining_request.get('engine') == 'research':
                task_id = self._submit_research_async(
                    mining_request, panel, forward_returns)
                task = get_default_task_manager().get_task(task_id)
                return self._json({
                    'ok': True,
                    'engine': 'research',
                    'task_id': task_id,
                    'run_id': task_id,
                    'status': task.status if task else 'pending',
                    'message': '夜间研究任务已提交，请通过任务状态或 SSE 查看阶段进度',
                })
            if mining_request.get('engine') == 'gp_v2':
                task_id = self._submit_gp_v2_async(
                    mining_request, panel, forward_returns)
                task = get_default_task_manager().get_task(task_id)
                return self._json({
                    'ok': True,
                    'engine': 'gp_v2',
                    'task_id': task_id,
                    'status': task.status if task else 'pending',
                    'message': 'GP v2.0 挖掘任务已提交，请通过 '
                               '/api/factors/mine/status?id=<task_id> 轮询进度',
                })

            task_manager = get_default_task_manager()

            task_id = mine_generated_factors_async(
                panel=panel,
                forward_returns=forward_returns,
                max_factors=mining_request['max_factors'],
                min_icir=mining_request['min_icir'],
                max_pair_corr=mining_request['max_pair_corr'],
                window_step=mining_request['window_step'],
                validation_ratio=mining_request.get('validation_ratio', 0.2),
                preprocessing=mining_request.get('preprocessing', 'winsorize+standardize'),
                holding_periods=tuple(mining_request.get('holding_periods', [1, 5, 10, 20])),
                rolling_window=mining_request.get('rolling_window', 252),
                root=None,
                task_manager=task_manager,
                dsl_expressions=mining_request.get('dsl_expressions'),
                include_templates=mining_request.get('include_templates', False),
                template_limit=mining_request.get('template_limit', 3),
            )

            return self._json({
                'ok': True,
                'task_id': task_id,
                'status': 'pending',
                'message': '因子挖掘任务已提交，请通过 /api/factors/mine/status?id=<task_id> 轮询进度'
            })
        except ValueError as exc:
            return self._err(400, str(exc))
        except Exception:
            log.exception('async factor mining failed')
            return self._err(502, 'factor_mining_failed')
