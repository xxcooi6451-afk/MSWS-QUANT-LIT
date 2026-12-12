"""Theme and research POST route handlers for the Vibe server."""
from __future__ import annotations

import logging


class ThemePostRouteMixin:

    def theme_mine(self, d):
        """TDX 概念基座 + 外部 AI 研判挖掘个股题材。"""
        app = self._runtime()
        code = (d.get('code') or '').strip()
        if not code:
            return self._err(400, '缺少 code')
        key = app._get_sensitive_setting('api_key', 'OPENAI_API_KEY')
        if not key:
            return self._err(400, 'API Key 未配置，请先在设置页填写')
        cfg = app.get_settings()
        stock = app.theme_radar.get_stock_themes(code)
        if not stock.get('ok'):
            return self._err(400, stock.get('error') or '题材基座加载失败')
        from quant.analysis.theme_mine import mine_themes
        from quant.analysis.theme_mine_lock import attach_tiers_and_lock
        tree_nodes = []
        ladder_rows = []
        try:
            tree = app.theme_radar.get_event_tree()
            tree_nodes = tree.get('nodes') or []
        except Exception:
            logging.exception('theme mine: event_tree optional load failed')
        try:
            lb = app.theme_radar.get_lianban_view()
            ladder_rows = lb.get('stocks') or lb.get('stock_ladder') or []
        except Exception:
            logging.exception('theme mine: ladder optional load failed')
        try:
            result = mine_themes(
                stock,
                model=app._model_for(cfg, 'deep'),
                base_url=cfg['base_url'],
                api_key=key,
                runs_dir=app.RUNS_D,
                tree_nodes=tree_nodes,
                ladder_rows=ladder_rows,
            )
        except Exception as exc:
            logging.exception('theme mine failed')
            from quant.services.llm_client import LLMTimeoutError
            if isinstance(exc, LLMTimeoutError) or '超时' in str(exc) or 'timed out' in str(exc).lower():
                return self._err(
                    504,
                    '大模型调用超时：请到设置页「测试大模型」，或换更快模型/检查 Base URL',
                )
            return self._err(502, 'theme_mine_failed')
        try:
            result = app.theme_radar.attach_continuation_to_mine(result)
        except Exception:
            logging.exception('theme mine continuation attach failed')
        # 幂等补挂：旧进程/半截结果也能在响应里带上三级锁定
        if not (result.get('theme_tiers') and result.get('theme_lock')):
            try:
                result = attach_tiers_and_lock(
                    result,
                    tree_nodes=tree_nodes,
                    ladder_rows=ladder_rows,
                )
            except Exception:
                logging.exception('theme mine tiers/lock attach failed')
        return self._json({'ok': True, 'mine': result})


    def theme_verify_create(self, d):
        """写入题材明日验证假设。"""
        app = self._runtime()
        try:
            out = app.theme_radar.create_theme_verify(
                asof=d.get('asof') or d.get('date'),
                theme_id=str(d.get('theme_id') or d.get('theme') or ''),
                theme_name=str(d.get('theme_name') or d.get('theme') or ''),
                hypothesis=str(d.get('hypothesis') or ''),
                universe=d.get('universe') or d.get('codes'),
                metric=str(d.get('metric') or 'promote'),
                threshold=float(d.get('threshold') or 0),
                meta=d.get('meta') if isinstance(d.get('meta'), dict) else {},
                track=(d.get('track') or None),
                prefer_structure=bool(d.get('prefer_structure', True)),
            )
        except Exception:
            logging.exception('theme verify create failed')
            return self._err(500, 'theme_verify_create_failed')
        if not out.get('ok'):
            return self._err(400, out.get('error') or 'create_failed')
        return self._json(out)

    def theme_mainline_verify(self, d):
        """主线卡一键写入明日验证（龙头+中军）。"""
        app = self._runtime()
        try:
            out = app.theme_radar.write_mainline_verify(
                date=d.get('asof') or d.get('date'),
                metric=str(d.get('metric') or 'promote'),
            )
        except Exception:
            logging.exception('theme mainline verify failed')
            return self._err(500, 'theme_mainline_verify_failed')
        if not out.get('ok'):
            return self._err(400, out.get('error') or 'create_failed')
        return self._json(out)

    def research_dailyboard_run(self, d):
        """题材主线候选池 → 多角色批研 → 六维评分板 + 个股深报落盘。"""
        from quant.analysis.research_daily import run_daily_board

        asof = d.get('asof') or d.get('date') or None
        try:
            limit = int(d.get('limit') or 80)
        except (TypeError, ValueError):
            limit = 80
        force = bool(d.get('force'))
        if str(d.get('force') or '').lower() in ('1', 'true', 'yes'):
            force = True
        include_deep = True
        if str(d.get('include_deep_report') or '').lower() in ('0', 'false', 'no'):
            include_deep = False

        def _research_fn(symbol, theme_ctx):
            return self._run_research_core(
                symbol, theme_ctx, llm_enabled=False,
            )

        try:
            board = run_daily_board(
                date=asof,
                limit=limit,
                research_fn=_research_fn,
                force=force,
                include_deep_report=include_deep,
            )
            return self._json(board)
        except Exception:
            logging.exception('research dailyboard run failed')
            return self._err(500, 'research_dailyboard_run_failed')

    def theme_path_vote_verify(self, d):
        """path_vote strongest（或指定题材）→ 明日验证。"""
        app = self._runtime()
        try:
            out = app.theme_radar.write_path_vote_verify(
                date=d.get('asof') or d.get('date'),
                theme=(d.get('theme') or d.get('theme_name') or None),
                metric=str(d.get('metric') or 'promote'),
            )
        except Exception:
            logging.exception('theme path_vote verify failed')
            return self._err(500, 'theme_path_vote_verify_failed')
        if not out.get('ok'):
            return self._err(400, out.get('error') or 'create_failed')
        return self._json(out)


    def theme_verify_run(self, d):
        """次日对账 Job。"""
        app = self._runtime()
        try:
            out = app.theme_radar.run_theme_verify(
                hyp_id=(d.get('id') or d.get('hyp_id') or None),
                asof=d.get('asof') or d.get('date'),
            )
        except Exception:
            logging.exception('theme verify run failed')
            return self._err(500, 'theme_verify_run_failed')
        return self._json(out)

    def theme_lianban_refresh(self, d):
        """刷新连板天梯 CSV（跑 scripts/tdx_lianban.py）。"""
        app = self._runtime()
        force = str(d.get('force') or '').strip().lower() in ('1', 'true', 'yes', 'on')
        mode = str(d.get('mode') or 'auto').strip().lower() or 'auto'
        try:
            out = app.theme_radar.refresh_lianban_ladder(
                force=force,
                mode=mode,
                date=d.get('date') or d.get('asof'),
            )
        except Exception:
            logging.exception('theme lianban refresh failed')
            return self._err(500, 'theme_lianban_refresh_failed')
        return self._json(out)

    def theme_fund_refresh(self, d):
        """刷新概念资金快照（涨幅/净流入，供题材热度榜）。"""
        app = self._runtime()
        force = str(d.get('force') or '').strip().lower() in ('1', 'true', 'yes', 'on')
        try:
            out = app.theme_radar.refresh_theme_fund(force=force)
        except Exception:
            logging.exception('theme fund refresh failed')
            return self._err(500, 'theme_fund_refresh_failed')
        return self._json(out)

    def theme_refresh_bundle(self, d):
        """题材雷达全量强制刷新：天梯+题材标签+资金+行业日榜。"""
        app = self._runtime()
        # 默认强制；仅显式 force=0/false 时降级
        raw = d.get('force')
        if raw is None or str(raw).strip() == '':
            force = True
        else:
            force = str(raw).strip().lower() in ('1', 'true', 'yes', 'on')
        try:
            out = app.theme_radar.refresh_theme_radar_bundle(force=force)
        except Exception:
            logging.exception('theme refresh bundle failed')
            return self._err(500, 'theme_refresh_bundle_failed')
        return self._json(out)

    def theme_event_tree_verify(self, d):
        """事件树次日开盘→收盘路径验证。"""
        app = self._runtime()
        try:
            top_n = int(d.get('top_n') or 12)
        except (TypeError, ValueError):
            top_n = 12
        try:
            stocks_n = int(d.get('stocks_per_node') or 8)
        except (TypeError, ValueError):
            stocks_n = 8
        try:
            min_node = int(d.get('min_node') or 1)
        except (TypeError, ValueError):
            min_node = 1
        source = str(d.get('source') or 'online').strip().lower()
        if source not in ('online', 'local', 'auto'):
            source = 'online'
        try:
            out = app.theme_radar.verify_event_tree_next_session(
                date=d.get('date') or d.get('asof'),
                top_n=max(1, min(top_n, 30)),
                stocks_per_node=max(1, min(stocks_n, 20)),
                min_node_size=max(1, min_node),
                source=source,
            )
        except Exception:
            logging.exception('theme event_tree verify failed')
            return self._err(500, 'theme_event_tree_verify_failed')
        return self._json(out)


    def theme_verify_export(self, d):
        """导出命中池 JSON（可再手工进股票池）。"""
        app = self._runtime()
        try:
            out = app.theme_radar.export_theme_verify_pool(
                asof=d.get('asof') or d.get('date'),
                hyp_id=d.get('id') or d.get('hyp_id'),
                name=d.get('name'),
            )
        except Exception:
            logging.exception('theme verify export failed')
            return self._err(500, 'theme_verify_export_failed')
        if not out.get('ok'):
            return self._err(400, out.get('error') or 'export_failed')
        # 可选：直接写入股票池
        if d.get('to_pool') and out.get('members'):
            try:
                svc = app.pool_service()
                # 股票池仅支持 backtest / predict
                kind = (d.get('pool_kind') or 'backtest').strip()
                if kind not in ('backtest', 'predict'):
                    kind = 'backtest'
                pool = svc.store.create(
                    kind=kind,
                    name=out.get('name') or 'theme_verify_hits',
                    members=out['members'],
                    desc='题材明日验证命中导出；可用 sample_*.json 接回测',
                    backtest_cfg={
                        'universe_id': (out.get('sample') or {}).get('universe_id'),
                        'note': 'from theme_verify',
                    },
                )
                out['pool'] = {'id': pool.get('id'), 'name': pool.get('name'), 'kind': kind}
            except Exception:
                logging.exception('theme verify export to_pool failed')
                out['pool_error'] = 'create_pool_failed'
        return self._json(out)

    def theme_v2_verification_run(self, d):
        """P3：多周期验证 + 失效归因（快照入参，可离线）。"""
        return self._theme_v2_post("/api/theme/v2/verification/run", d)

    def theme_v2_review_submit(self, d):
        return self._theme_v2_post("/api/theme/v2/reviews/submit", d)

    def theme_v2_review_promote(self, d):
        return self._theme_v2_post("/api/theme/v2/reviews/promote", d)

    def theme_v2_review_reject(self, d):
        return self._theme_v2_post("/api/theme/v2/reviews/reject", d)

    def theme_v2_monitor_alert(self, d):
        return self._theme_v2_post("/api/theme/v2/monitor/alert", d)

    def theme_v2_master_aliases(self, d):
        return self._theme_v2_post("/api/theme/v2/master/aliases", d)

    def _theme_v2_post(self, path: str, d):
        from deploy.http_theme_v2_routes import handle_theme_v2_post

        class _H:
            def __init__(self):
                self.last = None
                self.status = 200

            def _json(self, payload, status=200):
                self.last = payload
                self.status = status

        h = _H()
        handle_theme_v2_post(h, self._runtime(), path, d or {})
        if h.status and h.status >= 400:
            err = None
            if isinstance(h.last, dict):
                errs = h.last.get("errors") or []
                err = errs[0] if errs else h.last.get("error")
            return self._err(h.status, err or "theme_v2_post_failed")
        return self._json(h.last or {})
