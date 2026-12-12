"""POST route and action handlers for the Vibe server."""
from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import sys
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse

from deploy.http_chat_routes import ChatRouteMixin
from deploy.http_factor_post_routes import FactorPostRouteMixin
from deploy.http_llm_ping import llm_ping as run_llm_ping
from deploy.http_pool_actions import pools_api as handle_pools_api
from deploy.http_theme_post_routes import ThemePostRouteMixin


class PostRouteMixin(FactorPostRouteMixin, ChatRouteMixin, ThemePostRouteMixin):

    def do_POST(self):
        app = self._runtime()
        path = app._normalize_api_path(urlparse(self.path).path)
        if path is None:
            return self._json({'error': 'unsupported_api_version'}, 400)
        if self._handle_post_auth(app, path):
            return None
        if not self._authenticate_post(path):
            return None
        if not self._validate_post_csrf(app, path):
            return None
        return self._dispatch_post_route(app, path)

    def _handle_post_auth(self, app, path):
        # HIGH-4: httpOnly Cookie 设置端点（此路径鉴权逻辑不同，跳过标准检查）
        if path == '/api/auth/cookie':
            self._post_auth_cookie(app, path)
            return True
        # L-1: 登出无需鉴权，幂等；用于浏览器收到 cookie 但用户想主动退出
        if path == '/api/auth/logout':
            self._post_auth_logout(app, path)
            return True
        # L-1: 强制重认证（清 cookie + 返回 401 + 提示）
        if path == '/api/auth/reauth':
            self._post_auth_reauth(app, path)
            return True
        return False

    def _post_auth_cookie(self, app, path):
        request = self._body()
        token = (request.get('token') or '').strip()
        # 验证 token 有效性（用 AuthGuard 校验）
        if not app._AUTH_GUARD.check(
            'Bearer ' + token, self.client_address[0], '/api/auth/cookie'
        ):
            self._json({'error': 'invalid_token'}, 401)
            return
        # 成功：设置 httpOnly + SameSite=Strict cookie（浏览器自动附后续请求）
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header(
            'Set-Cookie',
            f'auth_token={token}; Max-Age={app._AUTH_COOKIE_MAX_AGE_SEC}; '
            'Path=/; HttpOnly; SameSite=Strict',
        )
        self.send_header('Content-Length', '2')
        # L-2: 审计登录（只记 token 指纹前缀，不记明文）
        app._log_auth_event_safe(
            event='auth_login',
            ip=self.client_address[0],
            token_fp=app.hash_token(token)[:8],
            method='POST',
            path=path,
        )
        self.end_headers()
        self.wfile.write(b'{}')

    def _post_auth_logout(self, app, path):
        body = b'{"ok":true}'
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self._send_cookie_clear()
        app._send_csrf_cookie(self)  # 续 CSRF cookie（前端可能还要用）
        self.send_header('Content-Length', str(len(body)))
        app._log_auth_event_safe(
            event='auth_logout',
            ip=self.client_address[0],
            method='POST',
            path=path,
        )
        self.end_headers()
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.wfile.write(body)

    def _post_auth_reauth(self, app, path):
        self.send_response(401)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self._send_cookie_clear()  # cookie 清理（先于 CSRF）
        app._send_csrf_cookie(self)  # 续 CSRF cookie
        body = b'{"error":"reauth_required"}'
        self.send_header('Content-Length', str(len(body)))
        app._log_auth_event_safe(
            event='auth_reauth_forced',
            ip=self.client_address[0],
            method='POST',
            path=path,
        )
        self.end_headers()
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.wfile.write(body)

    def _authenticate_post(self, path):
        # W3.1: API 鉴权门控
        if path.startswith('/api/') and not self._authenticate(path):
            self._json(
                {'error': 'unauthorized',
                 'hint': 'use Authorization: Bearer <token>'},
                401,
            )
            return False
        return True

    def _validate_post_csrf(self, app, path):
        # HIGH-3: CSRF 验证（状态变更端点必须通过 Double-Submit Cookie 检查）
        # /api/auth/cookie 跳过：它本身就是认证端点，浏览器无法伪造 cookie 内容
        csrf_exempt = ('/api/health', '/api/auth/cookie')
        if path in csrf_exempt or app._validate_csrf(self):
            return True
        logging.warning(
            "CSRF validation failed for %s from %s", path, self.client_address
        )
        self._json(
            {'error': 'csrf_error',
             'hint': 'missing or invalid X-CSRF-Token header'},
            403,
        )
        return False

    def _dispatch_post_route(self, app, path):
        try:
            body = self._body()
            handlers = {
                '/api/chat': self.chat,
                '/api/settings': self.save_settings,
                '/api/settings/llm_ping': self.llm_ping,
                '/api/strategies': self.strategies,
                '/api/strategies/assembled': self.strategies_assembled,
                '/api/strategies/conversion_pool': self.strategies_conversion_pool,
                '/api/backtest': self.backtest,
                '/api/backtest/optimize': self.backtest_optimize,
                '/api/dashboard': self.dashboard,
                '/api/portfolio': self.portfolio,
                '/api/chat_archive': self.chat_archive,
                '/api/pools': self.pools_api,
                '/api/analysis/multi_role': self.analysis_multi_role,
                '/api/theme/mine': self.theme_mine,
                '/api/theme/verify': self.theme_verify_create,
                '/api/theme/verify/run': self.theme_verify_run,
                '/api/theme/verify/export': self.theme_verify_export,
                '/api/theme/event_tree/verify': self.theme_event_tree_verify,
                '/api/theme/mainline/verify': self.theme_mainline_verify,
                '/api/theme/path_vote/verify': self.theme_path_vote_verify,
                '/api/theme/lianban/refresh': self.theme_lianban_refresh,
                '/api/theme/fund/refresh': self.theme_fund_refresh,
                '/api/theme/refresh': self.theme_refresh_bundle,
                '/api/theme/v2/verification/run': self.theme_v2_verification_run,
                '/api/theme/v2/reviews/submit': self.theme_v2_review_submit,
                '/api/theme/v2/reviews/promote': self.theme_v2_review_promote,
                '/api/theme/v2/reviews/reject': self.theme_v2_review_reject,
                '/api/theme/v2/monitor/alert': self.theme_v2_monitor_alert,
                '/api/theme/v2/master/aliases': self.theme_v2_master_aliases,
                '/api/research/dailyboard/run': self.research_dailyboard_run,
                '/api/valuation/run': self.valuation_run,
                '/api/valuation/approve': self.valuation_approve,
                '/api/valuation/param-change/approve': self.valuation_param_change_approve,
                '/api/valuation/param-change/reject': self.valuation_param_change_reject,
                '/api/valuation/param-change/promote': self.valuation_param_change_promote,
                '/api/valuation/param-change/preview-apply': self.valuation_param_change_preview_apply,
                '/api/valuation/param-change/apply-yaml': self.valuation_param_change_apply_yaml,
                '/api/valuation/calibrate': self.valuation_calibrate,
                '/api/valuation/backtest/strict-loop': self.valuation_backtest_strict_loop,
                '/api/factors/mine': self.mine_factors,
                '/api/factors/task/cancel': self.cancel_mining_task,
                '/api/factors/task/retry': self.retry_mining_task,
                '/api/factors/research/promote': self.promote_research_candidate,
            }
            handler = handlers.get(path)
            if handler is not None:
                return handler(body)
            if path == '/api/sector/refresh':
                d = body if isinstance(body, dict) else {}
                force = str(d.get('force') or '1').strip().lower() in (
                    '1', 'true', 'yes', 'on', '',
                )
                no_l3 = str(d.get('no_l3') or '1').strip().lower() in (
                    '1', 'true', 'yes', 'on', '',
                )
                return self._json(
                    app.sector_radar.refresh_sectors(force=force, no_l3=no_l3)
                )
            if path == '/api/capital_flow/refresh':
                d = body if isinstance(body, dict) else {}
                from quant.analysis.capital_flow import refresh_capital_flow

                fetch_nav = str(d.get('fetch_nav') or '').strip().lower() in (
                    '1', 'true', 'yes', 'on',
                )
                asof = (d.get('asof') or d.get('date') or None)
                try:
                    sleep_s = float(d.get('sleep') or 0.35)
                except (TypeError, ValueError):
                    sleep_s = 0.35
                try:
                    backfill_days = int(d.get('backfill_days') or 0)
                except (TypeError, ValueError):
                    backfill_days = 0
                return self._json(
                    refresh_capital_flow(
                        asof=asof,
                        fetch_nav=fetch_nav,
                        sleep_s=sleep_s,
                        backfill_days=backfill_days,
                    )
                )
            if path == '/api/capital_flow/stockdb_sync':
                d = body if isinstance(body, dict) else {}
                import subprocess
                from quant.analysis.capital_flow import get_stockdb_audit

                try:
                    days = int(d.get('days') or 400)
                except (TypeError, ValueError):
                    days = 400
                script = str(Path(__file__).resolve().parents[1] / 'scripts' / 'sync_etf_stockdb.py')
                root = str(Path(__file__).resolve().parents[1])
                try:
                    proc = subprocess.run(
                        [sys.executable, script, '--days', str(days), '--sleep', '0.25'],
                        cwd=root,
                        capture_output=True,
                        text=True,
                        timeout=int(d.get('timeout') or 900),
                        check=False,
                    )
                except Exception as exc:
                    return self._json({'ok': False, 'error': str(exc)}, 500)
                audit = get_stockdb_audit(include_series=False)
                return self._json({
                    'ok': proc.returncode == 0 and bool(audit.get('ok')),
                    'returncode': proc.returncode,
                    'stdout_tail': (proc.stdout or '')[-2000:],
                    'stderr_tail': (proc.stderr or '')[-1000:],
                    'audit': audit,
                })
            return self._err(404)
        except BrokenPipeError:
            return None
        except Exception:
            logging.exception('POST %s', path)
            return self._json({'error': 'internal_error'}, 500)


    def valuation_run(self, d):
        """企业估值运行（方案 V1.0 首期）。"""
        d = d if isinstance(d, dict) else {}
        symbol = (d.get('symbol') or d.get('code') or '').strip()
        if not symbol:
            return self._err(400, '缺少 symbol')
        try:
            from quant.valuation.engine import run_valuation
            out = run_valuation(
                symbol,
                valuation_date=d.get('valuation_date') or d.get('asof'),
                data_cutoff_date=d.get('data_cutoff_date'),
                company_type_override=d.get('company_type') or None,
                force_refresh=bool(d.get('force_refresh')),
                save=True,
                compare_run_id=(d.get('compare_run_id') or d.get('previous_run_id') or None),
            )
        except Exception:
            logging.exception('valuation run failed')
            return self._err(500, 'valuation_run_failed')
        return self._json(out)

    def valuation_approve(self, d):
        """C19-3：人工审核 APPROVED（角色+清单双闸；仅覆盖审核字段）。"""
        d = d if isinstance(d, dict) else {}
        run_id = (d.get('run_id') or '').strip()
        actor = (d.get('actor') or d.get('approved_by') or '').strip() or 'reviewer'
        actor_role = (d.get('actor_role') or d.get('role') or 'researcher').strip().lower()
        if not run_id:
            return self._err(400, '缺少 run_id')
        try:
            from quant.valuation.report import render_markdown
            from quant.valuation.sop import set_review_approved
            from quant.valuation.store import load_run, save_run
            data = load_run(run_id)
            if not data:
                return self._err(404, 'run 不存在')
            out = set_review_approved(data, actor=actor, actor_role=actor_role)
            out['report_markdown'] = render_markdown(out)
            # 审核态回写同一 run：计算快照不变，仅审查字段更新
            save_run(out, overwrite=True)
        except PermissionError as e:
            return self._err(403, str(e) or 'approve_denied')
        except Exception:
            logging.exception('valuation approve failed')
            return self._err(500, 'valuation_approve_failed')
        return self._json(out)

    def valuation_param_change_approve(self, d):
        """C19-1：审批参数变更单（不直接改生产 YAML）。"""
        d = d if isinstance(d, dict) else {}
        change_id = (d.get('change_id') or '').strip()
        approver = (d.get('approver') or d.get('actor') or '').strip() or 'reviewer'
        role = (d.get('role') or d.get('actor_role') or 'reviewer').strip().lower()
        if not change_id:
            return self._err(400, '缺少 change_id')
        try:
            from quant.valuation import param_audit as pa
            out = pa.approve_parameter_change(change_id, approver=approver, role=role)
        except FileNotFoundError:
            return self._err(404, 'change 不存在')
        except PermissionError as e:
            return self._err(403, str(e) or 'approve_denied')
        except ValueError as e:
            return self._err(400, str(e) or 'invalid_status')
        except Exception:
            logging.exception('param change approve failed')
            return self._err(500, 'param_change_approve_failed')
        return self._json({'ok': True, 'change': out})

    def valuation_param_change_reject(self, d):
        """C19-1：驳回参数变更单。"""
        d = d if isinstance(d, dict) else {}
        change_id = (d.get('change_id') or '').strip()
        approver = (d.get('approver') or d.get('actor') or '').strip() or 'reviewer'
        role = (d.get('role') or d.get('actor_role') or 'reviewer').strip().lower()
        reason = (d.get('reason') or d.get('note') or '').strip()
        if not change_id:
            return self._err(400, '缺少 change_id')
        try:
            from quant.valuation import param_audit as pa
            out = pa.reject_parameter_change(
                change_id, approver=approver, role=role, reason=reason
            )
        except FileNotFoundError:
            return self._err(404, 'change 不存在')
        except PermissionError as e:
            return self._err(403, str(e) or 'reject_denied')
        except Exception:
            logging.exception('param change reject failed')
            return self._err(500, 'param_change_reject_failed')
        return self._json({'ok': True, 'change': out})

    def valuation_param_change_promote(self, d):
        """C19-1：仅将已审批且到生效日的变更单标为 PROMOTED；不写生产 YAML。"""
        d = d if isinstance(d, dict) else {}
        change_id = (d.get('change_id') or '').strip()
        if not change_id:
            return self._err(400, '缺少 change_id')
        try:
            from quant.valuation import param_audit as pa
            ok, reason = pa.can_promote_to_production(change_id)
            if not ok:
                return self._err(403, reason or 'promote_denied')
            out = pa.mark_promoted(change_id)
        except FileNotFoundError:
            return self._err(404, 'change 不存在')
        except PermissionError as e:
            return self._err(403, str(e) or 'promote_denied')
        except Exception:
            logging.exception('param change promote failed')
            return self._err(500, 'param_change_promote_failed')
        return self._json({
            'ok': True,
            'change': out,
            'note': '已标记 PROMOTED；生产 YAML 须人工对照 diff 落盘，禁止自动改参',
        })

    def valuation_param_change_preview_apply(self, d):
        """对照 diff 预览拟写入 YAML（不落盘）。"""
        d = d if isinstance(d, dict) else {}
        change_id = (d.get('change_id') or '').strip()
        if not change_id:
            return self._err(400, '缺少 change_id')
        try:
            from quant.valuation.param_apply import preview_apply_change
            out = preview_apply_change(change_id)
            # 响应体可能较大：默认不回传完整 proposed_yaml，除非 verbose
            if not d.get('verbose'):
                out = {
                    k: v for k, v in out.items()
                    if k not in ('proposed_yaml', 'proposed_params')
                }
                out['yaml_omitted'] = True
        except FileNotFoundError:
            return self._err(404, 'change 不存在')
        except Exception:
            logging.exception('param change preview-apply failed')
            return self._err(500, 'param_change_preview_failed')
        return self._json(out)

    def valuation_param_change_apply_yaml(self, d):
        """显式确认后对照 diff 写入生产 YAML。"""
        d = d if isinstance(d, dict) else {}
        change_id = (d.get('change_id') or '').strip()
        confirm_token = (d.get('confirm_token') or '').strip()
        actor = (d.get('actor') or d.get('approver') or 'admin').strip() or 'admin'
        role = (d.get('role') or d.get('actor_role') or 'admin').strip().lower()
        if not change_id:
            return self._err(400, '缺少 change_id')
        try:
            from quant.valuation.param_apply import apply_change_to_yaml
            out = apply_change_to_yaml(
                change_id,
                confirm_token=confirm_token,
                actor=actor,
                role=role,
                mark_promoted=bool(d.get('mark_promoted', True)),
            )
        except FileNotFoundError as e:
            return self._err(404, str(e) or 'not_found')
        except PermissionError as e:
            return self._err(403, str(e) or 'apply_denied')
        except Exception:
            logging.exception('param change apply-yaml failed')
            return self._err(500, 'param_change_apply_failed')
        return self._json(out)

    def valuation_backtest_strict_loop(self, d):
        """C16：严格回测闭环（观测 → STRICT 误差 → 分组报告）。"""
        d = d if isinstance(d, dict) else {}
        observations = d.get('observations') or d.get('records') or []
        if not isinstance(observations, list):
            return self._err(400, 'observations 须为数组')
        try:
            from quant.valuation.backtest_loop import run_strict_backtest_loop
            out = run_strict_backtest_loop(
                observations,
                strict_only=bool(d.get('strict_only', True)),
                write=bool(d.get('write', False)),
                label=(d.get('label') or '').strip() or 'api',
            )
            # 默认不回传超长 markdown 全文，除非 verbose
            if not d.get('verbose'):
                md = out.get('report_markdown') or ''
                out = {
                    k: v for k, v in out.items()
                    if k != 'report_markdown'
                }
                out['report_markdown_preview'] = md[:1200]
                out['report_markdown_len'] = len(md)
        except Exception:
            logging.exception('valuation backtest strict-loop failed')
            return self._err(500, 'backtest_strict_loop_failed')
        return self._json({'ok': True, **out})

    def valuation_calibrate(self, d):
        """校准跑批：可生成 PENDING 变更单；永不直接写生产参数。"""
        d = d if isinstance(d, dict) else {}
        try:
            from quant.valuation.calibrate import run_calibration_batch
            from quant.valuation.params import load_parameters

            params = load_parameters()
            out = run_calibration_batch(
                current_params=params if isinstance(params, dict) else {},
                pe_samples_by_type=d.get('pe_samples_by_type') or d.get('pe_samples'),
                ev_ebitda_samples=d.get('ev_ebitda_samples') or d.get('ev_samples'),
                author=(d.get('author') or d.get('actor') or 'calibrator').strip()
                or 'calibrator',
                propose_change=bool(d.get('propose_change', True)),
                parameter_version=d.get('parameter_version'),
                min_samples=int(d.get('min_samples') or 5),
            )
        except Exception:
            logging.exception('valuation calibrate failed')
            return self._err(500, 'valuation_calibrate_failed')
        return self._json({'ok': True, **out})

    def analysis_multi_role(self, d):
        app = self._runtime()
        # P3-3 单股多角色分析：三角色并行，走 deep_model，结果落盘 runs/analysis_<id>.json
        code = (d.get('code') or '').strip()
        if not code: return self._err(400, '缺少 code')
        key = app._get_sensitive_setting('api_key', 'OPENAI_API_KEY')
        if not key: return self._err(400, 'API Key 未配置，请先在设置页填写')
        cfg = app.get_settings()
        from quant.analysis.multi_role import analyze
        try:
            r = analyze(code, (d.get('horizon') or '中期').strip() or '中期',
                        model=app._model_for(cfg, 'deep'), base_url=cfg['base_url'],
                        api_key=key, runs_dir=app.RUNS_D)
        except Exception:
            logging.exception('multi-role analysis failed')
            return self._err(502, 'analysis_failed')
        return self._json({'ok': True, 'analysis': r})


    def chat_archive(self, d):
        app = self._runtime()
        os.makedirs(app.ARCH_D, exist_ok=True)
        action = d.get('action', 'list')
        handlers = {
            'list': self._chat_archive_list,
            'day': self._chat_archive_day,
            'delete': self._chat_archive_delete,
            'search': self._chat_archive_search,
            'save': self._chat_archive_save,
        }
        handler = handlers.get(action)
        if handler is None:
            return self._err(400, '未知操作')
        return handler(app, d)

    def _chat_archive_list(self, app, _request):
        days = []
        for filename in sorted(os.listdir(app.ARCH_D), reverse=True):
            if not filename.endswith('.json'):
                continue
            archive = app._jd(os.path.join(app.ARCH_D, filename), {})
            chats = archive.get('chats', [])
            days.append({
                'date': filename[:-5],
                'chats': len(chats),
                'messages': sum(len(chat.get('messages', [])) for chat in chats),
            })
        return self._json({'days': days})

    def _chat_archive_date_path(self, app, request):
        date = re.sub(r'[^\d-]', '', str(request.get('date', '')))
        path = os.path.join(app.ARCH_D, date + '.json')
        return date, path

    def _chat_archive_day(self, app, request):
        date, path = self._chat_archive_date_path(app, request)
        if len(date) != 10 or not os.path.isfile(path):
            return self._err(404, '该日期没有存档')
        return self._json(app._jd(path, {}))

    def _chat_archive_delete(self, app, request):
        date, path = self._chat_archive_date_path(app, request)
        if len(date) != 10 or not os.path.isfile(path):
            return self._err(404, '该日期没有存档')
        os.remove(path)
        return self._json({'ok': True})

    def _chat_archive_search(self, app, request):
        query = (request.get('q') or '').strip()
        if not query:
            return self._json({'q': query, 'results': []})
        scope = request.get('scope') or 'all'
        results = []
        for filename in sorted(os.listdir(app.ARCH_D), reverse=True):
            if not filename.endswith('.json') or len(results) >= 100:
                continue
            archive = app._jd(os.path.join(app.ARCH_D, filename), {})
            for chat in archive.get('chats', []):
                self._append_chat_archive_search_results(
                    filename, chat, query, scope, results
                )
                if len(results) >= 100:
                    break
        return self._json({'q': query, 'results': results})

    def _append_chat_archive_search_results(
        self, filename, chat, query, scope, results
    ):
        query_lower = query.lower()
        title = chat.get('title', '')
        messages = chat.get('messages', [])
        if query_lower in title.lower():
            results.append({
                'date': filename[:-5], 'title': title, 'role': '', 'time': '',
                'snippet': '命中会话标题，共 %d 条消息' % len(messages),
            })
        if scope == 'title' or len(results) >= 100:
            return
        for message in messages:
            content = str(message.get('content', ''))
            if query_lower not in content.lower():
                continue
            index = content.lower().find(query_lower)
            if index > 30:
                snippet = '…' + content[max(0, index - 25):index + len(query) + 35]
            else:
                snippet = content[:60]
            results.append({
                'date': filename[:-5], 'title': title, 'role': message.get('role'),
                'time': message.get('time', ''), 'snippet': snippet,
            })
            if len(results) >= 100:
                return

    def _chat_archive_save(self, app, request):
        today = time.strftime('%Y-%m-%d')
        by_date = {}
        for chat in (request.get('chats') or [])[:20]:
            title = (chat.get('title') or '未命名会话')[:30]
            if not isinstance(chat.get('messages'), list):
                continue
            for message in chat['messages']:
                self._append_chat_archive_message(
                    message, title, today, by_date
                )
        for day, titles in by_date.items():
            payload = {'date': day, 'chats': [
                {'title': title, 'messages': messages}
                for title, messages in titles.items()
            ]}
            app._js(os.path.join(app.ARCH_D, day + '.json'), payload)
        return self._json({'ok': True, 'days': sorted(by_date)})

    def _append_chat_archive_message(self, message, title, today, by_date):
        valid_role = isinstance(message, dict) and message.get('role') in (
            'user', 'assistant'
        ) and message.get('content')
        if not valid_role:
            return
        day = str(message.get('date') or today)
        if not re.match(r'^\d{4}-\d{2}-\d{2}$', day):
            day = today
        by_date.setdefault(day, {}).setdefault(title, []).append({
            'role': message['role'],
            'content': str(message['content'])[:4000],
            'time': message.get('time', ''),
        })


    def save_settings(self, d):
        app = self._runtime()
        from quant.common.url_security import allowed_hosts_from_env, validate_https_url

        cur = app._jd(app.SETTINGS_P, {})
        for k in ('model', 'base_url', 'temperature', 'system_prompt',
                  'data_source', 'data_source_url', 'fast_model', 'deep_model'):
            if k in d and d[k] not in (None, ''):
                # F-1：前端发来的是脱敏值（含 *），表示用户未修改该字段，不覆盖磁盘明文
                # 仅当值不含 * 时才视为真实输入并覆盖（保护既有明文不被脱敏回写清空）
                v = d[k]
                if isinstance(v, str) and '*' in v:
                    continue
                if k == 'data_source':
                    from quant.services.backtest_service_config import (
                        ALLOWED_DATA_SOURCES,
                    )
                    if str(v) not in ALLOWED_DATA_SOURCES:
                        return self._err(
                            400,
                            f"不支持的 data_source: {v!r}；"
                            f"允许 {sorted(ALLOWED_DATA_SOURCES)}",
                        )
                if k in ('base_url', 'data_source_url'):
                    try:
                        validate_https_url(v, allowed_hosts=allowed_hosts_from_env())
                    except ValueError as exc:
                        return self._err(400, str(exc))
                cur[k] = v
        for k in ('data_source_key', 'api_key'):
            if k in d and d[k] not in (None, ''):
                v = d[k]
                # 脱敏回显表示用户未修改该密钥，保留当前进程内值。
                if isinstance(v, str) and '*' in v:
                    continue
                with app._SENSITIVE_SETTINGS_LOCK:
                    app._SENSITIVE_SETTINGS[k] = str(v)
            # 同步剥离历史版本写入的明文密钥。
            cur.pop(k, None)
        # P3-2：providers 为厂商 profile 列表，逐项校验结构后整体替换
        if 'providers' in d and isinstance(d['providers'], list):
            valid = [p for p in d['providers'] if isinstance(p, dict)
                     and p.get('name') and isinstance(p.get('models'), list)]
            cur['providers'] = valid
        app._js(app.SETTINGS_P, cur)
        return self._json({'ok': True, 'settings': app.get_settings()})

    def _llm_ping_stream_once(self, app, *, base, headers, model, timeout=25):
        """流式首包探测：部分网关对非流式会挂起，SSE 首 token 更可靠。"""
        payload = json.dumps({
            'model': model,
            'messages': [{'role': 'user', 'content': 'ping'}],
            'temperature': 0,
            'stream': True,
            'max_tokens': 8,
        }).encode('utf-8')
        req = app.Request(
            base + '/chat/completions',
            data=payload,
            headers={**headers, 'Accept': 'text/event-stream'},
        )
        chunks = []
        with app.urlopen(req, timeout=timeout) as resp:
            while len(chunks) < 64:
                raw = resp.read(1024)
                if not raw:
                    break
                chunks.append(raw)
                buf = b''.join(chunks)
                if b'data:' not in buf:
                    continue
                text = buf.decode('utf-8', 'ignore')
                for block in text.split('\n\n'):
                    line = block.strip()
                    if not line.startswith('data:'):
                        continue
                    data = line[5:].strip()
                    if not data or data == '[DONE]':
                        continue
                    try:
                        obj = json.loads(data)
                    except Exception:
                        continue
                    if obj.get('error'):
                        err = obj['error']
                        msg = err.get('message') if isinstance(err, dict) else str(err)
                        raise RuntimeError(msg or 'stream error')
                    choice = (obj.get('choices') or [{}])[0]
                    delta = (
                        ((choice.get('delta') or {}).get('content'))
                        or ((choice.get('message') or {}).get('content'))
                        or ''
                    )
                    if delta:
                        return str(delta)
        raise TimeoutError(f'流式首包超时（{timeout}s），模型={model}')

    def llm_ping(self, d):
        """先 /models 验钥，再流式首包验模型（快模型失败则回退主模型）。"""
        return run_llm_ping(self, self._runtime(), d)

    def strategies(self, d):
        app = self._runtime()
        st = app.load_strategies(); act = d.get('action', 'list')
        items = st['items']
        if act == 'list': return self._json(st)
        if act == 'parse':
            text = (d.get('text') or '').strip()
            if not text: return self._err(400, '描述为空')
            # 第一步：确定性格式识别（通达信选股/副图公式、显式数字），不依赖 LLM
            # F21-16.4：parse 统一走 StrategyParser，app_server 不直接解析
            from quant.backtest.strategy_parser import StrategyParser
            from quant.exceptions import ConfigurationError
            rv = StrategyParser().parse_rule(text)
            if rv: return self._json({'ok': True, 'via': 'rule', 'strategy': rv})
            # 第二步：交给大模型解析
            key = app._get_sensitive_setting('api_key', 'OPENAI_API_KEY')
            if not key: return self._err(400, 'API Key 未配置，请先在设置页填写')
            cfg = app.get_settings()
            sys_p = (
                '你是一个策略解析器。用户用中文自然语言描述一个股票交易策略，'
                '你只输出一个 JSON 对象（不要任何多余文字、不要代码围栏），格式：'
                '{"name":"策略名(简短)",'
                '"type":"ma_cross|macd|kdj|rsi|boll 之一",'
                '"params":对应类型的参数,'
                '"desc":"一句话说明"}\n'
                '类型与参数: ma_cross=>{"short":5,"long":20}; macd=>{"fast":12,"slow":26,"sig":9}; '
                'kdj=>{"n":9,"m1":3,"m2":3}; rsi=>{"n":14,"low":30,"high":70}; boll=>{"n":20,"k":2}。'
                '规则：均线交叉/金叉死叉用ma_cross；MACD用macd；KDJ随机指标用kdj；'
                'RSI超买超卖用rsi；布林带/布林通道用boll。未明确参数用默认。参数必须是数字。'
            )
            payload = json.dumps({'model': app._model_for(cfg),
                'messages': [{'role': 'system', 'content': sys_p}, {'role': 'user', 'content': text}],
                'temperature': 0.1, 'stream': False}).encode('utf-8')
            req = app.Request(cfg['base_url'].rstrip('/') + '/chat/completions', data=payload,
                          headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
            try:
                with app.urlopen(req, timeout=60) as resp:
                    out = json.loads(resp.read().decode('utf-8', 'ignore'))
                content = out['choices'][0]['message'].get('content', '').strip()
            except Exception:
                return self._err(502, 'model_call_failed')
            try:
                p = StrategyParser.normalize_llm_output(content, fallback_name=text[:12])
            except ConfigurationError as e:
                return self._err(422, str(e))
            return self._json({'ok': True, 'strategy': p})
        if act == 'create':
            s = {'id': uuid.uuid4().hex[:10], 'name': d.get('name', '未命名').strip() or '未命名',
                 'type': d.get('type', 'ma_cross'), 'params': d.get('params', {}),
                 'desc': d.get('desc', ''), 'created': int(time.time())}
            items.append(s); app._js(app.STRAT_P, st)
            return self._json({'ok': True, 'strategy': s})
        if act == 'update':
            sid = d.get('id')
            for s in items:
                if s['id'] == sid:
                    for k in ('name', 'type', 'params', 'desc'):
                        if k in d: s[k] = d[k]
                    app._js(app.STRAT_P, st); return self._json({'ok': True, 'strategy': s})
            return self._err(404, '策略不存在')
        if act == 'delete':
            sid = d.get('id')
            st['items'] = [s for s in items if s['id'] != sid]
            app._js(app.STRAT_P, st); return self._json({'ok': True})
        return self._err(400, '未知操作')

    def strategies_assembled(self, d):
        """持久化装配策略模板（与 strategies.json 并列）。"""
        from quant.backtest.strategies.assembled_presets import (
            list_preset_summaries,
            save_assembled_item,
        )
        from quant.exceptions import ConfigurationError

        act = d.get('action', 'list')
        if act == 'list':
            return self._json({'ok': True, 'strategies': list_preset_summaries()})
        if act in ('create', 'upsert', 'save'):
            item = {
                'name': d.get('name'),
                'kind': d.get('kind', 'single'),
                'desc': d.get('desc', ''),
            }
            if item['kind'] == 'book':
                item['strategies'] = d.get('strategies') or []
            else:
                item['spec'] = d.get('spec')
            try:
                path = save_assembled_item(item)
            except ConfigurationError as e:
                return self._err(400, str(e))
            return self._json({'ok': True, 'path': str(path), 'strategy': item})
        return self._err(400, '未知操作')

    def strategies_conversion_pool(self, d):
        """A 股转换策略池（与 ETF 日更 / strategies.json 分离）。"""
        from quant.backtest.strategies.conversion_pool import (
            delete_item,
            get_item,
            list_items,
            set_status,
            summarize,
            upsert_item,
        )

        act = (d.get('action') or 'list').strip()
        if act == 'list':
            return self._json({
                'ok': True,
                **summarize(),
                'items': list_items(status=d.get('status')),
            })
        if act == 'get':
            row = get_item(d.get('id') or '')
            if not row:
                return self._err(404, '转换策略不存在')
            return self._json({'ok': True, 'item': row})
        if act in ('create', 'upsert', 'save', 'update'):
            try:
                item = upsert_item(d.get('item') or d)
            except ValueError as e:
                return self._err(400, str(e))
            return self._json({'ok': True, 'item': item, **summarize()})
        if act == 'set_status':
            try:
                item = set_status(d.get('id') or '', d.get('status') or '')
            except ValueError as e:
                return self._err(400, str(e))
            if item is None:
                return self._err(404, '转换策略不存在')
            return self._json({'ok': True, 'item': item, **summarize()})
        if act == 'delete':
            ok = delete_item(d.get('id') or '')
            if not ok:
                return self._err(404, '转换策略不存在')
            return self._json({'ok': True, **summarize()})
        return self._err(400, '未知操作')

    def backtest(self, d):
        self._runtime()
        """M0 路由：app_server → BacktestService → (run_service | app.core.run_engine)。

        M0 行为完全保真（M-1 行为不变），架构上加 BacktestService 路由。
        """
        # M0：路由经 Service，行为完全不变（前端契约零差异）
        # F21-16.3：request → LegacyBacktestAdapter → BacktestService
        from quant.exceptions import ConfigurationError
        from quant.services import BacktestService
        from quant.store.legacy_adapter import LegacyBacktestAdapter
        try:
            canonical = LegacyBacktestAdapter.from_request(d)
            for k in ('engine_version', '_dual_track', 'submit_to_store',
                      'evaluate_integrity', 'strategy_name', 'random_seed',
                      'execution', 'cost', 'strategy_id', 'strategy_version',
                      'assembled', 'assembled_name', 'spec', 'strategy_weights',
                      'portfolio', 'data_source', 'snapshot_id'):
                if k in d:
                    canonical[k] = d[k]
            if 'cost' in d:
                # M2：cost 块存在时，Adapter 合成的默认 fee/slippage 不得遮蔽
                canonical.pop('fee', None)
                canonical.pop('slippage', None)
            svc = BacktestService()
            result = svc.run(canonical)
            return self._json(result)
        except (ValueError, ConfigurationError) as e:
            return self._json({"error": str(e)}, 400)
        except Exception as e:
            # 前视/配置类错误应对用户可见，勿一律 internal_error
            name = type(e).__name__
            if name in ("LookAheadViolation", "QuantError", "ConfigurationError"):
                logging.warning("BacktestService.run() rejected: %s", e)
                return self._json({"error": str(e)}, 400)
            logging.exception("BacktestService.run() failed")
            return self._json({"error": "internal_error"}, 500)

    def backtest_optimize(self, d):
        """Validate parameter grid search request."""
        strategy = d.get("strategy", "")
        code = d.get("code", "")
        param_grid = d.get("param_grid", {})
        sort_by = d.get("sort_by", "sharpe")

        if not strategy:
            return self._json({'error': 'strategy is required'}, 400)
        if not code:
            return self._json({'error': 'code is required'}, 400)
        if not isinstance(param_grid, dict) or not param_grid:
            return self._json({'error': 'param_grid must be a non-empty object'}, 400)

        total = 1
        for name, values in param_grid.items():
            if not isinstance(values, list) or len(values) == 0:
                return self._json({'error': f'param_grid[{name}] must be non-empty'}, 400)
            total *= len(values)

        if total > 50:
            return self._json({'error': f'grid produces {total} combinations (max 50)'}, 400)

        return self._json({
            'ok': True,
            'strategy': strategy,
            'total_combinations': total,
            'sort_by': sort_by,
            'note': 'Use run_grid_search service for full optimization',
        })

    def dashboard(self, d):
        app = self._runtime()
        """P3：生成统一看板。默认取最近一次回测 run，产出 deploy/dashboard/<ts>.html。

        body 可选 run_id（回测记录 ID，不带 .json）。返回 {ok, path, file, run_id}。
        """
        rid = (d.get('run_id') or '').strip()
        if not rid:
            runs = []
            if os.path.isdir(app.RUNS_D):
                runs = sorted((f[:-5] for f in os.listdir(app.RUNS_D)
                               if f.endswith('.json')), reverse=True)
            if not runs:
                return self._err(404, '本机还没有回测记录，请先运行一次回测')
            rid = runs[0]
        if not re.fullmatch(r'[0-9A-Za-z_-]+', rid or ''):
            return self._err(400, 'run_id 不合法')
        from quant.services.backtest_service import render_unified_dashboard
        out_dir = os.path.join(app.DATA, 'dashboard')
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, time.strftime('%Y%m%d_%H%M%S') + '.html')
        try:
            path = render_unified_dashboard(run_id=rid, output_path=out)
        except Exception:
            logging.exception('render_unified_dashboard failed')
            return self._err(502, 'dashboard_generation_failed')
        return self._json({'ok': True, 'path': path,
                           'file': os.path.basename(path), 'run_id': rid})


    def pools_api(self, d):
        return handle_pools_api(self, self._runtime(), d)


    def portfolio(self, d):
        app = self._runtime()
        act = d.get('action', 'view')
        pf = app._jd(app.PORTF_P, {'holdings': [], 'cash': 0})
        if act == 'add':
            code = app.core.norm_code((d.get('code') or '').strip())
            if not code: return self._json({'error': '请填写代码'}, 400)
            for h in pf['holdings']:
                if h['code'] == code:
                    old = h['shares']; ns = old + float(d.get('shares', 0))
                    h['cost'] = (h['cost'] * old + float(d.get('cost', 0)) * float(d.get('shares', 0))) / ns if ns else 0
                    h['shares'] = ns
                    app._js(app.PORTF_P, pf); return self._json(app.portfolio_view(pf))
            q = app._cached_tencent_quotes([code]).get(code, {})
            pf['holdings'].append({'code': code, 'name': d.get('name') or q.get('name', code),
                                   'shares': float(d.get('shares', 0)), 'cost': float(d.get('cost', 0))})
            app._js(app.PORTF_P, pf); return self._json(app.portfolio_view(pf))
        if act == 'remove':
            code = app.core.norm_code((d.get('code') or '').strip())
            pf['holdings'] = [h for h in pf['holdings'] if h['code'] != code]
            app._js(app.PORTF_P, pf); return self._json(app.portfolio_view(pf))
        if act == 'set_cash':
            pf['cash'] = float(d.get('cash', 0)); app._js(app.PORTF_P, pf)
            return self._json(app.portfolio_view(pf))
        return self._json(app.portfolio_view(pf))
