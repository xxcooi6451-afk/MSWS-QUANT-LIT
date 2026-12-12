"""Factor-library HTTP route handlers."""
from __future__ import annotations

import contextlib
import logging
from urllib.parse import parse_qs

import numpy as np

from quant.data.factor_store import load_factor_panel, load_price_panel
from quant.factors.mining import evaluate_batch, evaluate_factor
from quant.factors.mining import extended_metrics as em
from quant.factors.mining import purged_cv as pcv
from quant.factors_zoo.evaluation.risk_metrics import (
    compute_historical_var,
    compute_max_drawdown,
    compute_monte_carlo_var,
    run_stress_test,
)
from quant.factors_zoo.visualization.charts import generate_factor_tear_sheet
from quant.services.factor_catalog import (
    factor_detail,
    list_factor_catalog,
    list_factor_leaderboard,
)
from quant.services.factor_correlation import compute_stored_factor_correlation
from quant.services.factor_mining import get_default_task_manager
from quant.services.factor_orthogonalization import orthogonalize_panels
from quant.services.research_run import get_default_research_run_service


class FactorRouteMixin:
    """GET routes for the merged factor catalog and mining diagnostics."""


    def _handle_purged_cv(self, u):
        """Purged K-Fold / CPCV cross-validation for overfitting detection."""
        q = parse_qs(u.query)
        factor_name = q.get("name", [""])[0]
        if not factor_name:
            return self._err(400, "name 参数必填")
        try:
            n_splits = int(q.get("n_splits", ["5"])[0])
            embargo_pct = float(q.get("embargo_pct", ["0.01"])[0])
            purge_pct = float(q.get("purge_pct", ["0.01"])[0])
            combinatorial = q.get("combinatorial", ["false"])[0].lower() == "true"
            n_test_splits = int(q.get("n_test_splits", ["2"])[0])

            # Load factor panel
            factor_panel = load_factor_panel(factor_name)
            if factor_panel is None or factor_panel.empty:
                return self._err(404, "因子数据不存在或为空")
            price_panel = load_price_panel(factor_panel.columns.tolist())
            if price_panel is None or price_panel.empty:
                return self._err(404, "价格数据不存在或为空")

            # Forward returns
            forward_returns = price_panel.pct_change(5).shift(-5)
            common_dates = factor_panel.index.intersection(forward_returns.index)
            common_assets = factor_panel.columns.intersection(forward_returns.columns)
            factor_panel = factor_panel.loc[common_dates, common_assets]
            forward_returns = forward_returns.loc[common_dates, common_assets]

            if combinatorial:
                result = pcv.run_combinatorial_purged_cv(
                    factor_panel, forward_returns, pcv.scoring_fn_ic,
                    n_splits=n_splits, n_test_splits=n_test_splits,
                    embargo_pct=embargo_pct, purge_pct=purge_pct
                )
            else:
                result = pcv.run_purged_kfold_cv(
                    factor_panel, forward_returns, pcv.scoring_fn_ic,
                    n_splits=n_splits, embargo_pct=embargo_pct, purge_pct=purge_pct
                )

            self._json({"ok": True, "factor": factor_name, "result": result.to_dict()})
        except KeyError:
            return self._err(404, "因子不存在")
        except ValueError as ve:
            return self._err(400, str(ve))
        except Exception:
            logging.exception("purged cv failed for %s", factor_name)
            return self._err(500, "internal_error")

    def _handle_extended_metrics(self, u):
        """Extended factor metrics: quantile returns, turnover, crowding, stability, scorecard."""
        q = parse_qs(u.query)
        factor_name = q.get('name', [''])[0]
        if not factor_name:
            return self._err(400, 'name 参数必填')
        try:
            # Load factor panel
            factor_panel = load_factor_panel(factor_name)
            if factor_panel is None or factor_panel.empty:
                return self._err(404, '因子数据不存在或为空')
            price_panel = load_price_panel(factor_panel.columns.tolist())
            if price_panel is None or price_panel.empty:
                return self._err(404, '价格数据不存在或为空')

            # Forward returns
            forward_returns = price_panel.pct_change(5).shift(-5)
            common_dates = factor_panel.index.intersection(forward_returns.index)
            common_assets = factor_panel.columns.intersection(forward_returns.columns)
            factor_panel = factor_panel.loc[common_dates, common_assets]
            forward_returns = forward_returns.loc[common_dates, common_assets]

            # Load volume/price for turnover capacity
            volume_panel = None
            price_panel_ = price_panel.loc[common_dates, common_assets]
            try:
                from quant.data.factor_store import load_volume_panel
                volume_panel = load_volume_panel(factor_panel.columns.tolist())
                if volume_panel is not None:
                    volume_panel = volume_panel.loc[common_dates, common_assets]
            except Exception:
                pass

            metrics_type = q.get('type', ['all'])[0]
            result = {'ok': True, 'factor': factor_name, 'metrics': {}}

            if metrics_type in ('all', 'quantile'):
                qr = em.analyze_quantile_returns(factor_panel, forward_returns, n_quantiles=10)
                result['metrics']['quantile'] = qr.to_dict()

            if metrics_type in ('all', 'turnover'):
                if volume_panel is not None and price_panel_ is not None:
                    tr = em.analyze_turnover_capacity(factor_panel, volume_panel, price_panel_, n_quantiles=5)
                    result['metrics']['turnover'] = tr.to_dict()
                else:
                    result['metrics']['turnover'] = {'error': '缺少成交量/价格数据'}

            if metrics_type in ('all', 'crowding'):
                # Load peer factors from catalog
                from quant.services.factor_catalog import list_factor_catalog
                peer_factors = {}
                catalog = list_factor_catalog(category='generated')
                for f in catalog.get('factors', [])[:5]:
                    pf = load_factor_panel(f['id'])
                    if pf is not None and not pf.empty:
                        pf_aligned = pf.loc[common_dates, common_assets]
                        if not pf_aligned.empty:
                            peer_factors[f['id']] = pf_aligned
                if peer_factors:
                    cr = em.analyze_crowding_overlap(factor_panel, peer_factors)
                    result['metrics']['crowding'] = cr.to_dict()
                else:
                    result['metrics']['crowding'] = {'error': '无同类因子可比较'}

            if metrics_type in ('all', 'stability'):
                sr = em.analyze_stability_robustness(factor_panel, forward_returns)
                result['metrics']['stability'] = sr.to_dict()

            if metrics_type in ('all', 'scorecard'):
                sc = em.generate_factor_scorecard(factor_name, factor_panel, forward_returns,
                    volume=volume_panel, price=price_panel_, peer_factors=peer_factors if 'peer_factors' in locals() else None)
                result['metrics']['scorecard'] = sc.to_dict()

            self._json(result)
        except KeyError:
            return self._err(404, '因子不存在')
        except Exception:
            logging.exception('extended metrics failed for %s', factor_name)
            return self._err(500, 'internal_error')

    def _handle_batch_evaluate(self, u):
        """Batch evaluate multiple factors with extended metrics."""
        q = parse_qs(u.query)
        category = q.get('category', ['generated'])[0]
        limit = q.get('limit', ['20'])[0]
        try:
            limit = max(1, min(50, int(limit)))
        except (TypeError, ValueError):
            return self._err(400, 'limit 参数非法')

        try:
            from quant.services.factor_catalog import list_factor_catalog
            catalog = list_factor_catalog(category=category)
            factors = catalog.get('factors', [])[:limit]

            results = []
            for f in factors:
                factor_name = f['id']
                factor_panel = load_factor_panel(factor_name)
                if factor_panel is None or factor_panel.empty:
                    continue
                price_panel = load_price_panel(factor_panel.columns.tolist())
                if price_panel is None or price_panel.empty:
                    continue
                forward_returns = price_panel.pct_change(5).shift(-5)
                common_dates = factor_panel.index.intersection(forward_returns.index)
                common_assets = factor_panel.columns.intersection(forward_returns.columns)
                factor_panel = factor_panel.loc[common_dates, common_assets]
                forward_returns = forward_returns.loc[common_dates, common_assets]

                try:
                    scorecard = em.generate_factor_scorecard(factor_name, factor_panel, forward_returns)
                    results.append({
                        'factor': factor_name,
                        'score': scorecard.total_score,
                        'quality': scorecard.quality.value,
                        'ic_score': scorecard.ic_score,
                        'quantile_score': scorecard.quantile_score,
                        'turnover_score': scorecard.turnover_score,
                        'crowding_score': scorecard.crowding_score,
                        'stability_score': scorecard.stability_score,
                    })
                except Exception:
                    continue

            self._json({'ok': True, 'count': len(results), 'results': results})
        except Exception:
            logging.exception('batch evaluate failed')
            return self._err(500, 'internal_error')

    def _handle_task_history(self, u):
        """List mining task history."""
        try:
            task_manager = get_default_task_manager()
            tasks = task_manager.list_tasks()
            task_list = []
            for task in tasks:
                task_list.append({
                    'task_id': task.task_id,
                    'status': task.status,
                    'progress': task.progress,
                    'stage': task.stage,
                    'stage_history': task.stage_history,
                    'engine': task.input_params.get('engine', 'legacy'),
                    'kind': task.input_params.get('kind', 'factor_mining'),
                    'attempt': task.attempt,
                    'parent_task_id': task.parent_task_id,
                    'root_task_id': task.root_task_id,
                    'retried_task_id': task.retried_task_id,
                    'can_cancel': task_manager.can_cancel(task),
                    'can_retry': task_manager.can_retry(task.task_id),
                    'budget': task.input_params.get('budget', {}),
                    'created_at': task.created_at,
                    'updated_at': task.updated_at,
                    'input_params': task.input_params,
                    'result_summary': {
                        'candidates_evaluated': task.result.get('candidates_evaluated', 0) if task.result else 0,
                        'saved_count': task.result.get('saved_count', 0) if task.result else 0,
                        'candidate_count': task.result.get('candidate_count', 0) if task.result else 0,
                    } if task.result else None,
                    'error': task.error,
                })
            # Sort by created_at desc
            task_list.sort(key=lambda x: x['created_at'], reverse=True)
            self._json({'ok': True, 'count': len(task_list), 'tasks': task_list})
        except Exception:
            logging.exception('task history failed')
            return self._err(500, 'internal_error')

    def _handle_task_stream(self, u):
        """SSE stream for real-time mining task progress."""
        q = parse_qs(u.query)
        task_id = q.get("id", [""])[0]
        if not task_id:
            return self._err(400, "id 参数必填")

        task_manager = get_default_task_manager()
        task = task_manager.get_task(task_id)
        if not task:
            return self._err(404, "任务不存在")

        # SSE headers
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True

        import json
        import time
        def write_event(data, event=None):
            lines = []
            if event:
                lines.append(f"event: {event}")
            lines.append(f"data: {json.dumps(data, ensure_ascii=False)}")
            lines.append("")
            self.wfile.write(("\n".join(lines) + "\n").encode("utf-8"))
            self.wfile.flush()

        # Initial state
        write_event({
            "type": "connected",
            "task_id": task_id,
            "status": task.status,
            "progress": task.progress,
            "stage": task.stage,
            "stage_history": task.stage_history,
            "budget": task.input_params.get('budget', {}),
            "created_at": task.created_at,
        }, "connected")

        # Poll for updates
        last_updated = task.updated_at
        last_progress = task.progress
        last_status = task.status

        while task.status in ("pending", "running", "cancelling"):
            time.sleep(0.5)
            task_manager.refresh()
            task = task_manager.get_task(task_id)
            if not task:
                break

            # Send update if changed
            if task.updated_at != last_updated or task.progress != last_progress or task.status != last_status:
                write_event({
                    "type": "progress",
                    "task_id": task_id,
                    "status": task.status,
                    "progress": task.progress,
                    "stage": task.stage,
                    "stage_history": task.stage_history,
                    "budget": task.input_params.get('budget', {}),
                    "updated_at": task.updated_at,
                    "result": task.result if task.status == "completed" else None,
                    "error": task.error if task.status in {"failed", "interrupted"} else None,
                }, "progress")
                last_updated = task.updated_at
                last_progress = task.progress
                last_status = task.status

            # Heartbeat every 10 seconds
            if int(time.time()) % 10 == 0:
                write_event({"type": "heartbeat", "ts": time.time()}, "heartbeat")

        # Final state
        write_event({
            "type": task.status,
            "task_id": task_id,
            "status": task.status,
            "progress": 1.0 if task.status == "completed" else task.progress,
            "stage": task.stage,
            "stage_history": task.stage_history,
            "budget": task.input_params.get('budget', {}),
            "result": task.result,
            "error": task.error,
        }, "done")
        return None


    def _handle_factor_diagnostics(self, u):
        """Factor diagnostics (IC analysis, decay, etc)."""
        q = parse_qs(u.query)
        factor_name = q.get('name', [''])[0]
        if not factor_name:
            return self._err(400, 'name 参数必填')
        try:
            factor_panel = load_factor_panel(factor_name)
            if factor_panel is None or factor_panel.empty:
                return self._err(404, '因子数据不存在或为空')
            price_panel = load_price_panel(factor_panel.columns.tolist())
            if price_panel is None or price_panel.empty:
                return self._err(404, '价格数据不存在或为空')

            forward_returns = price_panel.pct_change(5).shift(-5)
            common_dates = factor_panel.index.intersection(forward_returns.index)
            common_assets = factor_panel.columns.intersection(forward_returns.columns)
            factor_panel = factor_panel.loc[common_dates, common_assets]
            forward_returns = forward_returns.loc[common_dates, common_assets]

            # IC evaluation
            ic_report = evaluate_factor(factor_panel.mean(axis=1), forward_returns.mean(axis=1))
            batch_report = evaluate_batch(factor_panel, forward_returns)

            self._json({
                'ok': True,
                'factor': factor_name,
                'ic_report': {
                    'ic_mean': ic_report.ic_mean,
                    'ic_std': ic_report.ic_std,
                    'icir': ic_report.icir,
                    't_stat': ic_report.t_stat,
                    'p_value': ic_report.p_value,
                    'rating': ic_report.rating,
                },
                'batch_summary': {
                    'n_factors': len(batch_report),
                    'avg_icir': float(np.mean([r.icir for r in batch_report])) if batch_report else 0,
                    'avg_ic_mean': float(np.mean([r.ic_mean for r in batch_report])) if batch_report else 0,
                }
            })
        except KeyError:
            return self._err(404, '因子不存在')
        except Exception:
            logging.exception('factor diagnostics failed for %s', factor_name)
            return self._err(500, 'internal_error')

    def _handle_factor_list(self, u):
        """List available factors from the factor zoo."""
        category = parse_qs(u.query).get('category', ['all'])[0]
        try:
            self._json(list_factor_catalog(category=category))
        except ValueError as exc:
            self._err(400, str(exc))
        except Exception:
            logging.exception('factor list failed')
            self._json({'error': 'internal_error'}, 500)

    def _handle_factor_detail(self, u):
        """Return formula, source code, and metrics for one factor."""
        factor_id = parse_qs(u.query).get('id', [''])[0]
        try:
            self._json({'ok': True, 'factor': factor_detail(factor_id)})
        except KeyError:
            self._err(404, '未找到该因子')
        except Exception:
            logging.exception('factor detail failed for %s', factor_id)
            self._err(500, 'internal_error')

    def _handle_factor_ranking(self, u):
        """Rank factors by persisted IC performance."""
        q = parse_qs(u.query)
        sort_by = q.get('sort_by', ['icir'])[0]
        category = q.get('category', ['all'])[0]

        try:
            if sort_by not in ('icir', 'ic_mean', 'name'):
                return self._err(400, 'sort_by 参数非法')
            try:
                top_n = max(1, min(100, int(q.get('top_n', ['20'])[0])))
            except (TypeError, ValueError):
                return self._err(400, 'top_n 参数非法')

            factors = list_factor_catalog(category=category)['factors']
            rankings = [_ranking_entry(factor) for factor in factors]
            if sort_by == 'name':
                rankings.sort(key=lambda item: item['name'])
            else:
                rankings.sort(key=lambda item: abs(item[sort_by]), reverse=True)
            rankings = rankings[:top_n]
            self._json({
                'ok': True,
                'count': len(rankings),
                'sort_by': sort_by,
                'top_n': top_n,
                'rankings': rankings,
            })
        except ValueError as exc:
            self._err(400, str(exc))
        except Exception:
            logging.exception('factor ranking failed')
            self._json({'error': 'internal_error'}, 500)

    def _handle_factor_correlation(self, u):
        """Return pairwise correlation and redundancy for stored factors."""
        q = parse_qs(u.query)
        try:
            limit = max(2, min(30, int(q.get('limit', ['10'])[0])))
            threshold = float(q.get('threshold', ['0.8'])[0])
            method = q.get('method', ['spearman'])[0]
            self._json(compute_stored_factor_correlation(
                limit=limit,
                threshold=threshold,
                method=method,
            ))
        except (TypeError, ValueError) as exc:
            self._err(400, str(exc))
        except Exception:
            logging.exception('factor correlation failed')
            self._json({'error': 'internal_error'}, 500)

    def _handle_factor_leaderboard(self, u):
        """Return generated factors ranked by persisted composite score."""
        q = parse_qs(u.query)
        try:
            limit = max(1, min(100, int(q.get('limit', ['20'])[0])))
        except (TypeError, ValueError):
            return self._err(400, 'limit 参数非法')
        try:
            offset = max(0, int(q.get('offset', ['0'])[0]))
        except (TypeError, ValueError):
            return self._err(400, 'offset 参数非法')
        try:
            self._json(list_factor_leaderboard(
                category=q.get('category', ['generated'])[0],
                limit=limit,
                query=q.get('query', [''])[0],
                sort_by=q.get('sort_by', ['composite_score'])[0],
                offset=offset,
            ))
        except ValueError:
            return self._err(400, '参数非法')
        except Exception:
            logging.exception('factor leaderboard failed')
            return self._err(500, 'internal_error')

    def _handle_factor_tear_sheet(self, u):
        """Return alphalens-style tear sheet data for a factor."""
        q = parse_qs(u.query)
        factor_name = q.get('name', [''])[0]
        if not factor_name:
            return self._err(400, 'name 参数必填')
        try:
            from quant.data.factor_store import load_factor_panel, load_price_panel
            factor_panel = load_factor_panel(factor_name)
            if factor_panel is None or factor_panel.empty:
                return self._err(404, '因子数据不存在或为空')
            price_panel = load_price_panel(factor_panel.columns.tolist())
            if price_panel is None or price_panel.empty:
                return self._err(404, '价格数据不存在或为空')
            data = generate_factor_tear_sheet(factor_name, factor_panel, price_panel, '/tmp')
            self._json({'ok': True, 'tear_sheet': data})
        except KeyError:
            return self._err(404, '因子不存在')
        except Exception:
            logging.exception('tear sheet failed for %s', factor_name)
            return self._err(500, 'internal_error')

    def _handle_risk_dashboard(self, u):
        """Return risk dashboard data for a portfolio/factor."""
        q = parse_qs(u.query)
        portfolio_name = q.get('portfolio', [''])[0]
        if not portfolio_name:
            return self._err(400, 'portfolio 参数必填')
        try:
            # Load factor panel (use first factor as proxy for portfolio)
            factor_panel = load_factor_panel(portfolio_name)
            if factor_panel is None or factor_panel.empty:
                return self._err(404, '投资组合数据不存在或为空')
            price_panel = load_price_panel(factor_panel.columns.tolist())
            if price_panel is None or price_panel.empty:
                return self._err(404, '价格数据不存在或为空')

            # Use first factor's returns as portfolio proxy
            factor_returns = factor_panel.iloc[:, 0].pct_change().dropna()
            price_returns = price_panel.iloc[:, 0].pct_change().dropna()

            # Align dates
            common_dates = factor_returns.index.intersection(price_returns.index)
            if len(common_dates) < 30:
                return self._err(400, '数据不足，无法计算风险指标')

            factor_returns.loc[common_dates]
            price_rets = price_returns.loc[common_dates]

            # Historical VaR/CVaR
            var_result = compute_historical_var(price_rets, 0.95)

            # Monte Carlo
            mc_result = compute_monte_carlo_var(price_rets, n_paths=5000, seed=42)

            # Max drawdown
            max_dd = compute_max_drawdown(price_rets)

            # Volatility (annualized)
            vol = float(price_rets.std() * (252 ** 0.5))

            # Stress test (use factor panel)
            factor_rets_panel = factor_panel.loc[common_dates].pct_change().dropna()
            price_rets_panel = price_panel.loc[common_dates].pct_change().dropna()
            common_dates2 = factor_rets_panel.index.intersection(price_rets_panel.index)
            if len(common_dates2) >= 60:
                factor_rets_panel.loc[common_dates2]
                price_rets_panel.loc[common_dates2].iloc[:, 0]
                stress_results = run_stress_test(price_rets_panel.iloc[:, 0], factor_rets_panel)
            else:
                stress_results = []

            # Prepare chart data
            # Historical VaR history (rolling)
            rolling_var = []
            window = 252
            for i in range(window, len(price_rets)):
                window_rets = price_rets.iloc[i-window:i]
                vr = compute_historical_var(window_rets, 0.95)
                rolling_var.append(vr.var_value)

            # Monte Carlo distribution
            mc_data = {
                'returns': mc_result.simulated_returns.tolist(),
                'var_95': mc_result.var_95,
                'cvar_95': mc_result.cvar_95,
            }

            # Stress test scenarios
            stress_scenarios = []
            for sr in stress_results:
                stress_scenarios.append({
                    'name': sr.scenario_name,
                    'portfolio_shock': sr.portfolio_return,
                    'var_breach': sr.var_breach,
                })

            # Drawdown curve
            cumulative = (1 + price_rets).cumprod()
            cumulative.cummax()
            drawdown = (price_rets - price_rets.cummax()) / price_rets.cummax()
            drawdown.tolist()

            chart_data = {
                'var_history': {
                    'dates': [str(d) for d in price_rets.index[252:]],
                    'var_values': rolling_var,
                },
                'mc_dist': mc_data,
                'stress': {
                    'scenarios': [
                        {'name': sr.scenario_name, 'portfolio_shock': sr.portfolio_return, 'var_breach': sr.var_breach}
                        for sr in stress_results
                    ],
                },
                'drawdown': {
                    'drawdowns': drawdown.tolist(),
                },
            }

            self._json({
                'ok': True,
                'portfolio': portfolio_name,
                'var_95': var_result.var_value,
                'cvar_95': var_result.cvar_value,
                'max_drawdown': float(max_dd),
                'volatility': vol,
                'charts': chart_data,
            })
        except KeyError:
            return self._err(404, '投资组合不存在')
        except Exception:
            logging.exception('risk dashboard failed for %s', portfolio_name)
            return self._err(500, 'internal_error')


    def _handle_factor_research_run(self, u):
        """Replay one research run without executing another search."""
        run_id = parse_qs(u.query).get('run_id', [''])[0].strip()
        if not run_id:
            return self._err(400, 'run_id 参数必填')
        try:
            record = get_default_research_run_service().research_run(run_id)
            return self._json({'ok': True, **record})
        except (KeyError, FileNotFoundError):
            return self._err(404, '研究运行不存在')
        except ValueError as exc:
            return self._err(400, str(exc))
        except Exception:
            logging.exception('factor research run query failed')
            return self._err(500, 'internal_error')

    def _handle_factor_research_candidate(self, u):
        """Return replayed candidate evidence and its current lifecycle."""
        query = parse_qs(u.query)
        run_id = query.get('run_id', [''])[0].strip()
        candidate_id = query.get('candidate_id', [''])[0].strip()
        if not run_id or not candidate_id:
            return self._err(400, 'run_id 和 candidate_id 参数必填')
        try:
            detail = get_default_research_run_service().candidate(
                run_id, candidate_id
            )
            return self._json(detail)
        except (KeyError, FileNotFoundError):
            return self._err(404, '研究候选不存在')
        except ValueError as exc:
            return self._err(400, str(exc))
        except Exception:
            logging.exception('factor research candidate query failed')
            return self._err(500, 'internal_error')

    def _handle_factor_mine_status(self, u):
        """Return task progress/result for async factor mining."""
        task_id = parse_qs(u.query).get('id', [''])[0]
        if not task_id:
            return self._err(400, 'id 参数必填')
        try:
            task_manager = get_default_task_manager()
            task = task_manager.get_task(task_id)
            if not task:
                return self._err(404, '任务不存在')
            return self._json({
                'task_id': task.task_id,
                'status': task.status,
                'progress': task.progress,
                'stage': task.stage,
                'stage_history': task.stage_history,
                'engine': task.input_params.get('engine', 'legacy'),
                'kind': task.input_params.get('kind', 'factor_mining'),
                'attempt': task.attempt,
                'parent_task_id': task.parent_task_id,
                'root_task_id': task.root_task_id,
                'retried_task_id': task.retried_task_id,
                'can_cancel': task_manager.can_cancel(task),
                'can_retry': task_manager.can_retry(task.task_id),
                'budget': task.input_params.get('budget', {}),
                'result': task.result,
                'error': task.error,
                'created_at': task.created_at,
                'updated_at': task.updated_at,
            })
        except Exception:
            logging.exception('factor mine status failed')
            return self._err(500, 'internal_error')

    def _handle_factor_library_stats(self, u):
        """Return statistics for the mined-factor library."""
        try:
            from quant.services.factor_library_adapter import library_stats
            stats = library_stats()
            return self._json({'ok': True, **stats})
        except Exception:
            logging.exception('factor library stats failed')
            return self._json({'ok': True, 'total': 0, 'by_status': {},
                               'by_category': {}, 'by_source': {},
                               'avg_metrics': {}, 'available': False})

    def _handle_factor_library_maintenance(self, u):
        """Return a dry-run revalidation plan for the mined-factor library."""
        q = parse_qs(u.query)
        try:
            interval = int(q.get('interval_days', ['30'])[0])
        except (TypeError, ValueError):
            return self._err(400, 'interval_days 参数不合法')
        try:
            from quant.factors.mining.factor_library import (
                FactorMaintenanceScheduler,
                RevalidationConfig,
            )
            from quant.services.factor_library_adapter import (
                _open_storage,
            )
            storage = _open_storage()
            if storage is None:
                return self._json({'ok': True, 'available': False,
                                   'due_count': 0, 'due_factor_ids': [],
                                   'interval_days': interval})
            try:
                scheduler = FactorMaintenanceScheduler(
                    storage, RevalidationConfig(interval_days=interval))
                plan = scheduler.build_plan()
                plan['ok'] = True
                plan['available'] = True
                return self._json(plan)
            finally:
                storage.close()
        except Exception:
            logging.exception('factor library maintenance failed')
            return self._err(500, 'internal_error')


    def _handle_factor_orthogonalize(self, u):
        q = parse_qs(u.query)
        names_param = q.get('names', [''])[0]
        if not names_param:
            return self._err(400, 'names 参数必填，逗号分隔的因子名列表')
        names = [name.strip() for name in names_param.split(',') if name.strip()]
        if len(names) < 2:
            return self._err(400, '至少需要两个因子进行正交化')

        method = q.get('method', ['ic_pca'])[0]
        if method not in ('pca', 'ic_pca'):
            return self._err(400, 'method 只能是 pca 或 ic_pca')

        try:
            n_components = int(q.get('n_components', ['0'])[0])
        except (TypeError, ValueError):
            n_components = None

        icir_threshold = 0.0
        with contextlib.suppress(TypeError, ValueError):
            icir_threshold = float(q.get('icir_threshold', ['0.0'])[0])

        q.get('standardize', ['true'])[0].lower() == 'true'
        persist = q.get('persist', ['false'])[0].lower() == 'true'

        panels = {}
        missing = []
        for name in names:
            panel = load_factor_panel(name)
            if panel is None or panel.empty:
                missing.append(name)
            else:
                panels[name] = panel

        if missing:
            return self._err(404, f'以下因子不存在或为空: {', '.join(missing)}')

        icir_values = None
        if method == 'ic_pca':
            from quant.services.factor_catalog import list_factor_catalog
            catalog = list_factor_catalog(category='all')
            icir_map = {}
            for f in catalog.get('factors', []):
                metrics = f.get('metrics', {})
                if 'icir' in metrics and metrics['icir'] is not None:
                    icir_map[f['id']] = float(metrics['icir'])
            icir_values = {name: icir_map.get(name, 0.0) for name in names}
            if all(v == 0.0 for v in icir_values.values()):
                return self._err(400, 'ic_pca 需要至少一个因子有有效 ICIR 值')

        try:
            result = orthogonalize_panels(
                panels,
                method=method,
                n_components=n_components,
                icir_values=icir_values,
                icir_threshold=icir_threshold,
                standardize=True,
            )
        except Exception as e:
            logging.exception('orthogonalize failed for %s', names)
            return self._err(500, f'正交化失败: {e}')

        response = {
            'ok': True,
            'method': result.method,
            'source_factors': list(result.source_factors),
            'components': [
                {
                    'name': c.name,
                    'explained_variance_ratio': c.explained_variance_ratio,
                    'loadings': dict(c.loadings),
                }
                for c in result.components
            ],
            'recipe': result.recipe,
        }

        if persist:
            from quant.data.factor_store import store_factor
            stored = []
            for component in result.components:
                stored.append({
                    'name': component.name,
                    'formula': f'orthogonal:{result.method}:{', '.join(result.source_factors)}',
                    'family': 'orthogonal',
                })
                store_factor('orthogonal', component.name, component.panel)
            response['persisted'] = stored

        self._json(response)
        return None


def _ranking_entry(factor: dict) -> dict:
    metrics = factor.get('metrics') or {}
    return {
        'factor': factor['id'],
        'name': factor['name'],
        'category': factor['category'],
        'formula': factor.get('formula', ''),
        'ic_mean': float(metrics.get('ic_mean') or 0.0),
        'icir': float(metrics.get('icir') or 0.0),
        'turnover': 0.0,
        'summary': metrics.get('summary', '未评估'),
        'effectiveness': factor.get('effectiveness', 'unrated'),
    }
