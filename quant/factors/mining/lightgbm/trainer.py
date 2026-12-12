"""LightGBM training with date-level validation for cross-sectional panels."""
import json
import re
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

from quant.ml.lgbm_ashare import (
    as_booster_params,
    merge_ashare_defaults,
    suggest_ashare_params,
)
from quant.ml.validation import purged_walk_forward_splits

try:
    import optuna
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    print('可选: pip install optuna 启用贝叶斯超参搜索')

MODEL_DIR = Path(__file__).resolve().parent.parent / 'models'
_MODEL_NAME_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}')


def _decision_dates(X: pd.DataFrame, dates: pd.DatetimeIndex | None) -> pd.DatetimeIndex:
    """Return one validated decision date per row."""
    if dates is None:
        if isinstance(X.index, pd.MultiIndex) and 'date' in X.index.names:
            dates = X.index.get_level_values('date')
        elif isinstance(X.index, pd.DatetimeIndex):
            dates = X.index
        else:
            raise ValueError(
                'dates is required unless X has a date index; row-order CV '
                'is unsafe for cross-sectional panels',
            )
    parsed = pd.DatetimeIndex(pd.to_datetime(dates, errors='raise'))
    if len(parsed) != len(X):
        raise ValueError('dates length must match the number of samples')
    if parsed.isna().any():
        raise ValueError('dates must not contain missing values')
    return parsed


def _safe_auc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """AUC is undefined for a single-class validation cross-section."""
    if len(np.unique(y_true)) < 2:
        return float('nan')
    return float(roc_auc_score(y_true, y_pred))


def _model_paths(name: str) -> tuple[Path, Path]:
    """将受限模型名称映射为原生模型和元数据路径。"""
    if not isinstance(name, str) or not _MODEL_NAME_RE.fullmatch(name):
        raise ValueError('模型名称仅允许 1-64 位字母、数字、下划线和连字符')
    return MODEL_DIR / f'{name}.txt', MODEL_DIR / f'{name}.json'


class LightGBMFactorRanker:
    """Experimental LightGBM trainer with explicit validation metadata."""

    def __init__(self, device: str = 'cpu', seed: int = 42) -> None:
        self.device = device  # 'cpu' | 'gpu' | 'cuda'
        self.requested_device = device
        self.seed = seed
        self.model: lgb.Booster | None = None
        self.feature_names: list[str] | None = None
        self.cv_scores_: list[float] = []
        self.cv_best_iterations_: list[int] = []
        self.trial_records_: list[dict[str, Any]] = []
        self.device_fallback_: bool = False
        MODEL_DIR.mkdir(parents=True, exist_ok=True)

    def prepare_data(self, df: pd.DataFrame, feature_cols: list[str], label_col: str = 'target',
                     train_end: str = '20251231', test_start: str = '20260101',
                     horizon_bars: int = 1, purge_bars: int = 0) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.Series]:
        """Split train and holdout rows with a realized-label gap."""
        # 过滤掉含NaN的行
        all_cols = feature_cols + [label_col, 'ts_code', 'trade_date']
        df_clean = df[all_cols].dropna()

        train_mask = df_clean['trade_date'] <= train_end
        test_mask = df_clean['trade_date'] >= test_start
        train_dates = pd.DatetimeIndex(pd.to_datetime(
            df_clean.loc[train_mask, 'trade_date'], errors='raise',
        ))
        holdout_dates = pd.DatetimeIndex(pd.to_datetime(
            df_clean.loc[test_mask, 'trade_date'], errors='raise',
        ))
        if train_dates.empty or holdout_dates.empty:
            raise ValueError('训练集和最终留出集都不能为空')
        calendar = pd.DatetimeIndex(pd.to_datetime(
            df_clean['trade_date'], errors='raise',
        )).unique().sort_values()
        train_pos = calendar.get_loc(train_dates.max())
        test_pos = calendar.get_loc(holdout_dates.min())
        if train_pos + int(horizon_bars) + int(purge_bars) >= test_pos:
            raise ValueError('训练集与最终留出集之间缺少标签隔离期')

        X_train = df_clean.loc[train_mask, feature_cols]
        y_train = df_clean.loc[train_mask, label_col]
        X_test = df_clean.loc[test_mask, feature_cols]
        y_test = df_clean.loc[test_mask, label_col]
        test_dates = df_clean.loc[test_mask, 'trade_date']

        print(f'训练集: {len(X_train)} 条 (-> {train_end})')
        print(f'测试集: {len(X_test)} 条 ({test_start} ->)')
        print(f'特征数: {len(feature_cols)}')

        self.feature_names = feature_cols
        return X_train, y_train, X_test, y_test, test_dates

    def build_params(self, objective: str = 'binary', metric: str = 'auc') -> dict[str, Any]:
        """Build conservative defaults; optimality requires a local benchmark."""
        params = as_booster_params(merge_ashare_defaults(random_state=self.seed))
        params.update({
            'objective': objective,
            'metric': metric,
            'boosting_type': 'gbdt',
            'min_gain_to_split': 0.01,
        })

        # GPU 配置
        if self.device in ('gpu', 'cuda'):
            params['device'] = 'cuda' if self.device == 'cuda' else 'gpu'
            params['gpu_platform_id'] = 0
            params['gpu_device_id'] = 0
            print('GPU 加速已启用')

        return params  # type: ignore[no-any-return]

    def _train_booster(self, params: dict[str, Any], dtrain: lgb.Dataset, **kwargs: Any) -> lgb.Booster:
        """Train with an explicit CPU fallback for device-only failures."""
        try:
            return lgb.train(params, dtrain, **kwargs)
        except lgb.basic.LightGBMError as exc:
            message = str(exc).lower()
            is_device_error = any(
                term in message for term in ('gpu', 'cuda', 'device')
            )
            if self.device not in ('gpu', 'cuda') or not is_device_error:
                raise
            warnings.warn(
                f'LightGBM {self.device} 初始化失败，回退到 CPU: {exc}',
                RuntimeWarning,
                stacklevel=2,
            )
            self.device = 'cpu'
            self.device_fallback_ = True
            params.pop('gpu_platform_id', None)
            params.pop('gpu_device_id', None)
            params['device'] = 'cpu'
            return lgb.train(params, dtrain, **kwargs)

    @staticmethod
    def _validation_splits(X: pd.DataFrame, dates: pd.DatetimeIndex | None, n_splits: int, horizon_bars: int, purge_bars: int) -> list[tuple[np.ndarray, np.ndarray]]:
        row_dates = _decision_dates(X, dates)
        return purged_walk_forward_splits(  # type: ignore[no-any-return]
            row_dates,
            n_splits=n_splits,
            horizon_bars=horizon_bars,
            purge_bars=purge_bars,
        )

    def train(self, X: pd.DataFrame, y: pd.Series, params: dict[str, Any] | None = None, early_stopping_rounds: int = 100,
              n_estimators: int = 2000, cv_splits: int = 5, *, dates: pd.DatetimeIndex | None = None,
              horizon_bars: int = 1, purge_bars: int = 0) -> lgb.Booster:
        """按交易日执行 purged walk-forward 验证，再训练全量模型。"""
        params = dict(self.build_params() if params is None else params)

        folds = self._validation_splits(
            X, dates, cv_splits, horizon_bars, purge_bars,
        )
        cv_scores: list[float] = []
        best_iterations: list[int] = []

        for fold, (train_idx, val_idx) in enumerate(folds):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

            dtrain = lgb.Dataset(X_tr, label=y_tr)
            dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)

            model = self._train_booster(
                params,
                dtrain,
                valid_sets=[dtrain, dval],
                valid_names=['train', 'val'],
                num_boost_round=n_estimators,
                callbacks=[
                    lgb.early_stopping(early_stopping_rounds),
                    lgb.log_evaluation(100)
                ]
            )

            val_pred = model.predict(X_val, num_iteration=model.best_iteration)
            auc = _safe_auc(y_val.to_numpy(), val_pred)
            cv_scores.append(auc)
            best_iteration = int(getattr(model, 'best_iteration', 0) or 0)
            if best_iteration <= 0:
                best_iteration = int(model.current_iteration())
            best_iterations.append(best_iteration)
            print(f'  Fold {fold+1}: AUC={auc:.4f}, rounds={best_iteration}')

        finite_scores: np.ndarray = np.asarray(cv_scores, dtype=float)
        finite_scores = finite_scores[np.isfinite(finite_scores)]
        mean_score = (
            float(np.mean(finite_scores)) if len(finite_scores) else float('nan')
        )
        std_score = (
            float(np.std(finite_scores)) if len(finite_scores) else float('nan')
        )
        print(f'\nCV AUC: {mean_score:.4f} +/- {std_score:.4f}')
        self.cv_scores_ = cv_scores
        self.cv_best_iterations_ = best_iterations

        # Use CV-selected complexity rather than an arbitrary fraction of the
        # maximum boosting allowance.
        best_rounds = max(1, int(round(float(np.median(best_iterations)))))
        best_rounds = min(best_rounds, int(n_estimators))
        dtrain_full = lgb.Dataset(X, label=y)
        self.model = self._train_booster(
            params,
            dtrain_full,
            num_boost_round=best_rounds,
            callbacks=[lgb.log_evaluation(100)]
        )
        self.best_iteration_ = best_rounds
        self.training_metadata_ = {
            'cv_splits': int(cv_splits),
            'horizon_bars': int(horizon_bars),
            'purge_bars': int(purge_bars),
            'best_rounds': best_rounds,
            'requested_device': self.requested_device,
            'device': self.device,
            'device_fallback': self.device_fallback_,
        }

        return self.model

    def optuna_tune(self, X: pd.DataFrame, y: pd.Series, n_trials: int = 50, timeout: int = 3600, *, dates: pd.DatetimeIndex | None = None,
                    horizon_bars: int = 1, purge_bars: int = 0, cv_splits: int = 3,
                    n_estimators: int = 1000, early_stopping_rounds: int = 50) -> dict[str, Any]:
        """Tune on development folds without exposing a final holdout."""
        if not OPTUNA_AVAILABLE:
            warnings.warn(
                'Optuna 未安装，使用已登记的默认参数',
                RuntimeWarning,
                stacklevel=2,
            )
            return self.build_params()
        folds = self._validation_splits(
            X, dates, cv_splits, horizon_bars, purge_bars,
        )

        print(f'Optuna 超参搜索: {n_trials} 次试验...')

        def objective(trial: optuna.Trial) -> float:
            params = {
                **self.build_params(),
                **as_booster_params(suggest_ashare_params(trial)),
            }

            scores: list[float] = []

            for train_idx, val_idx in folds:
                X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
                dtrain = lgb.Dataset(X_tr, label=y_tr)
                dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)

                model = self._train_booster(
                    params,
                    dtrain,
                    valid_sets=[dval],
                    num_boost_round=n_estimators,
                    callbacks=[
                        lgb.early_stopping(early_stopping_rounds),
                        lgb.log_evaluation(0),
                    ],
                )
                pred = model.predict(X_val, num_iteration=model.best_iteration)
                scores.append(_safe_auc(y_val.to_numpy(), pred))

            finite = [score for score in scores if np.isfinite(score)]
            return float(np.mean(finite)) if finite else 0.0

        sampler = optuna.samplers.TPESampler(seed=self.seed)
        study = optuna.create_study(direction='maximize', sampler=sampler)
        study.optimize(objective, n_trials=n_trials, timeout=timeout)
        self.study_ = study
        self.trial_records_ = [
            {
                'number': trial.number,
                'state': str(trial.state),
                'value': trial.value,
                'params': dict(trial.params),
            }
            for trial in study.trials
        ]
        best_params = self.build_params()
        best_params.update(as_booster_params(study.best_params))
        self.best_cv_score_ = float(study.best_value)

        print(f'\n最佳参数: {study.best_params}')
        print(f'最佳 AUC: {study.best_value:.4f}')
        return best_params

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series, test_dates: pd.DatetimeIndex | None = None) -> dict[str, Any]:
        """评估模型并输出完整报告"""
        if self.model is None:
            raise ValueError('请先训练模型')

        y_pred = np.asarray(self.model.predict(
            X_test,
            num_iteration=self.model.best_iteration,
        ))
        y_true = np.asarray(y_test)
        y_pred_class = (y_pred > 0.5).astype(int)

        auc = _safe_auc(y_true, y_pred)
        acc = accuracy_score(y_true, y_pred_class)

        print('\n' + '=' * 50)
        print('测试集评估')
        print('=' * 50)
        print(f'  AUC:  {auc:.4f}')
        print(f'  准确率: {acc:.2%}')
        print(f'  正样本比例: {y_true.mean():.2%}')
        print(f'  预测均值: {y_pred.mean():.3f}')

        daily_rank_ic = pd.Series(dtype=float, name='rank_ic')
        monthly_auc = pd.DataFrame(columns=['samples', 'auc'])
        if test_dates is not None:
            parsed_dates = pd.DatetimeIndex(pd.to_datetime(test_dates))
            if len(parsed_dates) != len(y_true):
                raise ValueError('test_dates must match the number of test rows')
            eval_df = pd.DataFrame({
                'date': parsed_dates,
                'y_true': y_true,
                'y_pred': y_pred,
            })
            rank_values = {}
            for date, group in eval_df.groupby('date', sort=True):
                if group['y_true'].nunique() < 2 or group['y_pred'].nunique() < 2:
                    continue
                rank_values[date] = group['y_true'].corr(
                    group['y_pred'], method='spearman',
                )
            if rank_values:
                daily_rank_ic = pd.Series(rank_values, name='rank_ic').dropna()
            monthly_groups = eval_df.groupby(eval_df['date'].dt.to_period('M'))
            monthly_auc = monthly_groups.agg(samples=('y_true', 'count'))
            monthly_auc['auc'] = [
                _safe_auc(group['y_true'].to_numpy(), group['y_pred'].to_numpy())
                for _, group in monthly_groups
            ]
            print('\n月度 AUC:')
            print(monthly_auc.to_string())

        rank_ic = float(daily_rank_ic.mean()) if len(daily_rank_ic) else float('nan')
        rank_std = (
            float(daily_rank_ic.std(ddof=1)) if len(daily_rank_ic) > 1 else float('nan')
        )
        rank_icir = (
            rank_ic / rank_std
            if rank_std and np.isfinite(rank_std)
            else float('nan')
        )
        return {
            'auc': auc,
            'accuracy': acc,
            'predictions': y_pred,
            'rank_ic': rank_ic,
            'rank_icir': rank_icir,
            'daily_rank_ic': daily_rank_ic,
            'monthly_auc': monthly_auc,
        }

    def feature_importance(self, top_n: int = 30) -> pd.DataFrame:
        """Return LightGBM Gain and Split importance."""
        if self.model is None:
            raise ValueError('请先训练模型')

        importance = pd.DataFrame({
            'feature': self.model.feature_name(),
            'gain': self.model.feature_importance(importance_type='gain'),
            'split': self.model.feature_importance(importance_type='split'),
        })
        gain_sum = importance['gain'].sum()
        importance['gain_norm'] = (
            importance['gain'] / gain_sum if gain_sum > 0 else 0.0
        )
        importance = importance.sort_values('gain_norm', ascending=False)

        print(f'\nTop {min(top_n, len(importance))} 特征重要性:')
        for _, row in importance.head(top_n).iterrows():
            bar = '█' * int(row['gain_norm'] * 200)
            print(f'  {row["feature"]:<30s} {row["gain_norm"]:.4f} {bar}')

        return importance

    def save(self, name: str = 'lgb_model') -> None:
        """保存为 LightGBM 原生文本模型和 JSON 元数据。"""
        model_path, metadata_path = _model_paths(name)
        if self.model is None:
            raise ValueError('请先训练模型')

        feature_names = self.feature_names or self.model.feature_name()
        metadata = {'format_version': 1, 'feature_names': feature_names}
        self.model.save_model(str(model_path))
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
        print(f'模型已保存: {model_path}')

    def load(self, name: str = 'lgb_model') -> 'LightGBMFactorRanker':
        """加载原生模型，拒绝不安全的 pickle 反序列化。"""
        model_path, metadata_path = _model_paths(name)
        legacy_path = MODEL_DIR / f'{name}.pkl'
        if not model_path.is_file():
            if legacy_path.exists():
                raise ValueError('旧 pickle 模型已禁用，请迁移为 LightGBM 原生格式')
            raise FileNotFoundError(f'模型文件不存在: {model_path}')

        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        if not isinstance(metadata, dict):
            raise TypeError('模型元数据必须是 JSON 对象')
        feature_names = metadata.get('feature_names')
        if (
            metadata.get('format_version') != 1
            or not isinstance(feature_names, list)
            or not all(isinstance(item, str) for item in feature_names)
        ):
            raise ValueError('模型元数据格式无效')

        self.model = lgb.Booster(model_file=str(model_path))
        self.feature_names = feature_names
        print(f'模型已加载: {model_path}')
        return self


if __name__ == '__main__':
    print('LightGBMFactorRanker 模块加载成功')
    print('用法:')
    print('  from train_model import LightGBMFactorRanker')
    print('  trainer = LightGBMFactorRanker(device="cpu")')
    print('  trainer.train(X, y)')
