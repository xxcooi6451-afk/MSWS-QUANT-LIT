"""End-to-end ML selection strategy.

At each rebalance date ``d``:
  1. Build PIT-safe features from the factor panel.
  2. Build forward-return labels and select purged training rows whose labels
     are fully realized before ``d``.
  3. Fit the configured model, then predict cross-sectional scores for ``d``.
  4. Take the top-N symbols, equal-weight them, and hold until the next rebalance.

Output matches the portfolio engine contract: ``{sid: [qty_per_bar, ...]}``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from quant.exceptions import ConfigurationError
from quant.ml.attribution import (
    ModelAttribution,
    explain_model,
    write_attribution_report,
)
from quant.ml.dataset import make_labels, purged_train_index
from quant.ml.features import FeatureBuilder, FeatureConfig
from quant.ml.models import available_models, create_model
from quant.portfolio.target_position import build_targets


@dataclass
class MLSelectionConfig:
    """Configuration for the ML selection strategy."""

    factor_ids: list[str] = field(default_factory=list)
    model_name: str = "ridge"
    model_params: dict[str, Any] = field(default_factory=dict)
    label_mode: str = "regression"        # "regression" | "classification"
    horizon: int = 5
    train_window_bars: int = 252
    purge_bars: int = 5
    min_train_samples: int = 200

    rebalance_freq: str = "M"
    top_n: int = 30
    max_weight: float = 0.10
    long_only: bool = True

    standardize: bool = True
    winsorize: bool = True

    cash: float = 1_000_000.0
    lot_size: int = 100
    attribution_report_path: str | None = None

    # Position weighting: "equal" | "risk_parity" | "min_variance".
    weighting: str = "equal"
    risk_lookback: int = 60
    risk_ridge: float = 1e-4
    run_id: str | None = None
    run_manifest_path: str | None = None


@dataclass
class MLRebalanceRecord:
    date: str
    n_train: int
    n_pred: int
    selected: list[str]
    scores: dict[str, float]


class MLSelectionStrategy:
    """Walk-forward ML cross-sectional selection strategy."""

    def __init__(self, config: MLSelectionConfig):
        if config.model_name not in available_models():
            raise ConfigurationError(
                f"unknown model {config.model_name!r}; available: {available_models()}"
            )
        self.config = config
        self.builder = FeatureBuilder(FeatureConfig(
            factor_ids=config.factor_ids,
            standardize=config.standardize,
            winsorize=config.winsorize,
        ))
        self.diagnostics: list[MLRebalanceRecord] = []
        # Snapshot of the most recent training set, kept for attribution.
        self._last_fit: tuple[Any, np.ndarray, np.ndarray, list[str]] | None = None
        self.last_manifest: dict[str, Any] | None = None

    def explain(
        self,
        *,
        method: str = "auto",
        n_repeats: int = 5,
    ) -> ModelAttribution | None:
        """Attribute the most recent rebalance's fitted model.

        Returns ``None`` before any rebalance has trained a model. Uses SHAP
        when available, otherwise permutation importance, otherwise the
        model's intrinsic importances.
        """
        if self._last_fit is None:
            return None
        model, X_train, y_train, names = self._last_fit
        return explain_model(
            model,
            X_train,
            y_train,
            feature_names=names,
            method=method,
            n_repeats=n_repeats,
        )

    def diagnostics_report(self) -> dict[str, Any]:
        """Return JSON-serializable model and walk-forward training metadata."""
        return {
            "model": self.config.model_name,
            "model_params": dict(self.config.model_params),
            "factor_ids": list(self.config.factor_ids),
            "horizon": self.config.horizon,
            "train_window_bars": self.config.train_window_bars,
            "purge_bars": self.config.purge_bars,
            "min_train_samples": self.config.min_train_samples,
            "rebalance_freq": self.config.rebalance_freq,
            "rebalances": [asdict(record) for record in self.diagnostics],
            "run_manifest": self.last_manifest,
        }

    # -- rebalance schedule --------------------------------------------------

    def _rebalance_dates(self, dates: pd.DatetimeIndex) -> list[pd.Timestamp]:
        freq = self.config.rebalance_freq.upper()
        if freq == "D":
            return list(dates)
        per_map = {"W": "W", "M": "M", "Q": "Q"}
        if freq not in per_map:
            raise ConfigurationError(f"unsupported rebalance_freq: {self.config.rebalance_freq!r}")
        periods = dates.to_period(per_map[freq])
        out, seen = [], set()
        for d, p in zip(dates, periods, strict=False):
            if p not in seen:
                seen.add(p)
                out.append(d)
        return out

    # -- main entry ----------------------------------------------------------

    def generate_targets(
        self,
        universe: list[str],
        panel: dict[str, pd.DataFrame],
        prices: pd.DataFrame,
        *,
        as_of: str | None = None,
    ) -> dict[str, list[int]]:
        if not universe:
            raise ConfigurationError("universe must be non-empty")
        missing = [s for s in universe if s not in prices.columns]
        if missing:
            raise ConfigurationError(f"prices missing symbols: {missing}")
        if "close" not in panel:
            raise ConfigurationError("panel must contain 'close'")

        px = prices.loc[:, universe]
        if as_of is not None:
            px = px[px.index <= pd.Timestamp(as_of)]
        if px.empty:
            raise ConfigurationError("prices empty after as_of filter")
        dates = px.index

        # Features built once over the full (PIT-safe) panel.
        features = self.builder.build(panel, universe)
        row_index = features.index
        # Labels only matter for *training*; prediction needs features alone, so
        # the last `horizon` bars (whose labels are unknown) can still be scored.
        raw_labels = make_labels(panel["close"].loc[:, universe], self.config.horizon,
                                 self.config.label_mode)
        labels = raw_labels.reindex(row_index)
        if labels.notna().sum() == 0:
            raise ConfigurationError("no valid forward-return labels in panel")

        rebalance_dates = set(self._rebalance_dates(dates))
        # PIT return history for covariance-based weighting.
        returns = panel["close"].loc[:, universe].pct_change()
        current: dict[str, int] = dict.fromkeys(universe, 0)
        per_bar: dict[str, list[int]] = {s: [] for s in universe}

        for d in dates:
            if d in rebalance_dates:
                scores = self._predict_at(d, dates, features, labels, row_index, universe)
                weights = self._select_weights(
                    scores,
                    universe,
                    returns_window=returns.loc[:d].tail(
                        max(int(self.config.risk_lookback), 20)
                    ),
                )
                self.diagnostics[-1].selected = list(weights)
                current = self._size(weights, universe, px.loc[d])
            for s in universe:
                per_bar[s].append(current[s])

        if self.config.attribution_report_path:
            attribution = self.explain()
            if attribution is not None:
                target = (
                    None
                    if self.config.attribution_report_path == "auto"
                    else self.config.attribution_report_path
                )
                write_attribution_report(
                    attribution, target
                )
        if self.config.run_manifest_path:
            self.last_manifest = self._write_run_manifest(panel, prices)
        return per_bar

    def _write_run_manifest(
        self, panel: dict[str, pd.DataFrame], prices: pd.DataFrame
    ) -> dict[str, Any] | None:
        """Persist a reproducibility manifest for this strategy run (plan 4.4)."""
        try:
            from quant.common.reproducibility import (
                build_manifest,
                frame_fingerprint,
                panel_fingerprint,
                save_manifest,
            )
        except Exception:  # pragma: no cover - reproducibility is optional
            return None

        artifacts = (
            [self.config.attribution_report_path]
            if self.config.attribution_report_path
            else []
        )
        manifest = build_manifest(
            "ml_selection",
            seed=self.config.model_params.get("random_state"),
            inputs={
                "panel": panel_fingerprint(panel),
                "prices": frame_fingerprint(prices),
            },
            params={
                "factor_ids": list(self.config.factor_ids),
                "model_name": self.config.model_name,
                "model_params": dict(self.config.model_params),
                "horizon": self.config.horizon,
                "train_window_bars": self.config.train_window_bars,
                "purge_bars": self.config.purge_bars,
                "rebalance_freq": self.config.rebalance_freq,
                "top_n": self.config.top_n,
                "max_weight": self.config.max_weight,
                "weighting": self.config.weighting,
                "n_rebalances": len(self.diagnostics),
            },
            model=self.config.model_name,
            artifacts=artifacts,
            run_id=self.config.run_id,
        )
        saved = save_manifest(manifest, self.config.run_manifest_path)
        return {
            "path": str(saved),
            "run_id": manifest.run_id,
            "fingerprint": manifest.fingerprint,
            "seed": manifest.seed,
        }

    # -- internals -----------------------------------------------------------

    def _predict_at(
        self,
        d: pd.Timestamp,
        dates: pd.DatetimeIndex,
        features: pd.DataFrame,
        labels: pd.Series,
        row_index: pd.MultiIndex,
        universe: list[str],
    ) -> dict[str, float]:
        train_idx = purged_train_index(
            row_index, dates, d,
            train_window_bars=self.config.train_window_bars,
            horizon_bars=self.config.horizon,
            purge_bars=self.config.purge_bars,
        )
        # Training rows must have a realized label.
        if len(train_idx):
            train_labels = labels.loc[train_idx]
            train_idx = train_idx[train_labels.notna().to_numpy()]

        pred_mask = np.array([dt == d for dt in row_index.get_level_values("date")])
        pred_idx = row_index[pred_mask]
        if len(pred_idx) == 0:
            self.diagnostics.append(MLRebalanceRecord(
                date=str(d.date()), n_train=len(train_idx), n_pred=len(pred_idx),
                selected=[], scores={},
            ))
            return {}

        # Training rows must be fully populated; drop any row still holding NaN
        # (e.g. factor warm-up) so models like Ridge accept the matrix.
        train_frame = features.loc[train_idx]
        if len(train_frame):
            train_frame = train_frame.replace([np.inf, -np.inf], np.nan).dropna(how="any")
        if len(train_frame) < self.config.min_train_samples:
            self.diagnostics.append(MLRebalanceRecord(
                date=str(d.date()), n_train=len(train_frame), n_pred=len(pred_idx),
                selected=[], scores={},
            ))
            return {}

        X_train = train_frame.to_numpy(dtype=float)
        y_train = labels.loc[train_frame.index].to_numpy(dtype=float)
        # Prediction: features are standardized cross-sectionally, so 0 is the
        # neutral value for any residual NaN (e.g. a symbol still in warm-up).
        X_pred = (
            features.loc[pred_idx]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .to_numpy(dtype=float)
        )

        model = create_model(self.config.model_name, **self.config.model_params)
        model.fit(X_train, y_train)
        # Keep the training snapshot so ``explain()`` can attribute this fit.
        self._last_fit = (
            model,
            X_train,
            y_train,
            [str(column) for column in features.columns],
        )
        preds = model.predict(X_pred)

        symbols = pred_idx.get_level_values("symbol")
        scores = {str(s): float(v) for s, v in zip(symbols, preds, strict=False)}
        self.diagnostics.append(MLRebalanceRecord(
            date=str(d.date()), n_train=len(train_frame), n_pred=len(pred_idx),
            selected=[], scores=scores,
        ))
        return scores

    def _select_weights(
        self,
        scores: dict[str, float],
        universe: list[str],
        returns_window: pd.DataFrame | None = None,
    ) -> dict[str, float]:
        """Pick the top-N names and assign portfolio weights.

        ``weighting="equal"`` keeps the historical behaviour. The covariance
        based modes fall back to equal weights whenever the return window is
        missing, too short, or numerically unusable.
        """
        if not scores:
            return {}
        s = pd.Series(scores).reindex(universe).dropna()
        if self.config.long_only:
            s = s[s > 0]
        if s.empty:
            return {}
        top = s.nlargest(self.config.top_n)
        symbols = [str(sym) for sym in top.index]

        weights: dict[str, float] | None = None
        method = (self.config.weighting or "equal").lower()
        if method in {"risk_parity", "min_variance"}:
            weights = self._risk_weights(symbols, returns_window, method)
        if not weights:
            base = min(1.0 / len(symbols), self.config.max_weight)
            weights = dict.fromkeys(symbols, base)
        return self._cap_weights(weights)

    def _risk_weights(
        self,
        symbols: list[str],
        returns_window: pd.DataFrame | None,
        method: str,
    ) -> dict[str, float] | None:
        """Covariance-based long-only weights (``None`` means "use equal")."""
        if returns_window is None or len(symbols) < 2:
            return None
        if any(sym not in returns_window.columns for sym in symbols):
            return None

        window = (
            returns_window.loc[:, symbols]
            .replace([np.inf, -np.inf], np.nan)
            .dropna(how="any")
        )
        if len(window) < 20:
            return None

        cov = window.cov().to_numpy(dtype=float)
        if not np.isfinite(cov).all():
            return None
        avg_var = float(np.trace(cov)) / len(symbols)
        ridge = max(
            float(self.config.risk_ridge) * (avg_var if avg_var > 0 else 1.0),
            1e-12,
        )
        cov = cov + np.eye(len(symbols)) * ridge

        if method == "min_variance":
            ones = np.ones(len(symbols))
            try:
                raw = np.linalg.pinv(cov) @ ones
            except np.linalg.LinAlgError:  # pragma: no cover - pinv rarely fails
                return None
            raw = np.clip(raw, 0.0, None)
            total = float(raw.sum())
            if not np.isfinite(raw).all() or total <= 0:
                return None
            raw = raw / total
        else:  # risk_parity: equal risk contribution, long-only
            vols = np.sqrt(np.clip(np.diag(cov), 1e-18, None))
            raw = 1.0 / vols
            raw = raw / raw.sum()
            for _ in range(200):
                marginal = cov @ raw
                rc = raw * marginal
                total_rc = float(rc.sum())
                if total_rc <= 0:
                    break
                target = total_rc / len(symbols)
                adj = np.clip(
                    target / np.clip(rc, 1e-18, None), 0.5, 2.0
                )
                raw = np.clip(raw * adj, 1e-12, None)
                raw = raw / raw.sum()

        return {sym: float(w) for sym, w in zip(symbols, raw, strict=False)}

    def _cap_weights(self, weights: dict[str, float]) -> dict[str, float]:
        """Normalize to 1 and enforce ``max_weight`` when it is feasible."""
        cleaned = {
            str(k): float(v)
            for k, v in weights.items()
            if np.isfinite(v) and float(v) > 0
        }
        total = sum(cleaned.values())
        if total <= 0:
            return {}

        w = pd.Series({k: v / total for k, v in cleaned.items()})
        cap = float(self.config.max_weight)
        # With few names or a very small cap there is no feasible all-capped
        # solution; keep the normalized weights (same soft-cap as before).
        if cap <= 0 or cap >= 1 or len(w) * cap < 1.0 - 1e-9:
            return w.to_dict()

        for _ in range(100):
            over = w[w > cap + 1e-12]
            if over.empty:
                break
            excess = float((over - cap).sum())
            w[over.index] = cap
            room = (cap - w).clip(lower=0.0)
            room_total = float(room.sum())
            if room_total <= 1e-15:
                break
            w = w + excess * room / room_total

        w = w.clip(lower=0.0)
        total = float(w.sum())
        return (w / total).to_dict() if total > 0 else {}

    def _size(self, weights: dict[str, float], universe: list[str],
              price_row: pd.Series) -> dict[str, int]:
        if not weights:
            return dict.fromkeys(universe, 0)
        valid = [s for s in weights if price_row.get(s) is not None
                 and not pd.isna(price_row.get(s)) and price_row.get(s) > 0]
        if not valid:
            return dict.fromkeys(universe, 0)
        full = {s: float(weights.get(s, 0.0)) for s in universe}
        total = sum(full[s] for s in valid)
        if total <= 0:
            return dict.fromkeys(universe, 0)
        norm = {s: full[s] / total for s in valid}
        prices = {s: float(price_row[s]) for s in valid}
        qty = build_targets(norm, prices, self.config.cash, lot_size=self.config.lot_size)
        return {s: int(qty.get(s, 0)) for s in universe}

    def build_strategy_config(
        self, universe: list[str], panel: dict[str, pd.DataFrame],
        prices: pd.DataFrame, *, as_of: str | None = None, **extra: Any,
    ) -> dict[str, Any]:
        targets = self.generate_targets(universe, panel, prices, as_of=as_of)
        cfg: dict[str, Any] = {"targets": targets, "cash": self.config.cash}
        cfg.update(extra)
        return cfg


def create_ml_strategy(
    factor_ids: list[str],
    *,
    model_name: str = "ridge",
    horizon: int = 5,
    train_window_bars: int = 252,
    purge_bars: int = 5,
    rebalance_freq: str = "M",
    top_n: int = 30,
    max_weight: float = 0.10,
    cash: float = 1_000_000.0,
    weighting: str = "equal",
    **kwargs: Any,
) -> MLSelectionStrategy:
    """Factory for :class:`MLSelectionStrategy`."""
    config = MLSelectionConfig(
        factor_ids=factor_ids,
        model_name=model_name,
        horizon=horizon,
        train_window_bars=train_window_bars,
        purge_bars=purge_bars,
        rebalance_freq=rebalance_freq,
        top_n=top_n,
        max_weight=max_weight,
        cash=cash,
        weighting=weighting,
        **kwargs,
    )
    return MLSelectionStrategy(config)


__all__ = ["MLSelectionConfig", "MLSelectionStrategy", "MLRebalanceRecord",
           "create_ml_strategy"]
