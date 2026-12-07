"""Fraud risk modeling and post-hoc probability calibration.

Design guarantees:
- Base models (`LogisticRegression` L2 baseline, `HistGradientBoostingClassifier`)
  are fit strictly on Train (Days 1-50).
- Post-hoc calibrators (Platt sigmoid scaling on log-odds, Isotonic regression)
  are fit strictly on Validation (Days 51-70) — never on Test (Days 71-90).
- Validation calibration metrics use 5-fold out-of-fold calibration strictly
  within Validation so Isotonic regression is evaluated honestly without
  in-sample overfitting; Test predictions use calibrators fit on full Validation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from bnpl_triage.config import SEED
from bnpl_triage.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def _safe_logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=float), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


class PlattCalibrator:
    """Monotonic sigmoid (Platt) probability calibrator on raw model log-odds."""

    def __init__(self) -> None:
        self._lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> "PlattCalibrator":
        x = _safe_logit(raw_probs).reshape(-1, 1)
        self._lr.fit(x, np.asarray(y_true, dtype=int))
        return self

    def predict(self, raw_probs: np.ndarray) -> np.ndarray:
        x = _safe_logit(raw_probs).reshape(-1, 1)
        return self._lr.predict_proba(x)[:, 1]


class IsotonicCalibrator:
    """Non-parametric monotonic Isotonic probability calibrator."""

    def __init__(self) -> None:
        self._iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> "IsotonicCalibrator":
        self._iso.fit(np.asarray(raw_probs, dtype=float), np.asarray(y_true, dtype=float))
        return self

    def predict(self, raw_probs: np.ndarray) -> np.ndarray:
        return np.clip(self._iso.predict(np.asarray(raw_probs, dtype=float)), 0.0, 1.0)


def compute_ece(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute uniform-width n-bin Expected Calibration Error (ECE) in [0, 1]."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    if len(y) == 0:
        return 0.0

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Assign to [0, n_bins - 1] with right endpoint 1.0 included in last bin
    bin_idx = np.clip(np.digitize(p, bin_edges[1:-1], right=False), 0, n_bins - 1)

    ece = 0.0
    n = float(len(y))
    for b in range(n_bins):
        mask = bin_idx == b
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y[mask].mean())
            conf = float(p[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(np.clip(ece, 0.0, 1.0))


def reliability_curve_bins(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> dict[str, list[float | int]]:
    """Compute reliability diagram bin statistics for plotting."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)

    if strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
        if len(edges) < 2:
            edges = np.array([0.0, 1.0])
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)

    bin_idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, len(edges) - 2)
    mean_pred: list[float] = []
    frac_pos: list[float] = []
    counts: list[int] = []
    for b in range(len(edges) - 1):
        mask = bin_idx == b
        cnt = int(mask.sum())
        if cnt > 0:
            mean_pred.append(float(p[mask].mean()))
            frac_pos.append(float(y[mask].mean()))
            counts.append(cnt)

    return {"mean_pred": mean_pred, "frac_pos": frac_pos, "counts": counts}


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Compute PR-AUC, ROC-AUC, Brier Score, and 10-bin ECE."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier_score": float(brier_score_loss(y, p)),
        "ece_10bin": float(compute_ece(y, p, n_bins=10)),
    }


def _build_logreg_pipeline(seed: int) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), list(NUMERIC_FEATURES)),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_FEATURES),
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("prep", preprocessor),
            (
                "clf",
                LogisticRegression(
                    C=0.5,
                    max_iter=1000,
                    solver="lbfgs",
                    random_state=seed,
                ),
            ),
        ]
    )


def _build_hgb_pipeline(seed: int) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", list(NUMERIC_FEATURES)),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_FEATURES),
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("prep", preprocessor),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=160,
                    learning_rate=0.04,
                    max_leaf_nodes=12,
                    max_depth=5,
                    min_samples_leaf=45,
                    l2_regularization=5.0,
                    random_state=seed,
                ),
            ),
        ]
    )


def _oof_calibrate(
    raw_val_probs: np.ndarray,
    y_val: np.ndarray,
    method: str,
    seed: int,
) -> np.ndarray:
    """Compute honest 5-fold out-of-fold calibrated probabilities strictly on Validation."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros_like(raw_val_probs, dtype=float)
    for tr_idx, hold_idx in skf.split(raw_val_probs.reshape(-1, 1), y_val):
        cal = PlattCalibrator() if method == "platt" else IsotonicCalibrator()
        cal.fit(raw_val_probs[tr_idx], y_val[tr_idx])
        oof[hold_idx] = cal.predict(raw_val_probs[hold_idx])
    return np.clip(oof, 0.0, 1.0)


@dataclass
class ModelingArtifacts:
    """Fitted models, calibrators, predictions, and evaluation metrics."""

    selected_variant: str
    val_metrics: dict[str, dict[str, float]]
    test_metrics: dict[str, dict[str, float]]
    val_predictions: dict[str, np.ndarray]
    test_predictions: dict[str, np.ndarray]
    models: dict[str, Pipeline]
    calibrators: dict[str, Any]


def train_and_calibrate_models(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    x_test: pd.DataFrame,
    y_test: np.ndarray,
    seed: int = SEED,
) -> ModelingArtifacts:
    """Fit base models strictly on Train and calibrators strictly on Validation."""
    y_tr = np.asarray(y_train, dtype=int)
    y_va = np.asarray(y_val, dtype=int)
    y_te = np.asarray(y_test, dtype=int)

    base_models = {
        "logreg": _build_logreg_pipeline(seed=seed),
        "hgb": _build_hgb_pipeline(seed=seed),
    }

    val_preds: dict[str, np.ndarray] = {}
    test_preds: dict[str, np.ndarray] = {}
    val_metrics: dict[str, dict[str, float]] = {}
    test_metrics: dict[str, dict[str, float]] = {}
    calibrators: dict[str, Any] = {}

    for name, model in base_models.items():
        # Strictly fit base estimator on Train (Days 1-50)
        model.fit(x_train, y_tr)
        p_val_raw = model.predict_proba(x_val)[:, 1]
        p_test_raw = model.predict_proba(x_test)[:, 1]

        raw_key = f"{name}_uncalibrated"
        val_preds[raw_key] = p_val_raw
        test_preds[raw_key] = p_test_raw
        val_metrics[raw_key] = evaluate_predictions(y_va, p_val_raw)
        test_metrics[raw_key] = evaluate_predictions(y_te, p_test_raw)

        # Fit Platt and Isotonic calibrators strictly on Validation (Days 51-70)
        for method in ("platt", "isotonic"):
            key = f"{name}_{method}"
            # Out-of-fold Validation calibration prevents optimistic in-sample bias
            p_val_cal = _oof_calibrate(p_val_raw, y_va, method=method, seed=seed)

            # Full Validation calibrator used exclusively for Out-of-Time Test scoring
            cal = PlattCalibrator() if method == "platt" else IsotonicCalibrator()
            cal.fit(p_val_raw, y_va)
            p_test_cal = cal.predict(p_test_raw)

            calibrators[key] = cal
            val_preds[key] = p_val_cal
            test_preds[key] = p_test_cal
            val_metrics[key] = evaluate_predictions(y_va, p_val_cal)
            test_metrics[key] = evaluate_predictions(y_te, p_test_cal)

    # Select best calibrated model strictly on Validation Brier Score (no Test peeking)
    calibrated_keys = [k for k in val_metrics if not k.endswith("_uncalibrated")]
    selected_variant = min(calibrated_keys, key=lambda k: val_metrics[k]["brier_score"])

    return ModelingArtifacts(
        selected_variant=selected_variant,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        val_predictions=val_preds,
        test_predictions=test_preds,
        models=base_models,
        calibrators=calibrators,
    )
