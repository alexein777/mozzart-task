"""Evaluation metrics and diagnostic plots.

Framework-light helpers that operate on ``(y_true, y_proba)`` rather than on a
fitted model, so they work equally with a hold-out set or with cross-validated
out-of-fold probabilities (``cross_val_predict``). This keeps the baseline honest:
every reported number comes from data the model did not train on.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import BaseCrossValidator, cross_val_predict

ArrayLike = Sequence[float]


def compute_metrics(
    y_true: ArrayLike, y_proba: ArrayLike, threshold: float = 0.5
) -> dict:
    """Threshold-independent (ranking/calibration) and thresholded metrics.

    Returns ROC-AUC and PR-AUC (informative under class imbalance), the Brier score
    (calibration), and precision/recall/F1 at ``threshold``.
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
        "brier": brier_score_loss(y_true, y_proba),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "threshold": threshold,
    }


def plot_roc(
    y_true: ArrayLike,
    y_proba: ArrayLike,
    ax: plt.Axes | None = None,
    label: str = "model",
) -> plt.Axes:
    """ROC curve with the no-skill diagonal."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    ax.plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve")
    ax.legend(loc="lower right")
    return ax


def plot_precision_recall(
    y_true: ArrayLike,
    y_proba: ArrayLike,
    ax: plt.Axes | None = None,
    label: str = "model",
) -> plt.Axes:
    """Precision-recall curve with the positive-rate no-skill baseline."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)
    baseline = float(np.mean(y_true))
    ax.plot(recall, precision, label=f"{label} (AP={ap:.3f})")
    ax.axhline(
        baseline, ls="--", color="grey", lw=1, label=f"no-skill ({baseline:.3f})"
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curve")
    ax.legend(loc="upper right")
    return ax


def plot_calibration(
    y_true: ArrayLike,
    y_proba: ArrayLike,
    ax: plt.Axes | None = None,
    n_bins: int = 10,
    label: str = "model",
) -> plt.Axes:
    """Reliability diagram (quantile bins)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    frac_pos, mean_pred = calibration_curve(
        y_true, y_proba, n_bins=n_bins, strategy="quantile"
    )
    ax.plot(mean_pred, frac_pos, "o-", label=label)
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="perfect")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed churn frequency")
    ax.set_title("Calibration (reliability)")
    ax.legend(loc="upper left")
    return ax


def plot_confusion(
    y_true: ArrayLike,
    y_proba: ArrayLike,
    ax: plt.Axes | None = None,
    threshold: float = 0.5,
) -> plt.Axes:
    """Confusion matrix at the given decision threshold."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ticks = [0, 1]
    labels = ["retained (0)", "churned (1)"]
    ax.set_xticks(ticks, labels)
    ax.set_yticks(ticks, labels)
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix (threshold={threshold:g})")
    return ax


def plot_evaluation(
    y_true: ArrayLike, y_proba: ArrayLike, threshold: float = 0.5, label: str = "model"
):
    """2x2 diagnostic grid: ROC, PR, calibration, and confusion matrix."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    plot_roc(y_true, y_proba, ax=axes[0, 0], label=label)
    plot_precision_recall(y_true, y_proba, ax=axes[0, 1], label=label)
    plot_calibration(y_true, y_proba, ax=axes[1, 0], label=label)
    plot_confusion(y_true, y_proba, ax=axes[1, 1], threshold=threshold)
    fig.tight_layout()
    return fig, axes


# --- Cross-validated model comparison & threshold tuning ---------------------


def cross_val_oof_proba(
    model: BaseEstimator, X, y, cv: BaseCrossValidator, n_jobs: int | None = None
) -> np.ndarray:
    """Out-of-fold positive-class probabilities via ``cross_val_predict``.

    ``n_jobs`` parallelises across folds. Keep estimators single-threaded
    (``n_jobs=1``) when using this to avoid nested-parallelism oversubscription.
    """
    return cross_val_predict(model, X, y, cv=cv, method="predict_proba", n_jobs=n_jobs)[
        :, 1
    ]


def compare_models_cv(
    models: Mapping[str, BaseEstimator],
    X,
    y,
    cv: BaseCrossValidator,
    threshold: float = 0.5,
    n_jobs: int | None = None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Evaluate several models with the same CV folds.

    Returns a metrics table (one row per model, sorted by PR-AUC) and a dict of the
    out-of-fold probability vectors for reuse in plots/threshold tuning. ``n_jobs``
    parallelises each model's CV across folds.
    """
    metrics: dict[str, dict] = {}
    oof: dict[str, np.ndarray] = {}
    for name, model in models.items():
        proba = cross_val_oof_proba(model, X, y, cv, n_jobs=n_jobs)
        oof[name] = proba
        metrics[name] = compute_metrics(y, proba, threshold)
    table = pd.DataFrame(metrics).T.sort_values("pr_auc", ascending=False)
    return table, oof


def threshold_sweep(
    y_true: ArrayLike,
    y_proba: ArrayLike,
    thresholds: ArrayLike | None = None,
    beta: float = 2.0,
) -> pd.DataFrame:
    """Precision/recall/F1/F-beta across a grid of decision thresholds."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    if thresholds is None:
        thresholds = np.linspace(0.02, 0.98, 49)
    rows = []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        rows.append(
            {
                "threshold": float(t),
                "precision": precision_score(y_true, y_pred, zero_division=0),
                "recall": recall_score(y_true, y_pred, zero_division=0),
                "f1": f1_score(y_true, y_pred, zero_division=0),
                f"f{beta:g}": fbeta_score(y_true, y_pred, beta=beta, zero_division=0),
            }
        )
    return pd.DataFrame(rows)


def best_threshold(y_true: ArrayLike, y_proba: ArrayLike, beta: float = 2.0) -> float:
    """Decision threshold maximising the F-beta score (beta>1 favours recall)."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    grid = np.linspace(0.02, 0.98, 193)
    scores = [
        fbeta_score(y_true, (y_proba >= t).astype(int), beta=beta, zero_division=0)
        for t in grid
    ]
    return float(grid[int(np.argmax(scores))])


def plot_threshold_curves(
    y_true: ArrayLike, y_proba: ArrayLike, ax: plt.Axes | None = None, beta: float = 2.0
) -> plt.Axes:
    """Precision / recall / F1 vs threshold, with the F-beta-optimal cutoff marked."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    sweep = threshold_sweep(y_true, y_proba, beta=beta)
    ax.plot(sweep["threshold"], sweep["precision"], label="precision")
    ax.plot(sweep["threshold"], sweep["recall"], label="recall")
    ax.plot(sweep["threshold"], sweep["f1"], label="F1")
    bt = best_threshold(y_true, y_proba, beta=beta)
    ax.axvline(bt, ls="--", color="grey", lw=1, label=f"F{beta:g}-optimal = {bt:.2f}")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_title("Threshold analysis")
    ax.legend(loc="best")
    return ax


# --- Business value: ranked-list lift & cumulative gain ----------------------


def top_k_metrics(y_true: ArrayLike, y_proba: ArrayLike, k: float = 0.1) -> dict:
    """Precision, lift and capture (recall) for the top-``k`` fraction by risk.

    This is how a retention campaign actually consumes the model: contact the
    highest-scoring ``k`` of players. ``lift`` is precision over the base rate;
    ``capture`` is the share of all churners caught in that slice.
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    n = len(y_true)
    cut = max(1, int(round(n * k)))
    top = np.argsort(-y_proba)[:cut]
    base = y_true.mean()
    precision = float(y_true[top].mean())
    total_pos = y_true.sum()
    return {
        "k": k,
        "n_flagged": cut,
        "precision": precision,
        "lift": precision / base if base else float("nan"),
        "capture": float(y_true[top].sum() / total_pos) if total_pos else float("nan"),
    }


def plot_cumulative_gain(
    y_true: ArrayLike,
    y_proba: ArrayLike,
    ax: plt.Axes | None = None,
    label: str = "model",
) -> plt.Axes:
    """Cumulative gain curve: churners captured vs fraction of players contacted."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    order = np.argsort(-y_proba)
    gains = np.cumsum(y_true[order]) / y_true.sum()
    frac = np.arange(1, len(y_true) + 1) / len(y_true)
    base = y_true.mean()
    ax.plot(frac, gains, label=label)
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="random")
    ax.plot([0, base, 1], [0, 1, 1], ":", color="green", lw=1, label="perfect")
    ax.set_xlabel("Fraction of players contacted (ranked by risk)")
    ax.set_ylabel("Fraction of churners captured")
    ax.set_title("Cumulative gain")
    ax.legend(loc="lower right")
    return ax
