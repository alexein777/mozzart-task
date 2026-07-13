"""Evaluation metrics and diagnostic plots.

Framework-light helpers that operate on ``(y_true, y_proba)`` rather than on a
fitted model, so they work equally with a hold-out set or with cross-validated
out-of-fold probabilities (``cross_val_predict``). This keeps the baseline honest:
every reported number comes from data the model did not train on.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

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
