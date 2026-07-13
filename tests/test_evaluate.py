import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from churn_prediction.evaluate import (  # noqa: E402
    compute_metrics,
    plot_calibration,
    plot_confusion,
    plot_evaluation,
    plot_precision_recall,
    plot_roc,
)


@pytest.fixture
def separable():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_proba = np.array([0.05, 0.1, 0.2, 0.3, 0.7, 0.8, 0.9, 0.95])
    return y_true, y_proba


def test_compute_metrics_keys(separable):
    metrics = compute_metrics(*separable)
    assert set(metrics) == {
        "roc_auc",
        "pr_auc",
        "brier",
        "precision",
        "recall",
        "f1",
        "threshold",
    }


def test_compute_metrics_perfect_separation(separable):
    metrics = compute_metrics(*separable)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["brier"] < 0.1


def test_threshold_changes_predictions():
    y_true = np.array([0, 1, 1, 0])
    y_proba = np.array([0.4, 0.6, 0.45, 0.3])
    low = compute_metrics(y_true, y_proba, threshold=0.35)
    high = compute_metrics(y_true, y_proba, threshold=0.5)
    assert low["recall"] >= high["recall"]


@pytest.mark.parametrize("plot_fn", [plot_roc, plot_precision_recall, plot_calibration])
def test_curve_plots_return_axes(separable, plot_fn):
    ax = plot_fn(*separable)
    assert isinstance(ax, plt.Axes)
    plt.close("all")


def test_plot_confusion_returns_axes(separable):
    ax = plot_confusion(*separable, threshold=0.5)
    assert isinstance(ax, plt.Axes)
    plt.close("all")


def test_plot_evaluation_grid(separable):
    fig, axes = plot_evaluation(*separable)
    assert axes.shape == (2, 2)
    plt.close(fig)
