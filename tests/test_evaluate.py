import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from churn_prediction.evaluate import (  # noqa: E402
    best_threshold,
    compare_models_cv,
    compute_metrics,
    plot_calibration,
    plot_confusion,
    plot_cumulative_gain,
    plot_evaluation,
    plot_precision_recall,
    plot_roc,
    plot_threshold_curves,
    threshold_sweep,
    top_k_metrics,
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


def test_threshold_sweep_columns(separable):
    sweep = threshold_sweep(*separable, beta=2.0)
    assert {"threshold", "precision", "recall", "f1", "f2"} <= set(sweep.columns)
    assert len(sweep) > 0


def test_best_threshold_in_range(separable):
    bt = best_threshold(*separable, beta=2.0)
    assert 0.0 < bt < 1.0


def test_best_threshold_recall_favouring():
    # A high beta should not pick a threshold that sacrifices all recall.
    y_true = np.array([0, 0, 0, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.45, 0.5, 0.9])
    bt = best_threshold(y_true, y_proba, beta=2.0)
    y_pred = (y_proba >= bt).astype(int)
    assert y_pred.sum() >= 1


def test_plot_threshold_curves_returns_axes(separable):
    ax = plot_threshold_curves(*separable, beta=2.0)
    assert isinstance(ax, plt.Axes)
    plt.close("all")


def test_compare_models_cv_ranks_by_pr_auc():
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=120), "b": rng.normal(size=120)})
    y = (X["a"] + rng.normal(scale=0.3, size=120) > 0).astype(int)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    models = {
        "logreg": LogisticRegression(),
        "dummy": DummyClassifier(strategy="stratified", random_state=0),
    }
    table, oof = compare_models_cv(models, X, y, cv)
    assert set(table.index) == {"logreg", "dummy"}
    assert set(oof) == {"logreg", "dummy"}
    # Table is sorted by PR-AUC descending; logreg should beat the dummy.
    assert table.index[0] == "logreg"


def test_top_k_metrics_perfect_ranking(separable):
    # Top 50% (the 4 positives) are perfectly ranked first.
    m = top_k_metrics(*separable, k=0.5)
    assert m["n_flagged"] == 4
    assert m["precision"] == pytest.approx(1.0)
    assert m["capture"] == pytest.approx(1.0)
    assert m["lift"] == pytest.approx(2.0)  # base rate 0.5 -> lift 2x


def test_plot_cumulative_gain_returns_axes(separable):
    ax = plot_cumulative_gain(*separable)
    assert isinstance(ax, plt.Axes)
    plt.close("all")
