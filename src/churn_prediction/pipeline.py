"""Model pipeline construction.

A thin, reusable factory around scikit-learn so every notebook and script builds
the *same* preprocessing + model stack. All modelling features are numeric, so the
preprocessor is a single numeric branch: median imputation (robust to the skewed
monetary tails found in EDA) followed by standard scaling (needed for linear models
and neural nets; harmless for trees).

Imputation lives here, not in ``features.py`` — the processed dataset deliberately
retains ``NaN`` in the deposit-derived columns, and imputation must be fit on the
training folds only to avoid leakage.
"""

from __future__ import annotations

from collections.abc import Sequence

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from churn_prediction.features import FEATURE_COLUMNS


def build_preprocessor(
    numeric_features: Sequence[str] = FEATURE_COLUMNS,
) -> ColumnTransformer:
    """Median imputation + standard scaling on the numeric feature set."""
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("num", numeric, list(numeric_features))],
        remainder="drop",
    )


def build_pipeline(
    model: BaseEstimator, numeric_features: Sequence[str] = FEATURE_COLUMNS
) -> Pipeline:
    """Wrap a classifier behind the shared preprocessor."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_features)),
            ("classifier", model),
        ]
    )


def build_logistic_baseline(
    random_state: int = 42, numeric_features: Sequence[str] = FEATURE_COLUMNS
) -> Pipeline:
    """The baseline model: a plain (L2-regularised) logistic regression.

    Deliberately simple — no class weighting or threshold tuning — so the metrics
    reflect the raw signal in the features. Imbalance handling is a notebook-04
    concern. The default L2 penalty also neutralises the affine-duplicate features
    (``recency_ratio``/``days_since_last_bet``, ``active_day_gap``/
    ``days_active_in_observation``), so the design matrix stays well-conditioned.
    """
    model = LogisticRegression(max_iter=1000, random_state=random_state)
    return build_pipeline(model, numeric_features)
