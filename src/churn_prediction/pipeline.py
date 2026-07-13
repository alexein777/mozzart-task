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
    *,
    impute: bool = True,
    strategy: str = "median",
    add_indicator: bool = False,
    scale: bool = True,
) -> ColumnTransformer:
    """Numeric preprocessing branch: optional imputation and standard scaling.

    Parameters let notebook 04 run imputation experiments and let tree models that
    handle ``NaN`` natively (XGBoost, LightGBM) skip imputation/scaling entirely.

    Parameters
    ----------
    impute:
        Add a ``SimpleImputer``. Set ``False`` for models that consume ``NaN`` natively.
    strategy:
        ``SimpleImputer`` strategy (``"median"``, ``"mean"``, ...).
    add_indicator:
        Append binary missing-indicator columns (captures structural missingness).
    scale:
        Add a ``StandardScaler`` (needed for linear/NN models; harmless for trees).
    """
    steps = []
    if impute:
        steps.append(
            ("imputer", SimpleImputer(strategy=strategy, add_indicator=add_indicator))
        )
    if scale:
        steps.append(("scaler", StandardScaler()))

    transformer = Pipeline(steps=steps) if steps else "passthrough"
    return ColumnTransformer(
        transformers=[("num", transformer, list(numeric_features))],
        remainder="drop",
    )


def build_pipeline(
    model: BaseEstimator,
    numeric_features: Sequence[str] = FEATURE_COLUMNS,
    *,
    impute: bool = True,
    strategy: str = "median",
    add_indicator: bool = False,
    scale: bool = True,
) -> Pipeline:
    """Wrap a classifier behind the shared, configurable preprocessor."""
    preprocessor = build_preprocessor(
        numeric_features,
        impute=impute,
        strategy=strategy,
        add_indicator=add_indicator,
        scale=scale,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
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
