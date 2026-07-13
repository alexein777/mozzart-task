import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from churn_prediction.features import FEATURE_COLUMNS
from churn_prediction.pipeline import (
    build_logistic_baseline,
    build_pipeline,
    build_preprocessor,
)


def _toy_frame(n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    data = {col: rng.normal(size=n) for col in FEATURE_COLUMNS}
    frame = pd.DataFrame(data)
    # Inject NaNs to exercise the imputer.
    frame.loc[0, "avg_deposit_amount"] = np.nan
    frame.loc[1, "payout_ratio"] = np.nan
    return frame


def test_build_preprocessor_imputes_and_scales():
    X = _toy_frame()
    pre = build_preprocessor()
    transformed = pre.fit_transform(X)
    assert transformed.shape == (len(X), len(FEATURE_COLUMNS))
    assert not np.isnan(transformed).any()


def test_preprocessor_passthrough_preserves_nans_for_native_models():
    X = _toy_frame()
    pre = build_preprocessor(impute=False, scale=False)
    transformed = pre.fit_transform(X)
    assert transformed.shape == (len(X), len(FEATURE_COLUMNS))
    # NaNs must survive so tree models (XGBoost/LightGBM) can consume them natively.
    assert np.isnan(transformed).any()


def test_preprocessor_add_indicator_appends_columns():
    X = _toy_frame()
    pre = build_preprocessor(add_indicator=True)
    transformed = pre.fit_transform(X)
    assert transformed.shape[1] > len(FEATURE_COLUMNS)
    assert not np.isnan(transformed).any()


def test_build_pipeline_wraps_given_model():
    model = LogisticRegression()
    pipe = build_pipeline(model)
    assert isinstance(pipe, Pipeline)
    assert pipe.named_steps["classifier"] is model
    assert "preprocessor" in pipe.named_steps


def test_logistic_baseline_fits_and_predicts_with_nans():
    X = _toy_frame()
    y = np.array([0, 1] * (len(X) // 2))
    pipe = build_logistic_baseline(random_state=42)
    pipe.fit(X, y)
    proba = pipe.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
