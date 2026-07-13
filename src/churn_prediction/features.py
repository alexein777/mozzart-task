"""Feature engineering for the churn model.

Pure, framework-free transforms (no scikit-learn) so the exact same logic runs at
training time (notebook ``02`` / ``run_training.py``) and at scoring time
(``run_scoring.py``). Keeping this module the single source of truth for the
feature contract prevents train/serve skew.

Design decisions (grounded in ``notebooks/01_eda.ipynb``):

* Columns are split into two drop actions rather than one flat list:
  ``DROP_IMMEDIATELY`` (leakage / identifier / constant) and
  ``DATE_INPUT_COLUMNS`` (raw dates consumed to derive durations, then dropped).
* The single zero-activity player (``live_bets_count == 0``) is removed before any
  date-derived feature is computed, since its dates are missing and it carries no
  betting behaviour to learn from.
* Ratios use a safe divide (zero denominator -> ``NaN``) and are left un-imputed;
  imputation is the responsibility of the downstream sklearn pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Length of the observation window (2025-10-03 -> 2025-12-31), per the data
# dictionary (``bet_day_rate = days_active_in_observation / 90``).
OBSERVATION_WINDOW_DAYS = 90

# --- Column groups (mirror the executable contract in notebook 01) -----------

LEAKY_COLUMNS = ["live_bets_count_outcome_window"]
ID_COLUMNS = ["user_id"]
CONSTANT_DATE_COLUMNS = ["observation_start_date", "observation_end_date"]

# Raw dates that must not reach the model as timestamps, but are inputs to the
# engineered duration features. Consumed, then dropped.
DATE_INPUT_COLUMNS = ["registration_date", "first_live_bet_date", "last_live_bet_date"]

# Dropped straight away: leakage, identifiers, and constant columns carry no signal.
DROP_IMMEDIATELY = LEAKY_COLUMNS + ID_COLUMNS + CONSTANT_DATE_COLUMNS

# Behavioural features already available at the snapshot date (passed through).
BASE_NUMERIC_FEATURES = [
    "tenure_days",
    "live_bets_count",
    "avg_bet_amount",
    "total_turnover",
    "total_payout",
    "ggr",
    "ggr_margin",
    "deposit_count",
    "total_deposit_amount",
    "deposit_to_turnover_ratio",
    "days_active_in_observation",
    "bet_day_rate",
    "days_since_last_bet",
]

# Features derived in ``engineer_features``.
ENGINEERED_FEATURES = [
    "payout_ratio",
    "avg_deposit_amount",
    "bets_per_active_day",
    "recency_ratio",
    "tenure_at_first_bet",
    "active_day_gap",
    "made_deposit",
]

# The full modelling contract — the single source of truth imported by the
# pipeline builder and the training/scoring scripts.
FEATURE_COLUMNS = BASE_NUMERIC_FEATURES + ENGINEERED_FEATURES


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Element-wise division where a zero denominator yields ``NaN`` (not ``inf``)."""
    return numerator / denominator.replace(0, np.nan)


def drop_inactive_players(df: pd.DataFrame) -> pd.DataFrame:
    """Remove players with no betting activity in the observation window.

    These rows (``live_bets_count == 0``) have missing bet dates and no behaviour
    to model; keeping them would poison date-derived features and imputation.
    """
    return df.loc[df["live_bets_count"] > 0].copy()


def engineer_features(df: pd.DataFrame, *, drop_inactive: bool = True) -> pd.DataFrame:
    """Transform the raw player table into the modelling feature set.

    Pure function: no side effects, no imputation, no scaling. Returns a frame
    containing exactly ``FEATURE_COLUMNS``, with the (possibly filtered) index of
    the input preserved so the caller can align the target.

    Parameters
    ----------
    df:
        Raw player-level dataframe (as loaded from ``churn_dataset.csv``).
    drop_inactive:
        When ``True`` (default) zero-activity players are removed first.
    """
    df = df.copy()
    if drop_inactive:
        df = drop_inactive_players(df)

    for col in DATE_INPUT_COLUMNS:
        df[col] = pd.to_datetime(df[col], errors="coerce")

    features = df[BASE_NUMERIC_FEATURES].copy()

    # Payout efficiency: fraction of turnover returned to the player. High values
    # mean heavy losses relative to stake, a plausible churn driver.
    features["payout_ratio"] = _safe_divide(df["total_payout"], df["total_turnover"])

    # Typical deposit size — a proxy for player value tier.
    features["avg_deposit_amount"] = _safe_divide(
        df["total_deposit_amount"], df["deposit_count"]
    )

    # Engagement intensity: bets placed per day the player was actually active.
    features["bets_per_active_day"] = _safe_divide(
        df["live_bets_count"], df["days_active_in_observation"]
    )

    # Normalised recency in [0, 1]; closer to 1 == longer dormant at snapshot.
    features["recency_ratio"] = df["days_since_last_bet"] / OBSERVATION_WINDOW_DAYS

    # Adoption speed: days from registration to the first live bet.
    features["tenure_at_first_bet"] = (
        df["first_live_bet_date"] - df["registration_date"]
    ).dt.days

    # Days within the window with no betting activity.
    features["active_day_gap"] = (
        OBSERVATION_WINDOW_DAYS - df["days_active_in_observation"]
    )

    # Structural-missingness signal: 1 if the player made at least one deposit, else 0.
    # Both a missing deposit record and an explicit deposit_count of 0 mean "no funded
    # deposit in-window", so both map to 0.
    features["made_deposit"] = (df["deposit_count"].fillna(0) > 0).astype(int)

    return features[FEATURE_COLUMNS]
