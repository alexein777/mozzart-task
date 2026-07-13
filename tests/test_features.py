import numpy as np
import pandas as pd
import pytest

from churn_prediction.features import (
    BASE_NUMERIC_FEATURES,
    DROP_IMMEDIATELY,
    FEATURE_COLUMNS,
    OBSERVATION_WINDOW_DAYS,
    drop_inactive_players,
    engineer_features,
)


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """Two active players plus one zero-activity player (to be dropped)."""
    return pd.DataFrame(
        {
            "user_id": ["USER_1", "USER_2", "USER_INACTIVE"],
            "registration_date": ["2024-01-01", "2025-01-01", None],
            "observation_start_date": ["2025-10-03"] * 3,
            "observation_end_date": ["2025-12-31"] * 3,
            "first_live_bet_date": ["2024-01-11", "2025-01-06", None],
            "last_live_bet_date": ["2025-12-30", "2025-12-20", None],
            "tenure_days": [700, 364, 200],
            "live_bets_count": [40, 10, 0],
            "avg_bet_amount": [5.0, 2.0, np.nan],
            "total_turnover": [200.0, 20.0, 0.0],
            "total_payout": [150.0, 25.0, 0.0],
            "ggr": [50.0, -5.0, 0.0],
            "ggr_margin": [0.25, -0.25, np.nan],
            "deposit_count": [4.0, np.nan, np.nan],
            "total_deposit_amount": [100.0, np.nan, np.nan],
            "deposit_to_turnover_ratio": [0.5, np.nan, np.nan],
            "days_active_in_observation": [20, 5, 0],
            "bet_day_rate": [0.222, 0.056, 0.0],
            "days_since_last_bet": [1, 11, 90],
            "live_bets_count_outcome_window": [3, 0, 0],
            "churn": [0, 1, 1],
        }
    )


def test_drop_inactive_players_removes_zero_activity(raw_df):
    result = drop_inactive_players(raw_df)
    assert len(result) == 2
    assert "USER_INACTIVE" not in result["user_id"].values


def test_engineer_features_returns_exact_contract(raw_df):
    features = engineer_features(raw_df)
    assert list(features.columns) == FEATURE_COLUMNS


def test_engineer_features_excludes_leaky_and_id_columns(raw_df):
    features = engineer_features(raw_df)
    for col in DROP_IMMEDIATELY:
        assert col not in features.columns
    assert "churn" not in features.columns


def test_engineer_features_drops_inactive_row_by_default(raw_df):
    features = engineer_features(raw_df)
    assert len(features) == 2


def test_engineer_features_can_keep_inactive_row(raw_df):
    features = engineer_features(raw_df, drop_inactive=False)
    assert len(features) == 3


def test_index_preserved_for_target_alignment(raw_df):
    features = engineer_features(raw_df)
    aligned_target = raw_df.loc[features.index, "churn"]
    assert list(aligned_target) == [0, 1]


def test_derived_values_are_correct(raw_df):
    features = engineer_features(raw_df).reset_index(drop=True)

    # Player 1: payout 150 / turnover 200 = 0.75
    assert features.loc[0, "payout_ratio"] == pytest.approx(0.75)
    # avg deposit 100 / 4 = 25
    assert features.loc[0, "avg_deposit_amount"] == pytest.approx(25.0)
    # bets 40 / 20 active days = 2.0
    assert features.loc[0, "bets_per_active_day"] == pytest.approx(2.0)
    # recency 1 / 90
    assert features.loc[0, "recency_ratio"] == pytest.approx(
        1 / OBSERVATION_WINDOW_DAYS
    )
    # first bet 2024-01-11 - registration 2024-01-01 = 10 days
    assert features.loc[0, "tenure_at_first_bet"] == 10
    # 90 - 20 active days = 70
    assert features.loc[0, "active_day_gap"] == 70
    # made a deposit
    assert features.loc[0, "made_deposit"] == 1


def test_made_deposit_flag_reflects_missing_deposits(raw_df):
    features = engineer_features(raw_df).reset_index(drop=True)
    # Player 2 has no deposit record -> flag 0 and NaN avg deposit.
    assert features.loc[1, "made_deposit"] == 0
    assert np.isnan(features.loc[1, "avg_deposit_amount"])


def test_made_deposit_flag_treats_explicit_zero_as_no_deposit():
    df = pd.DataFrame(
        {
            "user_id": ["U_ZERO"],
            "registration_date": ["2024-01-01"],
            "observation_start_date": ["2025-10-03"],
            "observation_end_date": ["2025-12-31"],
            "first_live_bet_date": ["2024-01-02"],
            "last_live_bet_date": ["2025-12-30"],
            "tenure_days": [700],
            "live_bets_count": [5],
            "avg_bet_amount": [1.0],
            "total_turnover": [50.0],
            "total_payout": [10.0],
            "ggr": [40.0],
            "ggr_margin": [0.8],
            "deposit_count": [0.0],  # explicit zero -> not a depositor
            "total_deposit_amount": [0.0],
            "deposit_to_turnover_ratio": [0.0],
            "days_active_in_observation": [3],
            "bet_day_rate": [0.033],
            "days_since_last_bet": [1],
            "live_bets_count_outcome_window": [0],
            "churn": [1],
        }
    )
    features = engineer_features(df).reset_index(drop=True)
    assert features.loc[0, "made_deposit"] == 0
    assert np.isnan(features.loc[0, "avg_deposit_amount"])


def test_safe_divide_yields_nan_not_inf():
    df = pd.DataFrame(
        {
            "user_id": ["U"],
            "registration_date": ["2024-01-01"],
            "observation_start_date": ["2025-10-03"],
            "observation_end_date": ["2025-12-31"],
            "first_live_bet_date": ["2024-01-02"],
            "last_live_bet_date": ["2025-12-30"],
            "tenure_days": [700],
            "live_bets_count": [5],
            "avg_bet_amount": [1.0],
            "total_turnover": [0.0],  # zero denominator for payout_ratio
            "total_payout": [10.0],
            "ggr": [-10.0],
            "ggr_margin": [np.nan],
            "deposit_count": [0.0],  # zero denominator for avg_deposit_amount
            "total_deposit_amount": [50.0],
            "deposit_to_turnover_ratio": [np.nan],
            "days_active_in_observation": [3],
            "bet_day_rate": [0.033],
            "days_since_last_bet": [1],
            "live_bets_count_outcome_window": [0],
            "churn": [1],
        }
    )
    features = engineer_features(df).reset_index(drop=True)
    assert np.isnan(features.loc[0, "payout_ratio"])
    assert np.isnan(features.loc[0, "avg_deposit_amount"])
    assert not np.isinf(features.loc[0, "payout_ratio"])


def test_base_numeric_features_passed_through(raw_df):
    features = engineer_features(raw_df).reset_index(drop=True)
    for col in BASE_NUMERIC_FEATURES:
        assert col in features.columns
    assert features.loc[0, "total_turnover"] == pytest.approx(200.0)
