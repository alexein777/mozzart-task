# Implementation Summary — Feature Engineering slice

Handoff document for the Reviewer Agent. Overwrites the previous version.

## Implemented task
PLAN §4.2 (notebook `02`) and §4.3 (`features.py`): moved all feature logic into a
pure, tested source module and built a thin notebook that calls it, justifies each
feature, validates signal, and persists the processed dataset.

## Files changed
- **`src/churn_prediction/features.py`** (NEW) — pure feature-engineering module; single source of truth for the modelling contract.
- **`notebooks/02_feature_engineering.ipynb`** (NEW) — explanatory wrapper: setup → zero-activity removal → derivations/rationale → validation → persist → handoff.
- **`tests/test_features.py`** (NEW) — 11 unit tests for the module.
- **`tests/test_config.py`** (FIXED) — was stale after the config refactor (asserted `data_dir == "data/raw"`); rewritten to match the Path-based config.
- **`data/processed/features.csv`** (GENERATED) — 9,999 rows × (20 features + `churn`).

## `features.py` design
- **Column contract:** `DROP_IMMEDIATELY` (leaky/id/constant) vs. `DATE_INPUT_COLUMNS` (consumed then dropped) — resolves the prior review's Major finding so `tenure_at_first_bet` can be built.
- **`FEATURE_COLUMNS`** = 13 `BASE_NUMERIC_FEATURES` + 7 `ENGINEERED_FEATURES` — imported by pipeline/scripts to avoid train/serve skew.
- **`engineer_features(df, *, drop_inactive=True)`** — pure; drops the single zero-activity player, parses date inputs, computes ratios with a safe divide (zero denom → `NaN`, never `inf`), returns exactly `FEATURE_COLUMNS` with the index preserved for target alignment.
- **`drop_inactive_players`** — removes `live_bets_count == 0` rows (the `USER_16042` decision).

## Engineered features
`payout_ratio`, `avg_deposit_amount`, `bets_per_active_day`, `recency_ratio`,
`tenure_at_first_bet`, `active_day_gap`, `made_deposit`.

## Key correctness finding (fixed during this slice)
The deposit block has **three** states, not two: positive `deposit_count`, explicit
`0` (489 players, `total_deposit_amount == 0`), and missing (~502, structural). The
initial `made_deposit = deposit_count.notna()` wrongly flagged the 489 explicit-zero
players as depositors. Corrected to `made_deposit = (deposit_count.fillna(0) > 0)`, so
both zero and missing map to 0. Verified: `made_deposit == 0` → 990 rows
(501 missing after the inactive-row drop + 489 explicit zero), matching the
`avg_deposit_amount` NaN count exactly. A dedicated test covers the explicit-zero case.

## Validation
- `uv run pytest -q` → **14 passed** (11 features + 3 config).
- `uv run --group notebook jupyter nbconvert --execute --inplace notebooks/02_feature_engineering.ipynb` → all cells executed, no errors.
- Output sanity-checked: shape (9999, 21), NaN pattern as expected (deposit-derived only), `tenure_at_first_bet` range 0–1962 days.

## Design decisions / notes
- Imputation and scaling are intentionally **not** done here — the processed CSV keeps
  `NaN` in deposit-derived columns; imputation belongs in the sklearn `Pipeline` (notebook `04`).
- `active_day_gap = 90 − days_active_in_observation` is deliberately collinear with
  `days_active`/`bet_day_rate` (per PLAN); harmless for trees, handled by regularisation
  for linear models. Flagged in the notebook's handoff section.

## Known limitations / risks
- The missing-vs-explicit-zero deposit distinction is collapsed into a single
  `made_deposit` flag; if the two states turn out to be semantically different, a second
  `deposit_info_missing` indicator could be added later.
- `nbconvert` emits a cosmetic unencrypted-TCP kernel warning (not an error).

## Suggested commit message
```
feat(features): add feature engineering module, notebook, and tests

Add pure churn_prediction.features (engineer_features + FEATURE_COLUMNS
contract), notebook 02 that calls/justifies/validates/persists it, and
unit tests. Split date columns into drop-immediately vs consume-then-drop,
drop the zero-activity player, and fix made_deposit to treat explicit-zero
and missing deposits alike. Writes data/processed/features.csv.
```
