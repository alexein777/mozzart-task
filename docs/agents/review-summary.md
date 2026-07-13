# Review Summary — Feature Engineering slice (`features.py` + `02_feature_engineering.ipynb`)

Reviewer handoff document. Supersedes the previous version.

## Summary

Reviewed `src/churn_prediction/features.py`, `notebooks/02_feature_engineering.ipynb`,
`tests/test_features.py`, and the generated `data/processed/features.csv` against the
EDA handoff and PLAN §4.2/§4.3. **Quality is high and the EDA handoff was followed
faithfully.** I independently recomputed the entire feature matrix and it matches the
persisted CSV byte-for-byte; all 14 tests pass; both the module and notebook are pure
and reproducible (notebook on-disk execution counts contiguous 1–8). Every specific
handoff instruction is implemented: the drop-immediately vs consume-then-drop date
split, the zero-activity row removal, `tenure_at_first_bet`, the `made_deposit`
structural-missingness flag, and persistence to `data/processed/features.csv`.
**0 Critical, 0 Major, 2 Minor.** Approved to proceed to the baseline model.

## Findings

```
[MINOR] [Clean Code / ML] — Two "engineered" features are perfect affine copies of retained base columns

File: src/churn_prediction/features.py — recency_ratio, active_day_gap
Problem: recency_ratio = days_since_last_bet / 90 is a pure rescaling of the base
  feature days_since_last_bet (verified Pearson = 1.0), and active_day_gap =
  90 - days_active_in_observation is a pure affine transform of days_active_in_observation
  and bet_day_rate (verified Pearson = -1.0). All of base + derived are kept in
  FEATURE_COLUMNS, so the design matrix contains exact linear duplicates. The notebook
  documents the active_day_gap redundancy but does NOT flag the identical recency_ratio
  case; the /90 normalisation is also redundant with the StandardScaler in the planned
  pipeline.
Why it matters: For unregularised linear models this makes the design matrix singular;
  for the regularised LogisticRegression/tree candidates it is harmless but adds no
  information and slightly dilutes the "engineered features add signal" narrative
  (their univariate Spearman is identical to the base column by construction).
Recommended fix: Either (a) drop the base or the derived form of each pair before
  modelling, or (b) explicitly document that recency_ratio is a scaled duplicate of
  days_since_last_bet (as already done for active_day_gap) and rely on regularisation.
  A one-line note in the notebook handoff covering recency_ratio closes the gap.
```

```
[MINOR] [Interpretation] — Two engineered features carry ~zero univariate signal but this is not surfaced

File: notebook 02, §3 validation cell (Spearman table)
Problem: payout_ratio (Spearman -0.013) and tenure_at_first_bet (0.001) show negligible
  univariate association with churn. The validation cell prints the numbers but the
  narrative does not comment, so a reader could assume all seven engineered features
  earned their place.
Why it matters: Retaining them is fine (they may contribute via interactions and the
  PLAN requested them), but leaving the near-zero signal uncommented is slightly
  misleading and misses a chance to pre-register a pruning decision.
Recommended fix: Add one sentence: payout_ratio and tenure_at_first_bet show no
  univariate signal and are retained pending multivariate SHAP in notebook 04, to be
  pruned if they contribute nothing.
```

## What Works Well

- **Faithful, complete handoff execution.** Every item from the prior EDA review is
  implemented exactly: DROP_IMMEDIATELY vs DATE_INPUT_COLUMNS split, single
  zero-activity row dropped before date features, tenure_at_first_bet built from the
  preserved date inputs, made_deposit flag, and CSV persistence.
- **Correct handling of a real three-state deposit bug.** The `made_deposit =
  (deposit_count.fillna(0) > 0)` fix correctly collapses explicit-zero (489) and
  missing (501 post-drop) into "no deposit" = 990, which I confirmed matches the
  avg_deposit_amount NaN count exactly. A dedicated test guards the explicit-zero case.
- **Clean architecture / no train-serve skew.** All logic lives in one pure module
  used by both the notebook and (future) scoring; FEATURE_COLUMNS is the single source
  of truth; safe-divide yields NaN not inf (verified no infinities in the output); no
  leakage (live_bets_count_outcome_window and identifiers excluded).
- **Strong tests and reproducibility.** 14 passing behaviour-asserting tests (contract,
  leakage exclusion, index alignment for target, derived-value math, NaN-not-inf,
  drop-inactive toggle); independent recompute matches the persisted CSV exactly;
  tenure_at_first_bet has no NaN/negatives (0–1962) and recency_ratio stays in [0, 0.8].

## Recommended Next Steps

1. (Minor) Add a one-line note documenting recency_ratio as a scaled duplicate of
   days_since_last_bet (matching the active_day_gap note); optionally drop one form of
   each affine pair before modelling.
2. (Minor) Comment on the two near-zero-signal engineered features (payout_ratio,
   tenure_at_first_bet) and pre-register a SHAP-based pruning decision for notebook 04.
3. Proceed to PLAN step 4–5: `src/churn_prediction/pipeline.py` + `evaluate.py` and
   `03_baseline.ipynb`, consuming `data/processed/features.csv` and importing
   FEATURE_COLUMNS. Ensure the pipeline's median imputation + missing-indicator interacts
   sensibly with the deliberately-retained deposit NaNs and the made_deposit flag.

No blockers. The feature engineering slice is correct, well-tested, and safe to build on.
