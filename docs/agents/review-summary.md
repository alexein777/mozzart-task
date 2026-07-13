# Review Summary — `01_eda.ipynb` (Iteration 2)

Reviewer handoff document. Supersedes the previous version.

## Summary

Re-reviewed `notebooks/01_eda.ipynb` after the Developer addressed the first-round
findings. **All 6 findings (2 Major, 4 Minor) are resolved.** The notebook now
executes cleanly end-to-end: a fresh `nbconvert --execute` produced contiguous
execution counts 1–16 with **no errors**, and the committed on-disk notebook already
carries those same contiguous counts (no stale/skipped cell remains). Statistics were
verified against the raw data in the previous round and are unchanged. **No Critical,
no Major, no Minor findings remain. Approved to proceed to feature engineering.**

Note: the `copilot_getNotebookSummary` "none executed" signal reflects the absence of
a live VS Code kernel session, not the saved artifact — the on-disk `execution_count`
values are contiguous 1–16.

## Findings

No open findings. Resolution of the previous round:

```
[RESOLVED] [MAJOR] Reproducibility — clean-execute artifact
Previously the df.describe() cell was stale (exec_count 3 among 19–33). The committed
notebook now has contiguous execution counts 1–16; a headless nbconvert --execute
reproduces them with no errors. Verified.
```

```
[RESOLVED] [MAJOR] Date columns handoff conflict
§7 now separates DROP_IMMEDIATELY (live_bets_count_outcome_window, user_id,
observation_start/end_date) from DATE_FEATURE_INPUTS (registration_date,
first_live_bet_date, last_live_bet_date = consume then drop). §8 handoff and
features.py guidance updated to preserve tenure_at_first_bet inputs. Verified.
```

```
[RESOLVED] [MINOR] Zero-activity player edge case
New "Zero-activity edge case" note documents USER_16042 (live_bets_count = 0, source
of the 3 single-value NaNs, days_since_last_bet = 90 sentinel) with an explicit
decision to drop the row in notebook 02 before date-derived features. Verified.
```

```
[RESOLVED] [MINOR] Unused import + inaccurate narrative
`import sys` removed; setup markdown reworded to state the editable install requires
no path manipulation. Verified.
```

```
[RESOLVED] [MINOR] Interpretation tension (recency vs engagement)
§6 and §8 now explicitly reconcile the +117% relative-mean gap for days_since_last_bet
with its lower Spearman rank (0.23) vs engagement counts (≈|0.44|), deferring to
multivariate SHAP in notebook 04. Verified.
```

```
[RESOLVED] [MINOR] Inconsistent symlog skew test
Boxplot and violin cells now use abs(skew) > SKEW_THRESHOLD, consistent with the
histogram cell. Verified (clean execution).
```

## What Works Well

- **Full reproducibility now demonstrable.** Contiguous 1–16 execution counts on disk
  and a clean headless re-run with no errors — the artifact matches its stated
  validation.
- **Precise, actionable leakage taxonomy.** The three-way split (drop immediately /
  consume then drop / keep), backed by named constants in code, removes the ambiguity
  that could have broken the feature-engineering slice.
- **Honest, self-correcting interpretation.** The recency-vs-engagement reconciliation
  and the documented zero-activity edge case show the analysis reasons about its own
  limits rather than overclaiming.
- **Numerical integrity** (verified in round 1): churn 17.28%, imbalance 4.79:1, group
  means, and Spearman ranking all match the raw data.

## Recommended Next Steps

1. Proceed to `src/churn_prediction/features.py` + `02_feature_engineering.ipynb`
   (PLAN steps 2–3), implementing the handoff exactly:
   - split drops into DROP_IMMEDIATELY vs consume-then-drop date inputs;
   - drop the single zero-activity row (USER_16042) before date-derived features;
   - engineer ratio/normalised features + tenure_at_first_bet + deposit-present flag;
   - persist to data/processed/features.csv.
2. Lift the NUMERIC_FEATURES / LEAKY_COLUMNS / ID_COLUMNS / DATE_COLUMNS groupings from
   the notebook into features.py as the single source of truth to avoid drift.

No blockers. The EDA slice is complete and sound.
