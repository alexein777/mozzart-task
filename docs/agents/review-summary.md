# Review Summary — Baseline slice (`pipeline.py` + `evaluate.py` + `03_baseline.ipynb`)

Reviewer handoff document. Supersedes the previous version.

## Summary

Reviewed the baseline slice against its stated scope: a deliberately minimal model to
get fast, honest feedback on the EDA/feature-engineering decisions — with class
weighting, threshold tuning, imputation strategy, and model comparison explicitly
deferred to notebook `04`. Judged on that scope, **the slice is correct, clean, and
well-tested.** I reproduced every reported number exactly (ROC-AUC 0.840 ± 0.009,
PR-AUC 0.503, Brier 0.109, precision 0.61 / recall 0.27 at 0.5), all 25 tests pass, the
notebook is reproducible (on-disk execution counts contiguous 1–8), and evaluation is
genuinely leakage-free (out-of-fold via `cross_val_predict`, imputation/scaling fit
per-fold inside the pipeline). **0 Critical, 0 Major, 1 Minor.** Approved to proceed to
notebook `04`.

I did **not** flag the absence of threshold tuning, class weighting, imputation
alternatives, or model comparison — those are correctly scoped out of this iteration.

## Findings

```
[MINOR] [Interpretation] — Coefficient "dominance" and "no counter-intuitive sign" claims overstate what standardized LR coefficients can say under multicollinearity

File / cell: notebook 03, §5 coefficient sanity check + §6 findings
Problem: The narrative reads individual standardized coefficients as per-feature
  importance/effect ("live_bets_count dominates", "no sign is counter-intuitive").
  The feature set contains strongly collinear clusters — the engagement group
  (live_bets_count, days_active_in_observation, bet_day_rate, bets_per_active_day,
  active_day_gap) and the monetary group (total_turnover / total_payout / ggr), plus
  the two affine-duplicate pairs. Under L2 the shared signal is distributed somewhat
  arbitrarily: live_bets_count absorbs -1.51 while its near-duplicates get small
  coefficients, and within the monetary block total_payout actually takes a POSITIVE
  coefficient (+0.139, i.e. "raises churn") while total_turnover/ggr are negative — a
  classic sign-splitting artifact, not a real effect. So there IS a counter-intuitive
  sign, and "live_bets_count is the dominant driver" is partly an artifact of which
  collinear column absorbed the construct.
Why it matters: A reader could over-trust per-feature coefficient signs/magnitudes that
  are not stable under this collinearity. The aggregate direction (more engagement →
  less churn; longer recency → more churn) is sound and that is the valid conclusion
  from this check.
Recommended fix: Soften the framing — attribute dominance to the engagement *construct*
  rather than the single live_bets_count column, note the payout/turnover/ggr sign-split
  as an expected collinearity artifact, and reaffirm that per-feature importance is
  deferred to SHAP in notebook 04. No code change needed; this is a one-cell wording fix.
  (The notebook already partly hedges by pointing to SHAP and noting the affine pairs.)
```

## What Works Well

- **Leakage-free evaluation done right.** All reported metrics are pooled out-of-fold
  (`cross_val_predict`), and imputation + scaling are fit inside each CV fold via the
  pipeline — no train/test contamination. Per-fold ROC-AUC is reported for stability.
- **Correct, well-scoped baseline choices.** Plain L2 LogisticRegression with no
  imbalance handling keeps the metrics an honest read of raw feature signal; the
  notebook is explicit that 0.5 is the wrong operating point and defers tuning — matching
  the intended purpose exactly.
- **Clean, reusable modules with good separation.** `pipeline.py` (preprocessor + model
  factories keyed off FEATURE_COLUMNS) and `evaluate.py` (metrics/plots on
  `(y_true, y_proba)` so they work with OOF probabilities) are tidy, documented, and
  independently testable. 11 new tests (3 pipeline + 8 evaluate) cover impute-with-NaN,
  contract shape, metric keys/values, threshold monotonicity, and plot construction.
- **Honest, correct headline interpretation.** PR-AUC 0.50 vs 0.17 positive rate framed
  as ~2.9× lift; recall 0.27 correctly attributed to imbalance and deferred, not
  papered over. Every number verified against the data.

## Recommended Next Steps

1. (Minor) Reword the §5/§6 coefficient narrative to talk in terms of the engagement
   construct and flag the payout/turnover/ggr sign-split as a collinearity artifact;
   keep per-feature importance for SHAP in notebook 04.
2. Proceed to `04_model_selection.ipynb` (PLAN §4.2): class weighting + threshold
   optimisation (recall is the business lever), stronger candidates (RandomForest,
   GradientBoosting/XGBoost), calibration comparison, and SHAP — which will also
   arbitrate the low-univariate-signal features (payout_ratio, tenure_at_first_bet) and
   the affine-duplicate pairs. Treat this baseline (ROC-AUC 0.84 / PR-AUC 0.50) as the
   number to beat.

No blockers. The baseline slice achieves its goal: it confirms the engineered features
are learnable and gives a trustworthy reference point.
