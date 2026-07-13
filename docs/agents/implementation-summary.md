# Implementation Summary — `01_eda.ipynb`

Handoff document for the Reviewer Agent.

## Implemented task
Built `notebooks/01_eda.ipynb` per PLAN.md §4.2, covering all 8 prescribed EDA sections, then resolved all Reviewer findings (2 Major, 4 Minor) from `docs/agents/review-summary.md`. The notebook has 31 cells (16 code + 15 markdown).

## Files changed
- `notebooks/01_eda.ipynb` — full EDA notebook (executed, outputs + figures embedded).
- `reports/figures/` — 6 new figures: `01_missing_value_heatmap.png`, `02_target_distribution.png`, `03_feature_distributions.png`, `04_outlier_boxplots.png`, `05_correlation_heatmap.png`, `06_bivariate_by_churn.png`.

## Notebook structure (maps 1:1 to PLAN §4.2)
0. Environment & data loading — reuses the editable-installed `churn_prediction` package; paths resolved centrally by `churn_prediction.config.load_config` (no path manipulation).
1. Dataset overview — dtypes/missing/unique table, numeric `describe`, missing-value heatmap.
2. Target distribution — class-balance bar chart + explicit imbalance ratio.
3. Feature distributions — explicit column groups + histogram grid (symlog for |skew|>2).
4. Outlier analysis — IQR flagging table + monetary boxplots.
5. Correlation analysis — Spearman heatmap + ranked feature/target correlation.
6. Bivariate analysis — violin plots by churn + per-class mean table with relative gap.
7. Leakage audit — outcome-window / identifier / date checks with printed evidence.
8. Key findings — written takeaways + explicit handoff to notebook `02`.

## Key findings surfaced (data-verified)
- 10,000 rows × 21 cols, single temporal snapshot → stratified K-fold valid.
- Churn is the **minority** class at **17.28%** (imbalance ≈ 4.8:1). Note: PLAN assumption A3 (70–85% churn=1) was **inverted** — corrected in the notebook narrative.
- Missing: `avg_bet_amount` (690), deposit fields (~502, co-missing → structural/MNAR).
- `days_since_last_bet` mean roughly doubles for churned players (recency = dominant signal).
- `live_bets_count_outcome_window` perfectly separates classes (leak) → confirmed drop list.

## Design decisions
- Column groups (`NUMERIC_FEATURES`, `LEAKY_COLUMNS`, `ID_COLUMNS`, `DATE_COLUMNS`) defined explicitly with a completeness assertion — intended as the source of truth to lift into `src/churn_prediction/features.py`.
- Spearman (not Pearson) for correlation, given skew and monotonic relationships.
- Symlog axes for skewed features to keep negatives/zeros (e.g. `ggr`) plottable.
- Figures saved programmatically for reuse in `reports/solution.md`.

## Review findings resolved (from review-summary.md)
- **[Major] Reproducibility.** Re-ran `nbconvert --execute --inplace`; execution counts are now contiguous **1..16** with no unexecuted/stale cell (verified programmatically).
- **[Major] Date-column handoff.** §7, §8, the leakage code cell, and the handoff now distinguish **drop-immediately** (`live_bets_count_outcome_window`, `user_id`, `observation_start/end_date`) from **consume-then-drop** date inputs (`registration_date`, `first_live_bet_date`, `last_live_bet_date`) so `features.py` can build `tenure_at_first_bet`.
- **[Minor] Zero-activity player.** Surfaced `USER_16042` (single zero-bet row, NaN dates/`ggr_margin`) in the missingness narrative and §8, with an explicit decision to drop it in notebook `02`.
- **[Minor] Dead code.** Removed unused `import sys` and `from pathlib import Path`; reworded the setup markdown (no more "add src/ to the path").
- **[Minor] Interpretation tension.** Reconciled the Spearman ranking (engagement ≈ |0.44|) with the recency "largest relative gap" (+117%, ρ 0.23) in §6 and §8; SHAP in notebook `04` will arbitrate.
- **[Minor] Skew test.** All three plotting cells now use `abs(skew) > SKEW_THRESHOLD` consistently.

## Behaviour added/changed
- No source code or scripts modified. Notebook-only deliverable + generated figures.

## Tests added/updated
- None. EDA notebook has no unit-testable logic; correctness validated by full headless execution. Existing `tests/test_config.py` untouched.

## Validation run
- `uv run --group notebook jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb` → all cells executed with no errors; 6 figures written to `reports/figures/`.
- Verified all 16 code cells carry contiguous execution counts 1..16 (none `None`) by parsing the committed `.ipynb`.

## Known limitations / risks
- Notebook is exploratory; the column-group definitions are duplicated here and must be centralised in `features.py` (planned step 2) to avoid drift.
- `nbconvert` emits an unencrypted-TCP kernel warning — cosmetic, not an error.

## Suggested commit message
```
docs(eda): add exploratory data analysis notebook (01_eda)

Implement PLAN §4.2 EDA: overview, target imbalance, distributions,
outliers, Spearman correlation, bivariate analysis, and leakage audit.
Surface 17% churn minority class and days_since_last_bet as dominant
signal; save six figures to reports/figures/.
```
