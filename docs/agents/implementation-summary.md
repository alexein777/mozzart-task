# Implementation Summary — `01_eda.ipynb`

Handoff document for the Reviewer Agent.

## Implemented task
Built `notebooks/01_eda.ipynb` per PLAN.md §4.2, covering all 8 prescribed EDA sections. Replaced the 7 empty placeholder cells with 25 structured, narrated cells.

## Files changed
- `notebooks/01_eda.ipynb` — full EDA notebook (executed, outputs + figures embedded).
- `reports/figures/` — 6 new figures: `01_missing_value_heatmap.png`, `02_target_distribution.png`, `03_feature_distributions.png`, `04_outlier_boxplots.png`, `05_correlation_heatmap.png`, `06_bivariate_by_churn.png`.

## Notebook structure (maps 1:1 to PLAN §4.2)
0. Environment & data loading — robust project-root resolution via `pyproject.toml`, reuses `churn_prediction.config.load_config`.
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

## Behaviour added/changed
- No source code or scripts modified. Notebook-only deliverable + generated figures.

## Tests added/updated
- None. EDA notebook has no unit-testable logic; correctness validated by full headless execution. Existing `tests/test_config.py` untouched.

## Validation run
- `uv run --group notebook jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb` → **all 25 cells executed, no errors**, 6 figures written to `reports/figures/`.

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
