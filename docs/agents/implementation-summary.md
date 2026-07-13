# Implementation Summary — Baseline Model slice

Handoff document for the Reviewer Agent. Overwrites the previous version.

## Implemented task
PLAN §4.3/§4.2 (partial): built the shared `pipeline.py` + `evaluate.py` modules and a
deliberately **minimal** baseline notebook (`03_baseline.ipynb`) — plain logistic
regression, median imputation + scaling, 5-fold stratified CV, full metric suite and
plots. Goal was quick signal on the EDA/feature-engineering work, not an optimal model.

## Files changed
- **`src/churn_prediction/pipeline.py`** (NEW) — `build_preprocessor` (median impute + standard scale on `FEATURE_COLUMNS`), `build_pipeline(model)`, `build_logistic_baseline`.
- **`src/churn_prediction/evaluate.py`** (NEW) — `compute_metrics` (ROC-AUC, PR-AUC, Brier, precision/recall/F1) + `plot_roc`/`plot_precision_recall`/`plot_calibration`/`plot_confusion`/`plot_evaluation`. Operate on `(y_true, y_proba)` so they work with OOF predictions.
- **`notebooks/03_baseline.ipynb`** (NEW) — setup → features/target → pipeline → CV eval → plots → coefficient sanity check → findings/handoff.
- **`tests/test_pipeline.py`** (NEW, 3) and **`tests/test_evaluate.py`** (NEW, 8).
- **`reports/figures/`** — `07_baseline_evaluation.png`, `08_baseline_coefficients.png`.

## Design decisions
- **Plain LogisticRegression** (default L2, no class weight, no threshold tuning) — keeps metrics reflective of raw feature signal; imbalance handling deferred to notebook `04`. L2 also neutralises the affine-duplicate features so the design matrix stays conditioned.
- **Out-of-fold evaluation** via `cross_val_predict` — every reported number is on held-out data. Per-fold ROC-AUC via `cross_val_score` for stability.
- Evaluation helpers decoupled from the model (take `y_true, y_proba`) — more testable and reusable than the PLAN's `(model, X, y)` signature; a deliberate, documented deviation.
- Imputation kept in the pipeline (fit per-fold), not in `features.py` — no leakage; the processed CSV keeps its deposit `NaN`s.

## Results (5-fold stratified CV, out-of-fold)
- **ROC-AUC = 0.840 ± 0.009** (stable across folds) — well above 0.5.
- **PR-AUC = 0.503** vs a 0.173 positive rate → ~2.9× lift.
- **Brier = 0.109** — plain LR is already reasonably calibrated.
- At 0.5 threshold: precision 0.61, **recall 0.27** (expected under imbalance; recall is the notebook-04 lever).
- Coefficients directionally match EDA: `live_bets_count` dominant (≈ −1.5), activity/recency signs all sensible, no counter-intuitive signs.

## Validation
- `uv run pytest -q` → **25 passed** (11 features + 3 config + 3 pipeline + 8 evaluate).
- `uv run --group notebook jupyter nbconvert --execute --inplace notebooks/03_baseline.ipynb` → all cells executed, no errors; 2 figures written.
- `get_errors` on both new modules: clean.

## Known limitations / risks
- Deliberately un-tuned: no class weighting, threshold optimisation, or model comparison (all scoped to notebook `04`).
- Affine-duplicate features (`recency_ratio`/`days_since_last_bet`, `active_day_gap`/`days_active_in_observation`) retained; L2 handles them but one form of each could be dropped for linear models.
- `nbconvert` emits a cosmetic unencrypted-TCP kernel warning (not an error).

## Suggested commit message
```
feat(baseline): add pipeline + evaluate modules and baseline notebook

Add churn_prediction.pipeline (median impute + scale + LogReg factory) and
churn_prediction.evaluate (metrics + ROC/PR/calibration/confusion plots),
with unit tests. Notebook 03 runs 5-fold OOF CV: ROC-AUC 0.84, PR-AUC 0.50
(2.9x lift), confirming the engineered features carry churn signal.
```
