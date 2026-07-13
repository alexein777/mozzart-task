# Implementation Summary — Heavy Regularization Booster Re-check

Handoff document for the Reviewer Agent. Overwrites the previous version.

## Implemented task
Added a new post-diagnosis experiment in notebook 04 to explicitly re-train XGBoost and
LightGBM with very heavy regularization, then inspect OOF metrics again under the same
5-fold stratified CV protocol.

## Files changed
- `notebooks/04_model_selection.ipynb`
	- Inserted markdown section after the overfitting conclusion:
		- "Stress test: can very heavy regularisation rescue boosted trees?"
	- Inserted code cell that:
		- Builds `LightGBM (heavy-reg)` and `XGBoost (heavy-reg)` pipelines with strong
			capacity controls and L1/L2 penalties.
		- Evaluates against `LogReg (ref)` via `E.compare_models_cv(..., n_jobs=5)`.
		- Computes and displays train-vs-OOF PR-AUC gap for the heavy-regularized models.
	- Inserted a short interpretation markdown below the new code cell.

## Key design decisions
- Kept estimator-level threading at `n_jobs=1` and parallelized at CV level (`n_jobs=5`) to
	avoid nested parallel oversubscription.
- Used intentionally conservative hyperparameters to directly test the user hypothesis
	(high regularization and low tree capacity), not to chase leaderboard improvements.
- Reused existing notebook variables and shared evaluation helpers to keep the change local,
	consistent, and reviewable.

## Behavior and observed outcomes
- New heavy-regularization section now runs in notebook 04 and outputs both:
	- Comparative OOF metrics table (`roc_auc`, `pr_auc`, `brier`, `precision`, `recall`, `f1`)
	- Train-vs-OOF PR-AUC gap table for overfitting inspection
- Latest observed values from execution:
	- `LogReg (ref)`: PR-AUC 0.5018
	- `LightGBM (heavy-reg)`: PR-AUC 0.4898
	- `XGBoost (heavy-reg)`: PR-AUC 0.4889
	- Gaps narrowed for boosters vs prior tuned variants, but both remain below LogReg on OOF PR-AUC.

## Tests and validation
- Executed the newly added notebook cell directly in `notebooks/04_model_selection.ipynb`.
- Cell completed successfully (execution count advanced to 26), produced both result tables,
	and required no code changes outside the notebook.
- No pytest run was needed because no Python module/test files were modified.

## Known limitations / risks
- This is a focused notebook experiment; no artifact-selection logic was changed.
- Metrics reflect current data/features and CV setup; they may shift slightly on re-runs,
	but the comparative ordering is expected to remain stable unless features change.

## Suggested commit message
`feat(notebook-04): add heavy-regularization booster stress test after overfitting diagnosis`
