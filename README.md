# Churn Prediction Project Guide

This repository contains an end-to-end churn prediction solution for the Mozzart ML task: exploratory analysis, feature engineering, model development, evaluation, and final conceptual/business answers.

## What To Read First

1. [reports/solution.md](reports/solution.md)
	Final written answers for Section II (questions 3-6): on-prem architecture, text/RAG usage, stakeholder alignment, and truth verification.

2. [notebooks/04_model_selection.ipynb](notebooks/04_model_selection.ipynb)
	Main modeling notebook with candidate comparison, tuning, overfitting diagnostics, threshold analysis, and calibration checks.

3. [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb), [notebooks/02_feature_engineering.ipynb](notebooks/02_feature_engineering.ipynb), [notebooks/03_baseline.ipynb](notebooks/03_baseline.ipynb)
	Supporting analysis flow from data understanding to baseline model.

## Repository Map (Important Paths)

### Data

- [data/raw/churn_dataset.csv](data/raw/churn_dataset.csv): source dataset provided in the task.
- [data/processed](data/processed): processed/model-ready datasets produced by feature engineering.
- [data/interim](data/interim): optional intermediate outputs.

### Notebooks (Story of the Work)

- [notebooks/00_kickoff.ipynb](notebooks/00_kickoff.ipynb): initial exploration scaffold.
- [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb): distributions, missingness, correlation patterns, and key risks.
- [notebooks/02_feature_engineering.ipynb](notebooks/02_feature_engineering.ipynb): engineered features and rationale.
- [notebooks/03_baseline.ipynb](notebooks/03_baseline.ipynb): baseline logistic regression and first evaluation suite.
- [notebooks/04_model_selection.ipynb](notebooks/04_model_selection.ipynb): model comparison, tuning, diagnostics, and final selection logic.

### Core Python Package

- [src/churn_prediction/config.py](src/churn_prediction/config.py): project paths and runtime configuration.
- [src/churn_prediction/features.py](src/churn_prediction/features.py): reusable feature transformations.
- [src/churn_prediction/pipeline.py](src/churn_prediction/pipeline.py): preprocessing and model pipeline builders.
- [src/churn_prediction/evaluate.py](src/churn_prediction/evaluate.py): metrics, CV evaluation helpers, and plotting utilities.

### Scripts

- [scripts/train_baseline.py](scripts/train_baseline.py): simple script entry point for quick baseline training.

### Outputs and Deliverables

- [reports/solution.md](reports/solution.md): final conceptual/business write-up (Section II).
- [reports/figures](reports/figures): exported notebook figures used in analysis and reporting.
- [models](models): saved model artifacts and metadata.

### Task and Planning Docs

- [docs/brief/task_definition.txt](docs/brief/task_definition.txt): original assignment text.
- [docs/brief/DATA_DICTIONARY.md](docs/brief/DATA_DICTIONARY.md): column definitions and churn target framing.
- [docs/agents/PLAN.md](docs/agents/PLAN.md): architecture/implementation plan used during development.

### Tests

- [tests/test_features.py](tests/test_features.py): feature engineering behavior.
- [tests/test_pipeline.py](tests/test_pipeline.py): preprocessing/pipeline contracts.
- [tests/test_evaluate.py](tests/test_evaluate.py): metrics and evaluation helpers.
- [tests/test_config.py](tests/test_config.py): configuration/path loading.

## How To Navigate By Goal

- "I want to understand the business answer": start at [reports/solution.md](reports/solution.md).
- "I want to inspect model choice and diagnostics": open [notebooks/04_model_selection.ipynb](notebooks/04_model_selection.ipynb).
- "I want reusable code, not notebook code": use [src/churn_prediction](src/churn_prediction).
- "I want to validate behavior quickly": run tests in [tests](tests).

## Minimal Setup (Brief)

This project uses `uv` for environment/dependency management.

```bash
uv sync --all-groups
```

Common commands:

```bash
uv run pytest -q
uv run --group notebook jupyter lab
```

In VS Code notebooks, use the interpreter at `.venv/bin/python`.

