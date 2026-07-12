# Churn Prediction Interview Workspace

This repository is set up as a uv-managed Python project for fast iteration on churn prediction tasks (EDA, feature experiments, baseline models, and notebook prototyping).

## 1) One-time setup

Install uv (if needed):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"
```

Create/sync the virtual environment from the lockfile:

```bash
uv sync
```

## 2) Dependency model in this repo

- Main dependencies (always installed): `numpy`, `pandas`, `scikit-learn`, `python-dotenv`
- Notebook group: `jupyterlab`, `ipykernel`, `matplotlib`, `seaborn`, `plotly`

Install everything including notebook tools:

```bash
uv sync --all-groups
```

Install only base dependencies:

```bash
uv sync
```

## 3) Daily uv commands you'll use

Add a package:

```bash
uv add xgboost
```

Add a notebook-only package:

```bash
uv add --group notebook missingno
```

Remove a package:

```bash
uv remove xgboost
```

Run Python inside project env:

```bash
uv run python -c "import sklearn; print(sklearn.__version__)"
```

Run a module/script:

```bash
uv run python scripts/train_baseline.py
```

## 4) Notebooks

Start JupyterLab with notebook dependencies:

```bash
uv run --group notebook jupyter lab
```

In VS Code notebooks, pick the interpreter from:

```text
.venv/bin/python
```

Starter notebook is available at `notebooks/00_kickoff.ipynb`.

## 5) Environment variables

Copy `.env.example` to `.env` and fill values as needed:

```bash
cp .env.example .env
```

## 6) Project layout

```text
.
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── models/
├── notebooks/
├── reports/
│   └── figures/
├── scripts/
├── src/
│   └── churn_prediction/
├── tests/
├── pyproject.toml
└── uv.lock
```

## 7) Suggested interview workflow

1. Put the provided dataset into `data/raw/`.
2. Explore in `notebooks/00_kickoff.ipynb`.
3. Move stable preprocessing/model code into `scripts/` or `src/churn_prediction/`.
4. Save trained artifacts in `models/`.
5. Save final charts in `reports/figures/`.

