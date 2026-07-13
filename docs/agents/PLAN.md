# Solution Plan — Mozzart Churn Prediction Task

> Architect handoff document. Defines scope, structure, and rationale for each deliverable. The Developer Agent should implement against this plan without deviation unless blockers arise.

---

## 1. Problem Restatement

**Business objective:** Identify live-betting players at risk of churning (no live bet in the 30 days after December 31, 2025) so the business team can intervene with targeted retention actions (bonuses, reactivation comms).

**What success looks like:**
- A well-calibrated, explainable binary classifier that ranks players by churn risk.
- Business stakeholders can act on a ranked list with a configurable risk threshold.
- A scoring pipeline that can be run on-prem without cloud dependencies.
- A written document answering the four conceptual questions (Sections II.3–II.6).

**Stakeholders:** Business retention team (consumers of predictions), ML/data team (owners of pipeline), senior interviewers evaluating depth and production-readiness.

---

## 2. Key Assumptions & Risks

| # | Assumption | Risk if Wrong |
|---|---|---|
| A1 | All rows in `churn_dataset.csv` represent a single temporal snapshot (Oct 3 – Dec 31, 2025) | If multiple cohorts are mixed, standard K-fold CV is invalid; need temporal CV |
| A2 | `live_bets_count_outcome_window` is always available for historical training rows but will be absent at scoring time | If it leaks through any preprocessing step, all model results are invalid |
| A3 | Class distribution is imbalanced (common in churn: 70–85% churn=1 for a declining user base) | If balanced, metric framing and class-weight strategy need revisiting |
| A4 | The dataset is a complete export — no selection bias (e.g., only active players were included) | If inactive players are excluded, the model scores active players correctly but can't catch early-stage churn |
| A5 | On-prem environment has Python 3.12+, scikit-learn, and sufficient RAM to load the dataset | If memory-constrained, batch scoring via chunked CSV reads is needed |
| A6 | No real-time scoring requirement — batch scoring on a regular cadence (daily/weekly) is sufficient | If near-real-time is needed, the architecture changes significantly (API endpoint, streaming feature store) |

---

## 3. Critical Challenges to the Original Plan

The following items in your original proposal require modification before implementation:

### 3.1 Multinomial Naive Bayes — Remove
**Problem:** MultinomialNB assumes non-negative integer features (designed for word-count vectors). Financial features like `avg_bet_amount`, `ggr_margin`, and `deposit_to_turnover_ratio` are continuous floats and can be zero or near-zero, violating the model's assumptions. Results would be misleading.  
**Replace with:** `XGBoost` or `LightGBM` (gradient boosted trees). These are the industry standard for tabular financial data, handle missing values natively, and are what betting operators actually use in production. GaussianNB is acceptable if a Bayes family model is still desired for comparison.

### 3.2 ResNet Architecture — Replace with MLP
**Problem:** ResNet (residual convolutional network) is designed for grid-structured data (images). Applying it to 20 tabular financial features has no architectural justification — residual skip connections over dense layers on this feature count add complexity with no signal.  
**Replace with:** A standard MLP (Multi-Layer Perceptron) with 2–3 hidden layers, batch normalization, dropout, and class-weighted loss. This is the correct architecture for tabular data and is defensible to an interviewer.

### 3.3 Feature Engineering Has No Dedicated Notebook
**Problem:** Task Section I.2 explicitly requires: *"create new variables and explain why they are relevant."* Burying feature engineering inside the model selection notebook hides this deliverable. Interviewers will look for it explicitly.  
**Fix:** Add a dedicated `02_feature_engineering.ipynb` that engineers features, justifies each one with domain logic, and saves the processed dataset to `data/processed/`.

### 3.4 Section II Conceptual Answers Are Missing from the Plan
**Problem:** Four of the six evaluation criteria (Questions 3–6) require a written document. This is roughly half the assessment. It is currently absent from the plan.  
**Fix:** Add `reports/solution.md` as a first-class deliverable covering on-prem architecture, GenAI/RAG integration, business alignment strategy, and truth verification experiment design.

### 3.5 The Baseline Notebook Duplicates Existing Work
**Problem:** `scripts/train_baseline.py` already implements logistic regression with stratified split and ROC-AUC. A notebook that replicates this without adding value wastes time.  
**Fix:** The baseline notebook (`02` before renumbering, `03` after) should wrap the existing script's logic but add: confusion matrix, precision-recall curve, calibration plot, and a short narrative — turning the script output into an interpretable artifact.

### 3.6 ROC-AUC Alone Is Insufficient
**Problem:** ROC-AUC is insensitive to class imbalance and gives no information about calibration or threshold choice. A retention campaign acts on a threshold — the business needs to know: "at this cutoff, what fraction of flagged players are truly at risk?"  
**Add to every modeling notebook:**
- Precision-Recall AUC (informative under imbalance)
- Brier Score (calibration)
- Calibration plot (reliability diagram)
- Threshold analysis: precision/recall/F1 vs threshold curve
- SHAP summary plot (global) + waterfall for a sample player (local)

---

## 4. Proposed Solution Architecture

### 4.1 Repository Structure (Final State)

```
data/
  raw/churn_dataset.csv
  interim/                     # intermediate transform outputs
  processed/features.csv       # engineered feature set saved here

notebooks/
  00_kickoff.ipynb              # already exists
  01_eda.ipynb                  # EDA
  02_feature_engineering.ipynb  # feature engineering + justification
  03_baseline.ipynb             # baseline model + calibration
  04_model_selection.ipynb      # CV hyperparameter search, model comparison
  05_neural_network.ipynb       # MLP with Keras, interpretability trade-off

src/churn_prediction/
  __init__.py                   # already exists
  config.py                     # already exists — extend with new fields
  features.py                   # NEW: all feature engineering transforms
  pipeline.py                   # NEW: sklearn Pipeline builder (preprocessing + model)
  evaluate.py                   # NEW: metrics, calibration, SHAP utilities
  predict.py                    # NEW: batch inference logic

scripts/
  train_baseline.py             # already exists — keep as reference
  run_training.py               # NEW: CLI — preprocess + train + evaluate + save artifact
  run_scoring.py                # NEW: CLI — load artifact + score new CSV + output predictions

models/
  <model_name>_<date>/
    pipeline.joblib             # full sklearn Pipeline (preprocessing + model)
    metadata.json               # version, training date, features, CV scores, threshold

reports/
  figures/                      # all plots saved here from notebooks
  solution.md                   # NEW: written answers to Section II.3–II.6
```

### 4.2 Notebook Plan

#### `01_eda.ipynb` — Exploratory Data Analysis

**Audience:** Technical + non-technical (markdown narrative throughout)

Sections:
1. Dataset overview — shape, dtypes, missing value heatmap
2. Target distribution — class balance bar chart, imbalance ratio
3. Feature distributions — histograms for all numeric features (log-scale where needed)
4. Outlier analysis — boxplots, IQR flagging
5. Correlation analysis — heatmap (Spearman, more robust to non-normality)
6. Bivariate analysis — feature vs churn distributions (violin plots or KDE)
7. Leakage audit — explicitly flag `live_bets_count_outcome_window` and `user_id`; explain why dates need transformation
8. Key EDA findings summary — written takeaways in a concluding markdown cell

**Key insight to surface:** `days_since_last_bet` is expected to be the dominant predictor (recency is the strongest churn signal universally). Surface this early.

---

#### `02_feature_engineering.ipynb` — Feature Engineering

**Audience:** Technical (with justifications readable by business)

Features to engineer (each with domain rationale cell):

| Feature | Derivation | Rationale |
|---|---|---|
| `payout_ratio` | `total_payout / total_turnover` | Normalizes GGR; high loss rate may drive churn |
| `avg_deposit_amount` | `total_deposit_amount / deposit_count` | Deposit size signals player value tier |
| `bets_per_active_day` | `live_bets_count / days_active_in_observation` | Engagement intensity when active |
| `recency_ratio` | `days_since_last_bet / 90` | Normalized recency; closer to 1 = long dormant |
| `tenure_at_first_bet` | `first_live_bet_date - registration_date` (as int days) | Days from registration to first live bet; slow adopters may churn faster |
| `active_day_gap` | `90 - days_active_in_observation` | Days with no activity |

Drop columns: `user_id`, `registration_date`, `observation_start_date`, `observation_end_date`, `last_live_bet_date`, `first_live_bet_date`, `live_bets_count_outcome_window`

Save to `data/processed/features.csv`.

---

#### `03_baseline.ipynb` — Baseline Model

**Audience:** Technical

Sections:
1. Load processed features
2. Train/validation/test split strategy (60/20/20 stratified) — explain rationale for holding out a test set
3. Logistic Regression baseline via `src/churn_prediction/pipeline.py`
4. Decision Tree baseline (max_depth=5 for interpretability)
5. Full evaluation suite per model: ROC-AUC, PR-AUC, Brier Score, calibration plot, confusion matrix at default threshold
6. Feature coefficients from LogReg as a sanity check against EDA findings

**Note:** This replaces and extends `scripts/train_baseline.py`. The script remains as a standalone CLI artifact; the notebook is the exploratory version.

---

#### `04_model_selection.ipynb` — Model Selection & Hyperparameter Search

**Audience:** Technical

Sections:
1. Preprocessing pipeline definition (`ColumnTransformer` with median imputation + standard scaling)
2. Model candidates and rationale:
   - `LogisticRegression` — linear baseline, fast, interpretable
   - `RandomForestClassifier` — non-linear, handles interactions, robust
   - `GradientBoostingClassifier` or `XGBClassifier` — best practical performance on tabular data, handles missing values natively
   - `SVC(probability=True)` — included for breadth; note scaling sensitivity and compute cost
   - `GaussianNB` — probabilistic baseline; fast, interpretable
3. `StratifiedKFold(n_splits=5)` CV for all models
4. `RandomizedSearchCV` for top 2 candidates (RF + XGB) — time-bounded
5. Comparison table: mean/std CV ROC-AUC, PR-AUC, Brier Score
6. Best model: held-out test set evaluation
7. Calibration — `CalibratedClassifierCV` if needed; reliability diagram
8. Threshold optimization — F-beta analysis (beta=2 if recall > precision is preferred; discuss with business)
9. SHAP analysis — `shap.summary_plot`, `shap.waterfall_plot` for 3 sample players
10. Save best pipeline + metadata to `models/`

**Key architectural note:** The sklearn `Pipeline` object is saved via `joblib`. It includes both preprocessing and the trained model. This is the production artifact.

---

#### `05_neural_network.ipynb` — MLP Classifier (Keras)

**Audience:** Technical

Architecture:
```
Input(n_features) → Dense(128, relu) → BatchNorm → Dropout(0.3)
                  → Dense(64, relu)  → BatchNorm → Dropout(0.3)
                  → Dense(32, relu)
                  → Dense(1, sigmoid)
```

Sections:
1. Preprocessing (same pipeline as notebook 04, fit on train set)
2. Class weights computation (`compute_class_weight`)
3. Model definition and compile (`binary_crossentropy`, `Adam`, metrics: `AUC`)
4. Training with `EarlyStopping(patience=10, restore_best_weights=True)` and `ReduceLROnPlateau`
5. Full evaluation suite (same as notebook 04 for fair comparison)
6. Side-by-side comparison with best traditional model from notebook 04
7. Interpretability trade-off discussion — explain why SHAP is harder with neural nets and what alternatives exist (e.g., LIME, permutation importance)

**Dependency note:** Requires `keras` (via `tensorflow` or standalone `keras` package) added to `pyproject.toml` under a new `[dependency-groups] dl` group to avoid forcing TF install for all users.

---

### 4.3 Source Module Plan (`src/churn_prediction/`)

#### `features.py`
- `DROP_COLUMNS`: list of leaky/identifier columns
- `engineer_features(df) -> pd.DataFrame`: pure function, no sklearn, applies all derivations from notebook 02
- `FEATURE_COLUMNS`: final list of columns for modeling (source of truth, imported by pipeline and scripts)

#### `pipeline.py`
- `build_preprocessor() -> ColumnTransformer`: median imputation + standard scaling on numeric, most-frequent imputation on categorical
- `build_pipeline(model) -> Pipeline`: wraps preprocessor + model
- `NUMERIC_FEATURES`, `CATEGORICAL_FEATURES`: derived from `FEATURE_COLUMNS`

#### `evaluate.py`
- `evaluate_model(model, X, y, threshold=0.5) -> dict`: returns all metrics as a dict
- `plot_calibration(model, X, y, ax)`: reliability diagram
- `plot_precision_recall(model, X, y, ax)`: PR curve
- `plot_roc(model, X, y, ax)`: ROC curve

#### `predict.py`
- `load_artifact(model_dir: Path) -> tuple[Pipeline, dict]`: loads joblib pipeline + metadata JSON
- `score_dataframe(pipeline, df: pd.DataFrame) -> pd.DataFrame`: applies `engineer_features` + `pipeline.predict_proba` + returns df with `churn_probability` and `churn_flag` columns

### 4.4 Script Plan (`scripts/`)

#### `run_training.py`

**Purpose:** Full reproducible training run. Produces a model artifact.

CLI interface:
```
uv run python scripts/run_training.py \
  --data data/processed/features.csv \
  --model xgboost \
  --output-dir models/ \
  --threshold 0.5
```

Steps executed:
1. Load config (`.env` + CLI args)
2. Load processed features CSV
3. Train/val/test split (stratified)
4. Build pipeline via `src/churn_prediction/pipeline.py`
5. Fit on train set
6. Evaluate on val + test, print summary
7. Save `pipeline.joblib` + `metadata.json` to `models/<model>_<YYYYMMDD>/`

**Key property:** Every run produces a versioned, dated artifact directory. Running twice on the same day appends a suffix. Old runs are never overwritten.

#### `run_scoring.py`

**Purpose:** Batch inference. Consumes a new player CSV and produces a scored output.

CLI interface:
```
uv run python scripts/run_scoring.py \
  --data data/raw/new_players.csv \
  --model-dir models/xgboost_20260112/ \
  --output reports/predictions_20260112.csv
```

Steps executed:
1. Load model artifact (pipeline + metadata)
2. Load input CSV
3. Apply `engineer_features` (same logic as training — no skew)
4. Score via `predict_proba`
5. Write output CSV: `user_id`, `churn_probability`, `churn_flag`, `model_version`, `scored_at`

**Key property:** Output is traceable — every scored row carries the model version and scoring timestamp. Business team receives a clean CSV they can import into any CRM.

### 4.5 Section II Written Answers (`reports/solution.md`)

Structure:
1. **On-Prem Architecture (Q3):** Proposed pipeline: Airflow (or cron) → data extract → `run_training.py` → artifact store (versioned directory on NFS/shared storage) → `run_scoring.py` → output CSV → business CRM import. Retraining trigger: scheduled monthly + drift-triggered (score distribution shift > threshold).
2. **GenAI/RAG Integration (Q4):** Two-stage proposal: (a) offline — extract sentiment/intent/topic labels from contact center history using a locally-hosted LLM (e.g., Mistral via Ollama), join derived features to player table as additional signal; (b) advanced — RAG over contact center history to answer "why is player X at risk?" for business users. Evaluate whether LLM complexity is justified by marginal AUC lift (it likely isn't for the classifier; the value is in explanation, not prediction).
3. **Business Alignment (Q5):** Don't defend the model; investigate the discrepancy. Proposed approach: segment the manager's "known cases" into a comparison cohort, check model scores for those players, examine SHAP explanations, and identify whether the gap is due to missing features, a concept shift, or selection bias in the manager's mental model.
4. **Truth Verification (Q6):** Propose a holdout experiment: split the population into model-guided intervention group vs. control (random or business-as-usual). Measure 30-day reactivation rate. If the model-guided group reactivates at higher rates, the model is generating real signal. Secondary: retrospective backtest — score historical players, measure how well churn probability ranked actual outcomes (lift chart, top-decile precision).

---

## 5. Trade-offs

| What this plan optimizes for | What it sacrifices |
|---|---|
| Completeness (all 6 evaluation criteria covered) | Speed — more deliverables than a minimal pass |
| Production-readiness (versioned artifacts, CLI scripts, modular src) | Simplicity — more files than a purely notebook solution |
| Interpretability (SHAP, calibration, threshold analysis) | Raw AUC maximization (interpretable models may not be the highest AUC) |
| On-prem deployability (no cloud dependencies, joblib artifacts) | Scalability (CSV-based pipeline doesn't scale to millions of rows without chunking) |
| MLP over ResNet | Theoretical maximum depth/capacity |

---

## 6. Alternatives Considered

### Alt A: Single Monolithic Notebook
Simpler to submit, but merges EDA, feature engineering, and modeling into one hard-to-read artifact. Doesn't demonstrate software engineering discipline. Rejected.

### Alt B: MLflow for Experiment Tracking
Would add proper experiment tracking (params, metrics, artifacts per run). Significant extra dependency for on-prem. Metadata JSON in `models/` achieves 80% of the value with zero infrastructure overhead. Keep as a future note in `solution.md`.

### Alt C: FastAPI Scoring Endpoint Instead of CLI Script
More "modern" but introduces a server process, port management, and HTTP overhead for what is fundamentally a batch workload. Rejected for this use case; note it as the natural next step if near-real-time scoring is ever required.

### Alt D: PyTorch Instead of Keras for MLP
More flexible, favored in research. Keras is more readable for demonstrating architecture quickly in a notebook. Given the audience is interviewers, not a research team, Keras wins on clarity.

---

## 7. Open Questions

Before the Developer Agent begins implementation, confirm:

1. **Dataset size** — How many rows does `churn_dataset.csv` have? If < 10,000, SVM and MLP are likely to overfit; regularization strategy changes.
2. **Class balance** — What is the actual churn rate? This determines whether class weighting, SMOTE, or threshold shifting is the primary imbalance strategy.
3. **Keras/TF availability** — Should `tensorflow` or standalone `keras` be added to `pyproject.toml`? Confirm preferred package name and whether GPU is available on the target on-prem machine.
4. **XGBoost** — Is `xgboost` or `lightgbm` preferred, or both? Should be added to `pyproject.toml` alongside scikit-learn.
5. **Test set strategy** — The existing `train_baseline.py` uses an 80/20 split with no held-out test set. This plan proposes 60/20/20. Confirm this is acceptable.
6. **`solution.md` format** — Should this be written as a narrative document (for submission alongside the code), or structured as slides/bullet points for a presentation format?

---

## 8. Recommended Implementation Order

Implement in this order to maximize feedback loops and avoid rework:

| Step | Deliverable | Depends On |
|---|---|---|
| 1 | `01_eda.ipynb` | raw CSV |
| 2 | `src/churn_prediction/features.py` | EDA findings |
| 3 | `02_feature_engineering.ipynb` | features.py |
| 4 | `src/churn_prediction/pipeline.py` + `evaluate.py` | features.py |
| 5 | `03_baseline.ipynb` | pipeline.py, evaluate.py |
| 6 | `04_model_selection.ipynb` | pipeline.py, evaluate.py |
| 7 | `src/churn_prediction/predict.py` | best model from step 6 |
| 8 | `scripts/run_training.py` + `run_scoring.py` | all src modules |
| 9 | `05_neural_network.ipynb` | features.py, evaluate.py |
| 10 | `reports/solution.md` | all notebooks (architecture informed by findings) |

**Immediate next action:** Run the EDA notebook. The class balance and feature distribution findings will directly inform class-weight strategy, scaling decisions, and whether any of the open questions above resolve themselves before the modeling phase.
