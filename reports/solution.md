# Section II — Conceptual and Business Answers

This document answers questions 3-6 from the task brief in the context of the implemented churn project.

Current modeling context used for these answers: our cross-validated baseline is around ROC-AUC 0.84 and PR-AUC 0.50, with recency and engagement signals (especially days since last live bet and betting activity intensity) carrying most of the predictive power.

## 3. On-Prem Architecture and Retraining Strategy

For this problem, the production setup should be a two-pipeline design: one pipeline for training and one for recurring scoring. They share feature logic and model artifact format, but they run on different cadences and have different operational guarantees.

Training pipeline (monthly + event-triggered):
- Read latest approved historical data snapshot from on-prem storage.
- Apply the same feature engineering contract used in development.
- Train and evaluate via stratified cross-validation with fixed metrics (PR-AUC primary, ROC-AUC and Brier as supporting metrics).
- Persist versioned artifact in models storage (pipeline object plus metadata such as training date, metrics, threshold, and feature contract version).
- Register the new model as candidate or active model based on acceptance criteria.

Scoring pipeline (weekly batch):
- Read latest player snapshot.
- Load active model artifact.
- Produce churn probability and campaign flag for each player.
- Export ranked list and thresholded list for retention operations.
- Store scoring outputs and run-level metadata for auditability.

Scheduling and orchestration:
- Preferred: Apache Airflow (clear DAGs, retries, observability, and lineage).
- Acceptable fallback for smaller setup: cron + shell wrappers + centralized logs.

Retraining policy:
- Time-based trigger: monthly retraining is the floor, aligned with the 30-day churn definition and seasonality in betting behavior.
- Drift trigger: retrain sooner if feature drift crosses threshold (for example PSI > 0.2 on top predictors such as days since last bet and live bets count).

Monitoring:
- Data quality checks at ingest (null spikes, schema drift, impossible ranges).
- Score distribution monitoring week-over-week (sharp mean probability shifts are often pipeline issues before they are true business shocks).
- Delayed outcome monitoring (calibration and precision on matured cohorts once 30-day outcomes are available).

This design is fully on-prem and does not require cloud services. It is also compatible with gradual upgrades (for example moving from folder-based artifact registry to MLflow later).

## 4. Using Contact Center Text Data (AI / RAG)

The text-data opportunity should be split into two use cases because they generate different value.

Use case A: enrich churn features

Text interactions can be transformed into structured player-level signals and joined with behavioral features:
- Contact frequency in last 30/60/90 days.
- Complaint category proportions (payments, bonus disputes, technical issues, other).
- Escalation indicator and unresolved-issue indicator.
- Sentiment trend (improving vs deteriorating over recent conversations).

Technical flow:
- Ingest and clean conversation logs.
- Pseudonymize PII and map to player_id.
- Build a lightweight NLP labeling layer (topic/sentiment/escalation).
- Aggregate to player-level features by time window.
- Retrain and compare against current model via the same CV protocol.

Important expectation setting: because the current behavioral model is already strong, text will likely provide incremental lift rather than a dramatic jump in ROC-AUC. The bigger benefit is often better explanation of why a player is risky.

Use case B: RAG-based explanation for business users

RAG is best used for explainability at decision time, not as the core predictor:
- Offline: embed contact-center documents and index in an on-prem vector store (for example FAISS), keyed by player_id and date.
- Query-time: retrieve the most relevant conversation snippets for the selected player.
- Combine retrieved snippets with model explanation signals (for example top feature contributions from the scoring pipeline).
- Use a locally hosted LLM (for example via Ollama) to generate a concise explanation for agents/managers.

Governance requirements for this flow:
- PII anonymization before indexing.
- Access controls and role-based permissions.
- Retention/deletion policy aligned with legal and compliance requirements.
- Full prompt/response logging for audit where policy allows.

## 5. Business Alignment When Manager Disagrees with Model Output

If a manager challenges the model in a meeting, the right response is collaborative and evidence-first, not defensive.

Step 1: align in the meeting

The immediate response should invite concrete examples: please provide 5-10 players you believe are misclassified so we can review them together. This shifts the discussion from opinions to testable cases.

Step 2: run a focused diagnostic session

For each disputed player, prepare:
- Model score and decision threshold status.
- Key behavioral features used for scoring.
- Local explanation view (top contributors to the score).
- Historical outcomes when available.

Step 3: classify the disagreement root cause

Most conflicts fall into one of four buckets:
- Data blind spot: the manager uses information not present in the model features.
- Segment mismatch: business intuition is based on a specific segment (for example VIP), while the model is global.
- Concept drift: current behavior changed since training period.
- Human intuition error: the model pattern matches historical churn behavior better than anecdotal expectations.

Step 4: agree on action

Actions are then explicit: add missing data source, build segment-specific policy/model, trigger retraining, or adjust threshold/intervention strategy.

This process preserves trust because disagreement is treated as signal for system improvement, not as a personal contest.

## 6. Verifying Truth with Data (Manager vs Model)

The verification should separate two questions: model accuracy and business usefulness.

Part A: retrospective accuracy checks (fastest)

Score historical cohorts whose 30-day outcomes are already known, then evaluate:
- Precision/recall at operating threshold.
- Lift in top-decile or top-k ranked players.
- Calibration (do predicted probabilities match observed churn rates).

This tells us whether the model ranking and probabilities are statistically correct.

Part B: prospective usefulness experiment (gold standard)

Run a randomized controlled test on upcoming high-risk players:
- Treatment group receives retention intervention.
- Control group follows business-as-usual.
- Primary endpoint: 30-day reactivation / non-churn uplift.

Randomization must be at player level to avoid contamination. If treatment outperforms control, the model is operationally useful. If not, either targeting is weak or intervention content is weak, and those must be diagnosed separately.

Part C: manager-specific cohort check

For the exact players named by the manager, track realized outcomes after the full window closes. This gives a direct factual answer on whether that specific concern was valid and helps identify recurring failure patterns.

## Final Note

The proposed approach keeps the system practical for an on-prem organization: robust batch ML operations, measurable retraining rules, controlled use of GenAI/RAG for explanation, and a decision process anchored in experiments rather than subjective debate.