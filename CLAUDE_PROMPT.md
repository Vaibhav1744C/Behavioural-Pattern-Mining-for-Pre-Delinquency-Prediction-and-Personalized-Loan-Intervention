# Context Dump for Claude — What We've Built and What We Need Next

Paste this entire file as your first message to Claude. It gives full project context so Claude can help without needing to ask clarifying questions.

---

## What This Project Is

A research project (VIT, Group 4, CSE-AI, AY 2026-27) that extends a published paper:

> Monje, Carrasco & Sanchez-Montanes (2025). *Machine Learning XAI for Early Loan Default Prediction*. Computational Economics, 67, 4033–4062.

The base paper built a **static** XGBoost + fuzzy-surrogate model on Lending Club data (AUC 0.731). We extend it in three directions the paper does not attempt:

1. **Temporal modelling** — LSTM on 24-month per-borrower behavioural sequences
2. **Richer explainability** — SHAP + fuzzy surrogate + LSTM attention weights combined
3. **Intervention recommendations** — personalised actions driven by the explanation

The dataset is Lending Club 2007–2020 Q3 (Kaggle), 2.9M loans, 141 columns.

---

## Tech Stack

- Python 3.11
- PyTorch (LSTM)
- XGBoost + scikit-learn (tree models)
- SHAP (explainability)
- Pandas + PyArrow (data processing)
- Streamlit (dashboard — already running)
- Plotly (dashboard charts)

---

## What We Have Built — Phase by Phase

### Phase 1 — Data Cleaning ✅ DONE

Script: `src/data_generation/clean_lending_club.py`

Raw CSV (2.9M rows, 141 cols) → `data/processed/lending_club_clean.parquet` (1,879,234 rows × 71 cols).

Three drop criteria (replicating the paper):
1. Keep only **resolved** loans (Fully Paid / Charged Off / Late 31-120 days). Current and In Grace Period dropped — outcome unknown.
2. Drop **leaky** columns — 6 categories: repayment activity, post-origination credit data, hardship programme fields, debt settlement fields, identifiers/free text, investor funding mechanics (~47 columns total).
3. Drop **sparse** columns — >40% missing values (~25 more columns).

Target: `early_default = 1` for Charged Off / Late 31-120 days, `0` for Fully Paid.

Result: **20.19% default rate** (paper reports 20.20% — confirmed correct). Full audit log in `reports/cleaning_audit.csv` — every dropped column with reason.

---

### Phase 2 — Static XGBoost Baseline ✅ DONE

Script: `src/models/baseline_xgboost.py`

Faithful reproduction of the base paper's model. Key decisions:
- 70/30 train/test split, stratified (paper Section 4.4)
- Ordinal encoding for `grade`, `sub_grade`, `emp_length` (preserves natural order)
- One-hot for nominal cols (`home_ownership`, `purpose`, etc.)
- Date cols → months since Jan 2007 (numeric, not one-hot)
- Paper hyperparameters: `max_depth=6, min_child_weight=5, gamma=10, n_estimators=300`
- No imbalance correction (paper shows vanilla beats SMOTE)

**Result: AUC 0.7348** (paper target: 0.731 ✅)

Saved artefacts:
- `src/models/xgb_baseline_pipeline.pkl` — full fitted sklearn Pipeline
- `data/processed/X_test.parquet` + `y_test.parquet` — the **frozen 30% test set**, reused for all subsequent model comparisons
- `reports/baseline_results.json`

---

### Phase 3 — Synthetic Behavioural Sequences ✅ DONE

Script: `src/data_generation/generate_behavioural_sequences.py`

Lending Club has no transaction-level data. We generate synthetic monthly trajectories using a two-component stress model:

```
stress[t] = alpha × static_stress + (1 - alpha) × shock_stress[t]
```

**Static stress** = `0.40 × norm(dti) + 0.35 × norm(revol_util) + 0.25 × norm(grade)` — borrower-level constant, in [0,1]. Already visible to XGBoost.

**Shock stress** = independent AR(1) stochastic process. If a shock is drawn (35% probability for defaulters, 12% for non-defaulters), stress ramps over 2-3 months then holds elevated. The shock is **independent of static features** — the temporal model has genuine new signal to learn.

**Leakage guard:** `early_default` label is used ONLY to set shock probability. Never used to compute any feature value directly.

`alpha = 0.6` (default). Ablation run with `alpha = 0` (pure shock, zero static component) tests whether the LSTM is learning real sequence patterns vs re-discovering static correlations.

Seven signals per (borrower, month): `salary_credit`, `salary_delay_days`, `account_balance`, `savings_balance`, `discretionary_spend`, `emi_status` (on_time/delayed/missed), `stress_level`.

Output: `data/synthetic/behavioural_sequences.parquet` — **45M rows** (1.87M borrowers × up to 24 months).

---

### Phase 4 — Feature Engineering ✅ DONE

Script: `src/features/build_features.py`

Transforms 45M-row sequences into two inputs the LSTM needs.

**Output 1 — `data/processed/lstm_sequences.parquet`**  
Per-month features, post-padded to 24 months per borrower (1.87M × 24 = 45M rows × 9 cols):

| Feature | How |
|---|---|
| `salary_delay_days_z` | Per-borrower z-score (own mean/std — income scale varies hugely across borrowers, global z-score would destroy relative dynamics) |
| `discretionary_spend_z` | Per-borrower z-score |
| `account_balance_z` | Per-borrower z-score |
| `savings_balance_z` | Per-borrower z-score |
| `delta_account_balance` | Month-over-month change |
| `delta_savings_balance` | Month-over-month change |
| `emi_status_enc` | on_time=0, delayed=1, missed=2 |

Padding: sequences shorter than 24 months are post-padded with zeros. `seq_len` stores actual length. LSTM uses `pack_padded_sequence` to skip padded timesteps.

**Output 2 — `data/processed/sequence_context_features.parquet`**  
One row per borrower (1.87M × 8), summary statistics fed as static context to the LSTM fusion layer:

| Feature | Formula |
|---|---|
| `salary_stability_idx` | `std(salary) / mean(salary)` — coefficient of variation |
| `salary_delay_trend` | Linear regression slope of delay days |
| `savings_slope` | Linear regression slope of savings balance |
| `savings_volatility` | `std(savings_balance)` |
| `cashflow_compression` | `mean(spend first half) / mean(spend second half)` — >1 = pre-distress spending spike |
| `emi_stress_count` | Count of months with delayed or missed EMI |
| `seq_len` | Actual sequence length (2–24) |

Validation: 0 NaNs across all 1.2M rows, every borrower exactly 24 padded rows.

---

### Phase 2.5 — XGBoost Static + Behavioural ✅ DONE

Script: `src/models/xgboost_behavioural.py`

Added the 7 context features to the static XGBoost (71 static + 7 behavioural = 78 features total). Same hyperparameters, same 70/30 split.

**Result: AUC 0.7686** (+0.034 over static-only baseline)

This is the first evidence the behavioural signal genuinely helps. It also sets the XGBoost bar the LSTM needs to beat.

---

### Phase 5 — LSTM Temporal Model ✅ DONE (subsample run)

Script: `src/models/lstm_model.py`

Architecture:
- Input: `(batch, 24, 7)` per-month features + `(batch, 6)` context features
- 2-layer unidirectional LSTM, hidden=64, dropout=0.2
- Masked attention pooling (padded positions → -inf before softmax)
- Context branch: `Linear(6→16) → ReLU`
- Fusion: `concat(64+16=80) → Linear(80→64) → ReLU → Dropout(0.3) → Linear(64→1) → logit`
- Loss: `BCEWithLogitsLoss`
- Adam lr=1e-3, ReduceLROnPlateau, early stop patience=5, max 30 epochs

Why unidirectional: causality — at month t, model must only see months 0…t, not future months.  
Why masked attention: padded zero positions must not influence the pooled representation.

**Subsample result (200k borrowers):** LSTM AUC on subsample test set is in `reports/lstm_results_subsample.json`.  
**Full-run result:** `reports/lstm_results.json` — LSTM AUC ~0.635 (trained on CPU, underperformed vs behavioural XGBoost 0.7686).

The LSTM underperforming is a valid finding — it means hand-engineered behavioural features (Phase 4) capture the synthetic signal more efficiently than raw sequences at this scale. The attention weights are still useful for the explanation layer.

Checkpoint: `src/models/lstm_best.pt`  
Attention samples (50 test borrowers, all 24 attention weights): `reports/lstm_attention_samples.json`

---

### Phase 6 — Explainability ✅ DONE

Scripts: `src/explainability/shap_explainer.py`, `src/explainability/fuzzy_surrogate.py`, `src/explainability/unified_explanation.py`

Three-layer explanation:

1. **SHAP** — `shap.TreeExplainer` on both XGBoost models. Global beeswarm plots + local per-borrower top-3 SHAP values for 50 test borrowers keyed by `loan_id`.
2. **Fuzzy surrogate** — Replicates the base paper's algorithm. Shallow decision tree trained on model predictions → fuzzy IF/THEN rules with 2-tuple linguistic labels (Very Low / Low / Medium / High / Very High + offset).
3. **Unified engine** — Joins SHAP values, fuzzy rule, and LSTM attention weights per borrower into one JSON object: risk label, top drivers, attention-focused months, and plain-language narrative.

---

### Phase 7 — Agents + Intervention + Dashboard ✅ DONE

Scripts: `src/agents/`, `src/intervention/`, `dashboard/app.py`

Four chained rule-based agents:
- **Agent 1** — Behaviour scan: reads borrower record, computes behavioural risk signal
- **Agent 2** — Risk assessment: assigns numeric score + percentile tier (Very Low → Very High)
- **Agent 3** — Explanation: branches on confidence margin (>0.05 → fuzzy only; ≤0.05 → SHAP + fuzzy combined)
- **Agent 4** — Intervention: maps tier + top drivers → personalised recommended action (EMI restructure, relationship manager alert, etc.)

Dashboard: Streamlit app (`dashboard/app.py`) with 5 pages:
- **Results** — model comparison bar chart, live confusion matrix with adjustable threshold, sensitivity analysis
- **Borrower Explorer** — select any loan ID, see risk gauge, 24-month trajectory charts, SHAP bar chart, narrative
- **Agent Workflow** — step-through the 4-agent pipeline for a selected borrower
- **Portfolio** — tier distribution donut, observed default rate by tier, intervention queue (top 50 by risk score)
- **Methodology & Limitations** — pipeline diagram, dataset facts, 4 documented limitations

Dashboard data fixtures are committed to the repo under `dashboard/data/` (subsample profile, 60k test borrowers). A fresh clone can run the dashboard immediately without the large data files.

---

## Current Metrics Summary

| Model | AUC-ROC | PR-AUC | Notes |
|---|---|---|---|
| Static XGBoost (base paper replication) | 0.7348 | — | Paper target: 0.731 ✅ |
| Static + Behavioural XGBoost | 0.7686 | — | +0.034 lift from behavioural features |
| LSTM (full run, CPU) | ~0.635 | — | Underperformed; attention weights still used for explainability |
| LSTM (subsample) | see `lstm_results_subsample.json` | — | |

---

## Repo Structure

```
src/
  data_generation/
    load_raw.py                        Phase 1 — CSV → parquet
    clean_lending_club.py              Phase 1 — cleaning
    generate_behavioural_sequences.py  Phase 3 — sequence generation
  features/
    build_features.py                  Phase 4 — LSTM feature engineering
  models/
    baseline_xgboost.py               Phase 2 — static XGBoost
    xgboost_behavioural.py            Phase 2.5 — static + behavioural XGBoost
    prepare_lstm_data.py              Phase 5 — build dense .npy arrays
    lstm_model.py                     Phase 5 — LSTM training
    full_metrics.py                   Phase 5 — compute all metrics
  explainability/
    shap_explainer.py                 Phase 6 — SHAP
    fuzzy_surrogate.py                Phase 6 — fuzzy surrogate
    unified_explanation.py            Phase 6 — unified explanation engine
  agents/
    agent1_scan.py                    Phase 7 — behaviour scan
    agent2_risk.py                    Phase 7 — risk assessment
    agent3_explain.py                 Phase 7 — explanation branch
    agent4_intervene.py               Phase 7 — intervention
    orchestrator.py                   Phase 7 — chain all 4 agents
    common.py                         shared utilities

dashboard/
  app.py                              Streamlit app (5 pages)
  theme.py                            colour palette + CSS
  build_dashboard_data.py             build fixture files for subsample/full profile
  build_full_dashboard_data.py        full-run fixture builder
  data/                               committed fixture files (subsample, 60k test)
    test_predictions.parquet
    sample_borrowers.parquet
    sample_sequences.parquet
    model_metrics.json
    sensitivity.json
    reference.json

data/
  raw/           lending_club_raw.parquet (not in git — too large)
  processed/     lending_club_clean.parquet, X_test.parquet, y_test.parquet,
                 lstm_sequences.parquet, sequence_context_features.parquet, etc.
  synthetic/     behavioural_sequences.parquet (not in git — too large)

reports/
  cleaning_audit.csv
  baseline_results.json
  feature_engineering_report.json
  lstm_results.json
  lstm_attention_samples.json
  shap_local_samples.json
  generator_manifest.json
```

---

## Known Issues and Limitations (documented in dashboard)

1. **Behavioural data is synthetic.** The +0.034 AUC lift depends on the assumed shock-probability gap (35% vs 12%). At a gap of 0.11 the lift drops below +0.01. Results are scenario-dependent.
2. **LSTM underperformed.** Full-run LSTM AUC ~0.635 is below the behavioural XGBoost (0.7686). This is because hand-engineered summary features capture the synthetic signal more efficiently than raw sequences at this scale. Attention weights are still used for the explanation layer.
3. **`issue_d` (loan vintage) is in the model.** Inherited from the base-paper reproduction. It is hidden from the driver display panel but still influences predictions.
4. **Surrogate fidelity varies.** The fuzzy surrogate approximates a decision tree fit on model outputs. R² varies by run; the base paper reports 0.806–0.808.

---

## What We Want Help With

**[FILL THIS IN BEFORE SENDING TO CLAUDE — examples below]**

Option A — Fix a bug:
> "The dashboard's Borrower Explorer page crashes when a loan ID with no sequence data is selected. Here is the traceback: [paste traceback]. The relevant code is in `dashboard/app.py` around the `draw_borrower_explorer` function."

Option B — Add a feature:
> "We want to add a new page to the dashboard called 'Model Comparison' that shows the ROC curve and PR curve side by side for the static XGBoost, behavioural XGBoost, and LSTM models. The curve data is in `dashboard/data/model_metrics.json`. Use Plotly and follow the existing style in `dashboard/theme.py`."

Option C — Improve a script:
> "The `src/models/lstm_model.py` training is slow on CPU. We want to add gradient checkpointing and mixed precision (torch.cuda.amp) to speed it up. The model class is `LSTMPredictor`."

Option D — Write a paper section:
> "Write the Methods section for our paper covering Phase 3 (synthetic sequence generation) and Phase 4 (feature engineering). Keep it to 600 words, follow IEEE format, and cite the base paper as [1]."

Option E — Debug a data issue:
> "After running `build_features.py --subsample`, the output `sequence_context_features_subsample.parquet` has NaN values in the `savings_slope` column for about 300 borrowers. The script should guard against this. Here is the relevant function: [paste `build_context_features`]."

---

## Files to Attach to Claude (most relevant)

Depending on what you need help with, attach one or more of these:

- `dashboard/app.py` — full Streamlit app
- `dashboard/theme.py` — colour palette and CSS
- `src/models/lstm_model.py` — LSTM architecture and training loop
- `src/features/build_features.py` — feature engineering
- `src/agents/orchestrator.py` — agent pipeline
- `src/explainability/shap_explainer.py` — SHAP explanations
- `reports/baseline_results.json` — XGBoost metrics
- `reports/feature_engineering_report.json` — feature validation numbers
- `dashboard/data/model_metrics.json` — all model metrics used by the dashboard
