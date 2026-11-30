# Pipeline Deep Dive

A technical walkthrough of everything this project does — from raw CSV to LSTM predictions and explanations. Each section covers what happens, why, and what comes out.

---

## Table of Contents

1. [Project Goal](#project-goal)
2. [Data: What We Started With](#data-what-we-started-with)
3. [Phase 1 — Data Cleaning](#phase-1--data-cleaning)
4. [Phase 2 — XGBoost Baseline](#phase-2--xgboost-baseline)
5. [Phase 3 — Synthetic Behavioural Sequences](#phase-3--synthetic-behavioural-sequences)
6. [Phase 4 — Feature Engineering for the LSTM](#phase-4--feature-engineering-for-the-lstm)
7. [Phase 5 — LSTM + Attention Model](#phase-5--lstm--attention-model)
8. [Phase 6 — SHAP Explanations](#phase-6--shap-explanations)
9. [Phase 7 — Agents & Interventions](#phase-7--agents--interventions)
10. [File Artefacts Map](#file-artefacts-map)

---

## Project Goal

Standard credit-risk models use static application-time features (income, DTI, credit score). They cannot see *how* a borrower behaves month-to-month after the loan is issued — payment delays, dropping savings, rising discretionary spend — the patterns that precede a default before it formally shows up. This project adds that temporal layer:

- **Predict** pre-delinquency from behavioural trajectories using an LSTM.
- **Explain** each prediction through SHAP feature attributions and fuzzy-logic rules.
- **Recommend** personalised interventions per borrower risk profile.

The static XGBoost model (replicating Monje et al., 2025) is the baseline. The LSTM is the main contribution.

---

## Data: What We Started With

**Source:** Lending Club loan data, 2007–2020 Q3  
**File:** `data/raw/Loan_status_2007-2020Q3.gzip` → converted to `data/raw/lending_club_raw.parquet`  
**Scale:** ~2.9 million loan records, 141 columns  

Lending Club publishes static application-time attributes per loan (grade, DTI, revolving utilisation, employment length, etc.) plus the final loan outcome. It does **not** publish month-by-month transaction records. That gap is what Phase 3 addresses synthetically.

---

## Phase 1 — Data Cleaning

**Script:** `src/data_generation/clean_lending_club.py`  
**Output:** `data/processed/lending_club_clean.parquet`, `reports/cleaning_audit.csv`

This phase replicates the filtering from Monje, Carrasco & Sanchez-Montanes (2025) and reduces 141 raw columns down to a usable feature set.

### What Gets Dropped and Why

The script does two passes over the parquet file without loading it fully into RAM.

**Pass 1 — Schema scan:** Reads column names and counts null values per column across all rows in 200k-row batches.

**Pass 2 — Write filtered output:** Applies all drop decisions and writes the cleaned parquet incrementally.

#### Criterion 1 — Keep only resolved loans

Loans with status `Current`, `In Grace Period`, or `Late (<30 days)` are excluded because their outcome is not yet known. We keep:

| Status | Label |
|---|---|
| Fully Paid | 0 (non-default) |
| Charged Off | 1 (early default) |
| Late (31–120 days) | 1 (early default) |
| Does not meet credit policy: Charged Off | 1 |
| Does not meet credit policy: Fully Paid | 0 |

The result is a dataset of **resolved** loans only. The paper reports 806,161 such loans with a 20.20% default rate. Our implementation comes in slightly below that because we cannot reconstruct "paid but over term" defaults without the leaky `last_pymnt_d` column (documented deviation).

#### Criterion 2 — Drop leaky columns

Leaky = information that only exists after the loan outcome began resolving. Training on these would inflate AUC without any real predictive value.

| Group | Examples | Why leaky |
|---|---|---|
| Repayment activity | `total_pymnt`, `recoveries`, `last_pymnt_d` | Only populated after disbursement and payments begin |
| Post-origination credit | `last_fico_range_high`, `last_credit_pull_d` | Credit bureau data refreshed *after* origination |
| Hardship programme | `hardship_flag`, `hardship_reason`, `deferral_term` | Only populated for loans already in distress |
| Debt settlement | `settlement_status`, `settlement_amount` | By definition post-default |
| Identifiers / free text | `id`, `url`, `desc`, `emp_title` | No predictive value or out of scope |
| Investor funding mechanics | `funded_amnt_inv` | Determined by investor behaviour, not borrower profile |

**47 columns** dropped as leaky.

#### Criterion 3 — Drop sparse columns

Any column with more than 40% missing values is dropped. This threshold is taken directly from the paper.

#### Audit trail

Every column dropped gets a row in `reports/cleaning_audit.csv` with the reason. Nothing is silently removed.

### What Comes Out

- **~806k rows**, one per resolved loan
- **~57 columns** (static features + `early_default` label)
- Zero leaky signals; all features are available at loan origination time
- `early_default` stored as `int8` (0/1)

---

## Phase 2 — XGBoost Baseline

**Script:** `src/models/baseline_xgboost.py`  
**Output:** `src/models/xgb_baseline_pipeline.pkl`, `data/processed/X_test.parquet`, `data/processed/y_test.parquet`, `reports/baseline_results.json`

This reproduces the best model from Monje et al. (2025) as a performance anchor.

### Pre-processing (before sklearn)

Applied in-place before the sklearn pipeline runs:

| Transformation | Columns | Detail |
|---|---|---|
| Ordinal encoding | `grade`, `sub_grade`, `emp_length` | Integer map preserving natural order (A=1…G=7 for grade) |
| Date → numeric | `issue_d`, `earliest_cr_line` | Months since Jan 2007, so the LSTM can use elapsed time |
| Percentage string → float | `int_rate`, `revol_util` | Strip `%`, convert to float64 |
| Term string → numeric | `term` | `' 36 months'` → `36.0` |
| Drop row-index artifacts | `Unnamed: 0` | CSV index column, no predictive value |

### sklearn Pipeline

```
ColumnTransformer
  ├── numeric cols  → MedianImputer
  └── nominal cols  → ConstantImputer('missing') → OneHotEncoder(handle_unknown='ignore')
XGBClassifier
```

### Hyperparameters (from paper Section 4.4)

```python
max_depth        = 6
min_child_weight = 5
gamma            = 10
n_estimators     = 300
learning_rate    = 0.1
subsample        = 0.8
colsample_bytree = 0.8
```

### Split

70% train / 30% test, stratified on `early_default`. The test set is frozen here and reused for all subsequent model comparisons including the LSTM.

### Results

| Model | AUC-ROC | F1 | Precision | Recall |
|---|---|---|---|---|
| XGBoost vanilla | **0.7348** | 0.1893 | 0.5883 | 0.1128 |
| XGBoost + scale_pos_weight | 0.7353 | 0.4506 | 0.3383 | 0.6745 |
| Paper target | 0.731 | — | — | — |

The vanilla model matches the paper's AUC (0.731 → 0.7348). F1 is low because the threshold of 0.5 is conservative on a class-imbalanced dataset (~19% defaults). The `scale_pos_weight` variant shifts the trade-off: much higher recall at the cost of precision.

The vanilla pipeline is serialised as `xgb_baseline_pipeline.pkl` and used in Phase 6 for SHAP.

---

## Phase 3 — Synthetic Behavioural Sequences

**Script:** `src/data_generation/generate_behavioural_sequences.py`  
**Output:** `data/synthetic/behavioural_sequences.parquet`

Lending Club has no transaction data. This phase generates plausible month-by-month trajectories for each borrower using a two-component stress model.

### Why Synthetic?

The goal is to give the LSTM signals that are *genuinely orthogonal* to what XGBoost already sees. If the sequences were simple deterministic functions of static features, the LSTM would learn nothing new. The design explicitly separates:

- **Static stress** — derived from DTI, revolving utilisation, and grade. Correlated with the label but already visible to XGBoost.
- **Shock stress** — a stochastic AR(1) shock process. Independent of static features, so the LSTM can learn something XGBoost cannot.

### The Stress Formula

```
stress[t] = alpha * static_stress + (1 - alpha) * shock_stress[t]
```

- `alpha = 0.6` (default). Controls how much of the trajectory is determined by static features vs. random shocks.
- Setting `alpha = 0` for the ablation run makes sequences purely stochastic — a sanity check that the LSTM is not just re-learning the XGBoost features.

### Static Stress

Computed once per borrower from three features:

```python
static_stress = 0.40 * norm(dti) + 0.35 * norm(revol_util) + 0.25 * norm(grade)
```

Higher DTI, higher revolving utilisation, and lower credit grade all push this toward 1.0.

### Shock Stress (AR(1) process)

Each borrower gets an independent AR(1) noise process with autocorrelation φ = 0.7. For borrowers assigned a shock (Bernoulli draw — 35% probability for defaults, 12% for non-defaults):

1. A shock **onset** month is chosen, weighted toward the middle third of the sequence.
2. Stress **ramps** over 2–3 months to a peak of 0.55–0.90.
3. After the peak, stress stays elevated with small jitter.

This models a real-world financial shock (job loss, medical expense) that gradually deteriorates behaviour before formal default.

**Leakage guard:** The label (`early_default`) is used *only* to set the shock probability. It never directly sets any feature value. This is enforced by design and documented in the code.

### Generated Features (per month)

| Column | Description |
|---|---|
| `month` | Month index 0–23 within the loan term |
| `salary_credit` | Monthly salary credited (derived from `annual_inc / 12`) |
| `salary_delay_days` | Days the salary arrived late (0 = on time) |
| `account_balance` | Current account balance |
| `savings_balance` | Savings account balance |
| `discretionary_spend` | Non-essential spending that month |
| `emi_status` | `on_time` / `delayed` / `missed` |

Sequences range from 2 to 24 months (capped at the loan term). The long-format parquet has one row per `(loan_id, month)`.

---

## Phase 4 — Feature Engineering for the LSTM

**Script:** `src/features/build_features.py`  
**Output:** `data/processed/lstm_sequences.parquet`, `data/processed/sequence_context_features.parquet`, `reports/feature_engineering_report.json`

This phase transforms the raw synthetic sequences into the two inputs the LSTM needs: a padded per-month tensor and a static context vector per borrower.

### Per-Month Features (LSTM input tensor)

The LSTM receives a `(batch, 24, 7)` tensor. The 7 features per timestep are:

| Feature | How it's computed |
|---|---|
| `salary_delay_days_z` | Z-score of `salary_delay_days` using that borrower's own mean and std |
| `discretionary_spend_z` | Z-score of `discretionary_spend` per borrower |
| `account_balance_z` | Z-score of `account_balance` per borrower |
| `savings_balance_z` | Z-score of `savings_balance` per borrower |
| `delta_account_balance` | Month-over-month change in account balance |
| `delta_savings_balance` | Month-over-month change in savings balance |
| `emi_status_enc` | Ordinal: on_time=0, delayed=1, missed=2 |

#### Why per-borrower Z-score?

Income scale varies enormously across borrowers (e.g. $20k/yr vs $200k/yr). Global normalisation would destroy within-borrower dynamics: a $500 drop in savings means very different things for these two borrowers. Z-scoring each borrower against their own history preserves relative changes (e.g. "savings fell 2 standard deviations below your personal average") while making features comparable across borrowers.

**Guarded divide:** If a borrower has zero standard deviation across a feature (all values identical), the normalised value is set to 0.0 rather than NaN.

#### Padding

Sequences shorter than 24 months are post-padded with zeros. `seq_len` stores the actual length. During LSTM training, `pack_padded_sequence` uses `seq_len` to skip padded timesteps — the LSTM never processes them.

**Validation confirms:** 0 NaN values across 1,200,000 rows × 9 columns; every borrower has exactly 24 padded rows (50,000 borrowers × 24 months = 1,200,000 rows).

### Sequence-Level Context Features (static input vector)

A second input to the LSTM fusion layer: 6 summary statistics computed over each borrower's full sequence.

| Feature | Formula | Signal |
|---|---|---|
| `salary_stability_idx` | `std(salary_credit) / mean(salary_credit)` — coefficient of variation | High = unstable income |
| `salary_delay_trend` | Linear regression slope of delay days over time | Positive = delays getting worse |
| `savings_slope` | Linear regression slope of savings balance | Negative = savings depleting |
| `savings_volatility` | `std(savings_balance)` | High = volatile savings |
| `cashflow_compression` | `mean(spend first half) / mean(spend second half)` | >1 = typical pre-distress spending spike |
| `emi_stress_count` | Count of months with `emi_status ∈ {delayed, missed}` | Direct count of payment problems |

Spot-check on high-stress borrowers (≥18 missed/delayed EMIs): `savings_slope` is strongly negative (e.g. −278, −186, −164 $/month), confirming the features encode meaningful pre-delinquency signals.

These features are globally Z-scored before being fed to the LSTM (income scale is already removed because salary is not directly in the context vector).

### Processing Strategy

The script uses chunked streaming over the parquet file (500k rows per batch) to avoid loading 1.2M rows into RAM at once. It processes borrowers in chunks of 50,000 and writes the LSTM parquet incrementally using `pyarrow.ParquetWriter`.

---

## Phase 5 — LSTM + Attention Model

**Script:** `src/models/lstm_model.py`  
**Output:** `src/models/lstm_best.pt`, `reports/lstm_results.json`, `reports/lstm_attention_samples.json`

### Architecture

```
Input sequences  (batch, 24, 7)
      │
   LSTM (2 layers, hidden=64, dropout=0.2, unidirectional)
      │
      ▼  lstm_out: (batch, 24, 64)
 Masked Attention Pooling
   - Linear(64→1) scores each timestep
   - Padded positions masked to -inf before softmax
   - Weighted sum → pooled: (batch, 64)
      │
Context branch  (batch, 6)
   Linear(6→16) → ReLU → ctx_dense: (batch, 16)
      │
      ├────────────────────────────┐
      ▼                            ▼
   concat [pooled, ctx_dense]  →  (batch, 80)
      │
   Linear(80→64) → ReLU → Dropout(0.3) → Linear(64→1) → logit
```

**Why unidirectional?** Causality. At month t, the model should only use information from months 0…t, not future months. A bidirectional LSTM would let future months influence past representations, which is impossible in real deployment.

**Why masked attention?** The LSTM output for padded timesteps is undefined (packing prevents processing them, but the output tensor still has positions). Masking those positions to −∞ before softmax ensures they get zero attention weight.

### Training Details

| Setting | Value |
|---|---|
| Loss | `BCEWithLogitsLoss` (no pos_weight for primary run) |
| Optimiser | Adam, lr=1e-3, weight_decay=1e-5 |
| Scheduler | `ReduceLROnPlateau` (patience=3, factor=0.5, monitor val AUC) |
| Early stopping | Patience=5 on validation AUC |
| Max epochs | 30 |
| Batch size | 1024 |
| Validation split | 10% of training data, stratified |
| Test split | Same 30% frozen split from Phase 2 |

### Attention Sample Collection

After training, the model runs over the test set and saves attention weights for 50 borrowers — a balanced mix of correct/incorrect predictions on defaults/non-defaults. These are stored in `reports/lstm_attention_samples.json` keyed by `loan_id` and joined with SHAP values in Phase 6.

### Comparison Baseline

The XGBoost vanilla AUC of **0.7348** is the bar. The LSTM's access to per-month behavioural trajectories should allow it to exceed this, particularly for borrowers whose static profile looks healthy but whose spending and payment behaviour deteriorates.

---

## Phase 6 — SHAP Explanations

**Script:** `src/explainability/shap_explainer.py`  
**Output:** `reports/shap_summary_static.png`, `reports/shap_summary_behavioural.png`, `reports/shap_local_samples.json`

SHAP (SHapley Additive exPlanations) assigns each feature a contribution value for a specific prediction. It answers: "how much did this borrower's high DTI push their default probability up?"

### Two Models Explained

1. **Static-only XGBoost** (`xgb_baseline_pipeline.pkl`) — which static features matter most globally.
2. **Behavioural XGBoost** (`xgb_behavioural_pipeline.pkl`) — the same model augmented with the 6 context features from Phase 4.

**Global SHAP** produces beeswarm plots showing feature importance and direction across the full test set.

**Local SHAP** runs on the same 50 borrowers whose LSTM attention weights were saved. This lets Phase 7 show a unified explanation: "your LSTM attention was high at month 8 (attention weight), and your savings slope was −186 $/month (SHAP contribution)."

---

## Phase 7 — Agents & Interventions

**Scripts:** `src/agents/`, `src/intervention/`

Three chained agents consume the outputs of Phases 5 and 6:

| Agent | Input | Output |
|---|---|---|
| Agent 1 — Risk Score | Borrower record | Numerical risk score + percentile tier (Very Low → Very High) |
| Agent 2 — Intervention | Risk score + tier | Personalised intervention recommendation |
| Agent 3 — Explain | Risk score + SHAP drivers | Fuzzy-logic rule match or SHAP+fuzzy combined explanation |

**Agent 3 branching logic:**

If the confidence margin (gap between predicted probability and 0.5) is > 0.05, the prediction is confident enough to explain with fuzzy rules alone. If the margin is ≤ 0.05 (borderline case), SHAP feature attributions are added to give the user concrete feature-level drivers.

---

## File Artefacts Map

```
data/raw/
  lending_club_raw.parquet          raw Lending Club data

data/processed/
  lending_club_clean.parquet        Phase 1 output: ~806k loans, ~57 cols
  X_test.parquet                    Phase 2: frozen 30% test features
  y_test.parquet                    Phase 2: frozen 30% test labels
  behavioural_sequences.parquet     Phase 3: long-format synthetic sequences
  lstm_sequences.parquet            Phase 4: padded per-month LSTM features (1.2M rows)
  sequence_context_features.parquet Phase 4: 6 summary features per borrower
  lstm_sequences_dense.npy          Phase 4→5: (N,24,7) float32 array in memory-mapped form
  lstm_loan_id_index.parquet        Phase 4→5: row-index ↔ loan_id mapping

src/models/
  xgb_baseline_pipeline.pkl         Phase 2: fitted sklearn pipeline
  xgb_behavioural_pipeline.pkl      Phase 6: pipeline augmented with context features
  lstm_best.pt                      Phase 5: best LSTM checkpoint (val AUC)

reports/
  cleaning_audit.csv                Phase 1: every dropped column + reason
  baseline_results.json             Phase 2: XGBoost AUC vs paper target
  feature_engineering_report.json   Phase 4: shape checks, NaN counts, spot checks
  lstm_results.json                 Phase 5: LSTM test metrics
  lstm_attention_samples.json       Phase 5: attention weights for 50 test borrowers
  shap_summary_static.png           Phase 6: global SHAP beeswarm (static model)
  shap_summary_behavioural.png      Phase 6: global SHAP beeswarm (behavioural model)
  shap_local_samples.json           Phase 6: per-borrower SHAP values (50 borrowers)
```

---

## Key Design Decisions

**Per-borrower Z-score over global Z-score:** Income differences across borrowers swamp within-borrower dynamics. Z-scoring each borrower against themselves lets the LSTM focus on relative changes (things getting worse for *this* person) rather than absolute values.

**Synthetic sequences with independent shocks:** Lending Club has no transaction data. Pure synthetic generation risks leakage (if sequences are deterministic from static features, the LSTM learns nothing new). The AR(1) shock process is explicitly independent of static features, so the LSTM can find signal XGBoost misses.

**Alpha ablation:** Running with `alpha=0` (pure shock, no static component) lets us verify the LSTM is learning from behavioural dynamics and not just re-discovering static-feature correlations under a different encoding.

**Frozen test split:** XGBoost, LSTM, and SHAP all evaluate on the identical 30% held-out set from Phase 2. Comparisons are apples-to-apples.

**Masked attention + packed sequences:** Padding zeros for short sequences is unavoidable for batch training, but the model must not treat padded months as real data. Pack/unpack handles the LSTM; masking handles the attention layer. Without the mask, the attention softmax would spread weight across meaningless zero-padded positions.
