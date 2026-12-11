# V2 final-review evidence

All numbers below are generated from `reports/v2/` artifacts. V1 historical
metrics remain separate in `RESULTS_SOURCE_OF_TRUTH.json` and `metric_mismatches.csv`.

## Main comparison

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Validation-selected threshold |
|---|---:|---:|---:|---:|---:|---:|
| Static XGBoost | 0.7242 | 0.4004 | 0.3515 | 0.5928 | 0.4413 | 0.2282 |
| Behavioural XGBoost | 0.7595 | 0.4734 | 0.4031 | 0.5849 | 0.4773 | 0.2417 |

Fitting / validation / test sizes: 112,000 / 28,000 / 60,000.
Main AUC lift: +0.0353.
Sources: `static.json`, `behavioural.json`.

## Controlled simulation result

Null-control AUC lift: -0.0006. Paired-bootstrap 95% interval:
[-0.0015, +0.0004].
Tested gaps with lift below +0.01: [0.0, 0.03, 0.06].
Tested gaps with lift at least +0.01: [0.11, 0.17, 0.23].
No crossing between tested gaps is inferred. No zero-lift result was forced.
Sources: `null_control.json`, `sensitivity.csv`.

## Calibration

Held-out Brier score before: 0.13552; after validation-fitted
isotonic calibration: 0.13561. Lower is better.
The demo labels its uncalibrated scores explicitly. Source: `calibration.json`.

## What to demonstrate

1. Results and controlled sensitivity: explain that synthetic shock probabilities
   condition the measured improvement.
2. Borrower Explorer: search the 5,000 held-out sample, filter by tier/action/rule,
   and inspect synthetic trajectories and model drivers.
3. Agent Workflow: four deterministic stages with stable rule IDs.
4. What-if: bounded changes to summary features and a recomputed score, explicitly
   a model scenario rather than evidence of causal benefit.
5. Experiments and MLOps: ablations, calibration, faithfulness, registry versions,
   and descriptive drift. Show the verification report alongside the live demo.

## Scope and limitations

This is a research demo using synthetic behavioural data and rule-based agents.
The generator uses the outcome only to select shock probability; it is not a
real transaction dataset or a prospective banking validation. V2 also corrects
chunk-dependent scaling and string parsing, so V1 and V2 are separate protocols.
Median-replacement faithfulness checks can create off-manifold inputs. The V2
regression-tree surrogate is distinct from V1's fuzzy surrogate.

GPU temporal-model comparisons and a separately trained out-of-time evaluation
remain deferred. Descriptive drift does not substitute for that evaluation.
Public deployment remains optional. No real-world lending impact is claimed.
