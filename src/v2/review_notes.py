"""Generate review text from actual result artifacts, never from target numbers."""
import json

import pandas as pd

from .common import ROOT


def main():
    out = ROOT/'reports/v2'
    read = lambda name: json.loads((out/name).read_text())
    static, behaviour = read('static.json'), read('behavioural.json')
    null, calibration = read('null_control.json'), read('calibration.json')
    sensitivity = pd.read_csv(out/'sensitivity.csv')
    weak = sensitivity.loc[sensitivity.lift < .01,'gap'].tolist()
    strong = sensitivity.loc[sensitivity.lift >= .01,'gap'].tolist()
    text = f'''# V2 final-review evidence

All numbers below are generated from `reports/v2/` artifacts. V1 historical
metrics remain separate in `RESULTS_SOURCE_OF_TRUTH.json` and `metric_mismatches.csv`.

## Main comparison

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Validation-selected threshold |
|---|---:|---:|---:|---:|---:|---:|
| Static XGBoost | {static['roc_auc']:.4f} | {static['pr_auc']:.4f} | {static['precision']:.4f} | {static['recall']:.4f} | {static['f1']:.4f} | {static['threshold']:.4f} |
| Behavioural XGBoost | {behaviour['roc_auc']:.4f} | {behaviour['pr_auc']:.4f} | {behaviour['precision']:.4f} | {behaviour['recall']:.4f} | {behaviour['f1']:.4f} | {behaviour['threshold']:.4f} |

Fitting / validation / test sizes: {static['fit_rows']:,} / {static['validation_rows']:,} / {static['test_rows']:,}.
Main AUC lift: {behaviour['roc_auc']-static['roc_auc']:+.4f}.
Sources: `static.json`, `behavioural.json`.

## Controlled simulation result

Null-control AUC lift: {null['lift']:+.4f}. Paired-bootstrap 95% interval:
[{null['paired_bootstrap_95_ci'][0]:+.4f}, {null['paired_bootstrap_95_ci'][1]:+.4f}].
Tested gaps with lift below +0.01: {weak}.
Tested gaps with lift at least +0.01: {strong}.
No crossing between tested gaps is inferred. No zero-lift result was forced.
Sources: `null_control.json`, `sensitivity.csv`.

## Calibration

Held-out Brier score before: {calibration['before']['brier']:.5f}; after validation-fitted
isotonic calibration: {calibration['after']['brier']:.5f}. Lower is better.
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
'''
    (ROOT/'PRESENTATION_GUIDE_V2.md').write_text(text,encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
