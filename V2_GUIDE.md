# CPU-first V2 review build

V2 adds controlled synthetic-behaviour experiments, local MLflow tracking, tests,
calibration and explanation checks, a 5,000-borrower dashboard, and a scoring API.
GPU model comparisons and the separate out-of-time performance experiment are deferred.

## Quick start on Windows

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-v2.txt
.\venv\Scripts\python.exe -m streamlit run dashboard/app_v2.py
```

The packaged demo reads only `dashboard/data_v2/`; it needs no raw Lending Club
files, CUDA, or running MLflow server. The original dashboard remains available
at `dashboard/app.py`. Model pickle files must come from this trusted project;
never replace them with arbitrary uploaded files.

Start the optional API in a second terminal:

```powershell
.\venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for `/health`, `/schema` and `/score`.
POST `/score` accepts exactly one of `loan_id` or a complete raw `features` map,
plus optional `counterfactual: true`. Unknown borrowers return 404; malformed
features return 422. CSV input is limited to 100 rows per upload.

Set `$env:BPM_API_URL="http://127.0.0.1:8000"` before starting the dashboard to
exercise the HTTP path. Without it, the dashboard calls the same scorer locally.
With an explicit API URL, connection errors are shown rather than silently hidden.

## Reproduce research results

Use the existing V1 large files from `DATA.md`, especially the cleaned parquet and
`subsample_loan_ids.parquet`. Run from the repository root:

```powershell
.\venv\Scripts\python.exe -m src.v2.audit
.\venv\Scripts\python.exe -m src.v2.experiments --prepare-only
.\venv\Scripts\python.exe -m src.v2.experiments
.\venv\Scripts\python.exe -m src.v2.evaluate
.\venv\Scripts\python.exe -m src.v2.registry backfill
.\venv\Scripts\python.exe -m src.v2.build_demo
.\venv\Scripts\python.exe -m pytest -q
```

The Makefile provides equivalent `data`, `features`, `train`, `evaluate`, `demo`,
`test`, `dashboard`, `api`, and `mlflow-ui` targets. Windows users need not install
Make: the Python commands above are the supported equivalent.

Configuration lives in `configs/lending_club.yaml`. Completed runs are resumed
only when their protocol fingerprint matches. All context variants reuse the
same borrower IDs and per-borrower random seeds. Temporary sequences are generated
in bounded chunks; only context summaries are retained, avoiding repeated large
sequence files. The demo separately retains monthly sequences for its 5,000 rows.

The existing train/test membership is preserved. Twenty percent of the existing
training cohort is reserved for validation. The fitting cohort determines scaling,
imputation, encoding, and tier references. Validation selects F1 thresholds and
fits isotonic calibration. The held-out test set evaluates them. V2's training
size and generator differ from V1, so comparisons must stay within each protocol.

V2 corrects two generator implementation issues without changing V1 defaults:
static-stress min/max scaling is fitted on training data rather than each chunk,
and grade/percentage strings are parsed explicitly. These are disclosed protocol
changes, not an unexplained reuse of V1 scores.

## Tracking and registry

```powershell
.\venv\Scripts\python.exe -m mlflow server --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000
```

The local registry uses SQLite and absolute artifact paths under `mlruns/`.
V1 backfill records original report hashes and model availability. A missing LSTM
checkpoint is a historical metrics-only run, never a fabricated registered model.

```powershell
.\venv\Scripts\python.exe -m src.v2.registry promote --name behavioural_xgb_v2 --version 1 --margin 0.001
```

Promotion compares validation AUC only, requires matching protocol fingerprints,
and sets the `champion` alias. An initial champion has no incumbent comparison.
Historical test-only runs cannot be promoted by this command. The dashboard serves
its verified local bundle by default. `BPM_USE_REGISTRY=1` opts into the registry
only when the champion carries the matching bundle model hash; otherwise it fails
closed so scores cannot be mixed with another model's percentile reference.

The current MLflow workflow uses aliases and a database-backed registry:
[backend stores](https://mlflow.org/docs/latest/tracking/backend-stores/),
[registry workflow](https://mlflow.org/docs/latest/ml/model-registry/workflow/).

## Docker

```powershell
docker compose up --build -d
docker compose ps
```

Dashboard: `http://localhost:8501`; API docs: `http://localhost:8000/docs`;
MLflow: `http://localhost:5000`. All host ports bind to loopback. The container runs
as a non-root user. Only compact demo artifacts enter the image; raw data and
training checkpoints are excluded. Docker MLflow uses a named volume and starts
as a separate empty registry: it does not pretend to contain the Windows registry's
absolute artifact paths. The dashboard includes the verified local registry snapshot.

## Review narrative and limitations

1. Show static versus behavioural metrics, then the null control and sensitivity curve.
2. State that the synthetic generator uses labels only to choose shock probability;
   this makes the study conditional on its simulation assumptions.
3. Search a borrower, inspect monthly trajectories and SHAP, then walk through the
   four deterministic agent stages and a bounded model what-if.
4. Show experiment tracking, tests, calibration and drift evidence.
5. Explain that temporal/GPU comparisons and a proper out-of-time test come next.

Counterfactuals minimize normalized change only within a finite deterministic grid.
They modify synthetic summary features; joint feasibility and causal benefits are
not established. No measured benefit to real borrowers or real lenders is claimed.
The demo shows uncalibrated scores explicitly; calibration is reported separately.
SHAP faithfulness uses training-median replacement, which can create off-manifold
inputs. The V2 tree surrogate is distinct from V1's fuzzy surrogate.

Drift compares older fitting borrowers with 2016 borrowers descriptively. Because
the fixed-split model sees multiple years during training, this is not an
out-of-time performance test. PSI above 0.2 is a review flag, not proof of failure.
In a real deployment, monthly batch scoring, data quality checks, human review,
versioned audit logs, validated retraining triggers, and deployment-specific
retraining would be required. None is presented as an operational bank system.

The V1 tag points to the original committed state. Pre-existing uncommitted
`.gitignore` and baseline-result files were preserved under
`reports/v2/v1_working_snapshot/`; the tag alone does not include those edits.

If dependency installation interrupts tracking, run the experiments with
`--offline` to save models and evidence locally. After installing MLflow, use
`python -m src.v2.registry import-cpu` to import those runs, then rebuild the demo
to refresh its registry snapshot.
