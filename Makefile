PYTHON ?= python
.PHONY: data features train evaluate test dashboard api mlflow-ui demo
data:
	$(PYTHON) -m src.v2.audit
features:
	$(PYTHON) -m src.v2.experiments --prepare-only
train:
	$(PYTHON) -m src.v2.experiments
evaluate:
	$(PYTHON) -m src.v2.evaluate
test:
	$(PYTHON) -m pytest -q
demo:
	$(PYTHON) -m src.v2.build_demo
dashboard:
	$(PYTHON) -m streamlit run dashboard/app_v2.py
api:
	$(PYTHON) -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
mlflow-ui:
	$(PYTHON) -m mlflow server --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000
