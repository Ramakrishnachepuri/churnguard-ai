PYTHON ?= python
.DEFAULT_GOAL := help

help: ## Show targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

install: ## Install package with dev + dashboard extras
	$(PYTHON) -m pip install -e ".[dev,dashboard]"

data: ## Generate synthetic data, build DuckDB layers, run data quality checks
	$(PYTHON) -m churnguard.cli data

train: ## Train + calibrate + evaluate the model, score the latest snapshot
	$(PYTHON) -m churnguard.cli train

demo: ## End-to-end: data, train, then print top at-risk customers with playbooks
	$(PYTHON) -m churnguard.cli demo --rebuild --top 5

serve: ## Run the FastAPI service on :8000
	$(PYTHON) -m uvicorn churnguard.api:app --host 0.0.0.0 --port 8000

dashboard: ## Run the Streamlit dashboard on :8501
	$(PYTHON) -m streamlit run app/dashboard.py

test: ## Run the test suite
	$(PYTHON) -m pytest

lint: ## Ruff lint + format check
	ruff check . && ruff format --check .

format: ## Auto-format
	ruff check --fix . && ruff format .

docker: ## Build and run API + dashboard with docker compose
	docker compose up --build

clean: ## Remove generated data and artifacts
	rm -rf data artifacts/model.joblib artifacts/scores.parquet

.PHONY: help install data train demo serve dashboard test lint format docker clean
