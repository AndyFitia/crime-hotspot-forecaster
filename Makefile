.PHONY: help setup setup-ml setup-eda lab strip-notebooks lint format typecheck test test-cov run-api run-frontend docker-build docker-up clean

UV ?= uv

help:
	@echo "Crime Hotspot Forecaster - Developer Commands"
	@echo "  make setup            Install core + dev Python dependencies (fast)"
	@echo "  make setup-ml         Install core + ML (MLflow, SHAP, Evidently, XGBoost, DVC) + dev deps"
	@echo "  make setup-eda        Install core + ML + EDA (JupyterLab, Seaborn, Plotly) + dev deps"
	@echo "  make lab              Launch JupyterLab inside notebooks/"
	@echo "  make strip-notebooks  Clear cell outputs from notebooks/*.ipynb before committing"
	@echo "  make lint             Run ruff linter & formatter check"
	@echo "  make format           Auto-format Python code with ruff"
	@echo "  make typecheck        Run mypy static type checker"
	@echo "  make test             Run full pytest suite"
	@echo "  make run-api          Start FastAPI locally with auto-reload (http://localhost:8000/docs)"
	@echo "  make run-frontend     Start React + Vite + Leaflet UI (http://localhost:5173)"
	@echo "  make docker-build     Build production API Docker image"
	@echo "  make docker-up        Start local API + MLflow stack via docker-compose"

setup:
	$(UV) sync --extra dev

setup-ml:
	$(UV) sync --extra ml --extra dev

setup-eda:
	$(UV) sync --extra ml --extra eda --extra dev

lab:
	$(UV) run jupyter lab notebooks

strip-notebooks:
	$(UV) run jupyter nbconvert --clear-output --inplace notebooks/*.ipynb

lint:
	$(UV) run ruff check src tests
	$(UV) run ruff format --check src tests

format:
	$(UV) run ruff check --fix src tests
	$(UV) run ruff format src tests

typecheck:
	$(UV) run mypy src

test:
	$(UV) run pytest

test-cov:
	$(UV) run pytest --cov=crime_forecaster --cov-report=term-missing

run-api:
	$(UV) run uvicorn crime_forecaster.api.main:app --reload --host 0.0.0.0 --port 8000

run-frontend:
	cd frontend && npm run dev

docker-build:
	docker build -t crime-hotspot-forecaster:local .

docker-up:
	docker compose up --build

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
