# Developer entry points. `make` (no target) lists them.
.DEFAULT_GOAL := help
.PHONY: help install hooks lint format test test-integration test-e2e load-test pre-commit \
	coverage backup restore-check nb report model build up up-ml up-obs down ps logs

UV := uv run
# --env-file: .env sits in the repo root, while compose would look for it next to compose.yml.
COMPOSE := docker compose --env-file .env -f infra/compose/compose.yml
# `down`/`ps` must see services of every profile, or `make down` would leave mlflow/grafana running.
COMPOSE_ALL := $(COMPOSE) --profile ml --profile obs
# DoD of P0-T3: every service healthy within 2 minutes (one-shot jobs: exited with 0).
UP := up --detach --build --wait --wait-timeout 120
S ?=
NB ?=
RUN ?=
VERSION ?=

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

install: ## Sync the uv workspace and install git hooks
	uv sync
	$(UV) pre-commit install

hooks: ## Install git pre-commit hooks
	$(UV) pre-commit install

lint: ## Lint, check formatting and types (read-only; same as CI)
	$(UV) ruff check .
	$(UV) ruff format --check .
	$(UV) mypy

format: ## Auto-fix lint issues and format code
	$(UV) ruff check --fix .
	$(UV) ruff format .

test: ## Run unit tests (integration/e2e need docker compose); ARGS=--cov measures coverage
	COVERAGE_FILE=.coverage.unit $(UV) pytest -m "not integration and not e2e" $(ARGS)

test-integration: ## Run integration tests against the running stack (make up first)
	COVERAGE_FILE=.coverage.integration $(UV) pytest -m integration $(ARGS)

test-e2e: ## Upload a file to the running stack and wait for the result (needs a default model)
	$(UV) pytest -m e2e

# uvx: locust brings gevent and flask, which nothing else in the project needs.
load-test: ## Load the running stack: ARGS="UploadAndWait -u 5 -t 3m" (tests/load/locustfile.py)
	uvx --from locust==2.48.0 locust -f tests/load/locustfile.py --headless --only-summary \
		--host $${API_URL:-http://localhost:8000} $(ARGS)

# One suite is not enough: the worker is mostly covered by integration tests, audio_core by unit.
# A floor per package, so that a well tested one does not hide another.
coverage: ## Combine the coverage of both suites and check the floors
	$(UV) coverage combine --keep .coverage.unit .coverage.integration
	$(UV) coverage report
	$(UV) coverage report --include="packages/audio_core/*" --fail-under=80 --format=total
	$(UV) coverage report --include="apps/api/*" --fail-under=70 --format=total
	$(UV) coverage report --include="apps/worker/*" --fail-under=70 --format=total

# Runs a clean kernel from top to bottom. The .ipynb stays without outputs (nbstripout); the
# rendered page goes to ml/reports/NB.html (gitignored: it embeds images), figures next to it.
nb: ## Execute a notebook and render it to HTML: make nb NB=01_eda
	@test -n "$(NB)" || { echo "usage: make nb NB=01_eda" >&2; exit 1; }
	$(UV) jupyter nbconvert --execute --to html --output-dir ml/reports ml/notebooks/$(NB).ipynb

# Writes ml/reports/<config name>.md. The test split is for summary reports: ARGS=--test
report: ## Evaluate a training run: make report RUN=ml/runs/baseline-... [ARGS=--test]
	@test -n "$(RUN)" || { echo "usage: make report RUN=ml/runs/<id>" >&2; exit 1; }
	$(UV) python -m birdsound_ml.evaluation.report $(RUN) $(ARGS)

pre-commit: ## Run all pre-commit hooks on all tracked files
	$(UV) pre-commit run --all-files

model: ## Package a run and register it: make model RUN=ml/runs/<id> VERSION=cnn-0.1.0 [ARGS=--default]
	@test -n "$(RUN)" -a -n "$(VERSION)" || { echo "usage: make model RUN=ml/runs/<id> VERSION=cnn-0.1.0" >&2; exit 1; }
	$(UV) python -m birdsound_ml.export.to_onnx $(RUN) $(VERSION)
	$(UV) python -m birdsound_ml.export.register ml/models/$(VERSION) $(ARGS)

backup: .env ## Dump the database into the backup bucket (the stack must run)
	infra/backup/backup.sh

restore-check: .env ## Restore the newest backup into a throw-away Postgres and count the rows
	infra/backup/restore_check.sh

build: .env ## Build the api/worker images
	$(COMPOSE) build

up: .env ## Start the stack and wait until every service is healthy
	$(COMPOSE) $(UP)

up-ml: .env ## Same as up + MLflow (http://localhost:5001)
	$(COMPOSE) --profile ml $(UP)

up-obs: .env ## Same as up + Prometheus (:9090) and Grafana (:3000)
	$(COMPOSE) --profile obs $(UP)

down: .env ## Stop and remove containers of all profiles (data volumes are kept)
	$(COMPOSE_ALL) down

ps: .env ## Show service status and health
	$(COMPOSE_ALL) ps --all

logs: .env ## Follow logs: all services, or one with S=worker
	$(COMPOSE_ALL) logs --follow --tail=100 $(S)

# Not created automatically: copying the template is a conscious step (it holds secrets).
.env:
	@echo "No .env in the repository root. Create it from the template:" >&2
	@echo "    cp .env.example .env" >&2
	@exit 1
