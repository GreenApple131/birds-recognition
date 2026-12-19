# Developer entry points. `make` (no target) lists them.
.DEFAULT_GOAL := help
.PHONY: help install hooks lint format test test-integration pre-commit \
	build up up-ml up-obs down ps logs

UV := uv run
COMPOSE := docker compose -f infra/compose/compose.yml
# `down`/`ps` must see services of every profile, or `make down` would leave mlflow/grafana running.
COMPOSE_ALL := $(COMPOSE) --profile ml --profile obs
# DoD of P0-T3: every service healthy within 2 minutes (one-shot jobs: exited with 0).
UP := up --detach --build --wait --wait-timeout 120
S ?=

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

test: ## Run unit tests (integration/e2e need docker compose)
	$(UV) pytest -m "not integration and not e2e"

test-integration: ## Run integration tests against the running stack (make up first)
	$(UV) pytest -m integration

pre-commit: ## Run all pre-commit hooks on all tracked files
	$(UV) pre-commit run --all-files

build: ## Build the api/worker images
	$(COMPOSE) build

up: ## Start the stack and wait until every service is healthy
	$(COMPOSE) $(UP)

up-ml: ## Same as up + MLflow (http://localhost:5001)
	$(COMPOSE) --profile ml $(UP)

up-obs: ## Same as up + Prometheus (:9090) and Grafana (:3000)
	$(COMPOSE) --profile obs $(UP)

down: ## Stop and remove containers of all profiles (data volumes are kept)
	$(COMPOSE_ALL) down

ps: ## Show service status and health
	$(COMPOSE_ALL) ps --all

logs: ## Follow logs: all services, or one with S=worker
	$(COMPOSE_ALL) logs --follow --tail=100 $(S)
