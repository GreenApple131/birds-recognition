# Developer entry points. Docker targets (up/down/logs) arrive in P0-T3.
.DEFAULT_GOAL := help
.PHONY: help install hooks lint format test pre-commit

UV := uv run

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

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

pre-commit: ## Run all pre-commit hooks on all tracked files
	$(UV) pre-commit run --all-files
