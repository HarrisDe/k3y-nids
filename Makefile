.DEFAULT_GOAL := help
UV ?= uv

.PHONY: help install install-cpu hooks lint format typecheck test check gpu-check clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Install everything incl. TensorFlow + CUDA libs (GPU laptop/server)
	$(UV) sync --extra cuda

install-cpu: ## Install without TensorFlow (what CI does in Step 1)
	$(UV) sync

hooks: ## Install the git pre-commit hooks
	$(UV) run pre-commit install

lint: ## Ruff lint + format check
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format: ## Auto-fix lint issues and format code
	$(UV) run ruff check --fix .
	$(UV) run ruff format .

typecheck: ## mypy on src/
	$(UV) run mypy

test: ## Run the test suite with coverage
	$(UV) run pytest

check: lint typecheck test ## Everything CI runs

gpu-check: ## Configure the GPU and benchmark fp32 vs fp16
	$(UV) run k3y-nids gpu-check

clean: ## Remove caches and build output
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov build dist
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
