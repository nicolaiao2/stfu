.DEFAULT_GOAL := help
.PHONY: help install sync run serve test lint format clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

sync: ## Create the virtualenv and install all dependencies
	uv sync

install: sync ## Alias for `sync`

serve: ## Run the Streamlit app locally (http://localhost:8501)
	uv run streamlit run app.py

run: serve ## Alias for `serve`

test: ## Run the test suite
	uv run pytest

lint: ## Check code style with ruff
	uv run ruff check .

format: ## Auto-format code with ruff
	uv run ruff format .

clean: ## Remove the virtualenv and caches
	rm -rf .venv .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
