.PHONY: install lint format typecheck test check up down api migrate

install:
	uv sync --all-groups
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run pyright

test:
	uv run pytest -m "not integration"

check: lint typecheck test

up:
	docker compose -f infra/compose.yaml up -d --build

down:
	docker compose -f infra/compose.yaml down

api:
	uv run uvicorn apps.api.main:app --reload

migrate:
	uv run alembic upgrade head
