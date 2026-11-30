PYTHON ?= python3.12
VENV ?= .venv
PY := $(VENV)/bin/python

.PHONY: setup train test lint format docker-up docker-down

setup:
	$(PYTHON) -m venv "$(VENV)"
	"$(PY)" -m pip install -r requirements.txt

train:
	"$(PY)" -m src.train

test:
	"$(PY)" -m pytest

lint:
	"$(PY)" -m ruff check .
	"$(PY)" -m ruff format --check .

format:
	"$(PY)" -m ruff format .

docker-up:
	mkdir -p models
	docker compose up -d --build --wait --wait-timeout 120

docker-down:
	docker compose down
