.PHONY: install run eval eval-retrieval calibrate test lint typecheck check

PYTHON ?= python
PORT ?= 8000

install:
	$(PYTHON) -m pip install -e '.[dev]'

run: install
	$(PYTHON) -m uvicorn app.main:app --host 0.0.0.0 --port $(PORT)

eval:
	$(PYTHON) -m app.eval

eval-retrieval:
	$(PYTHON) -m app.eval_retrieval

calibrate:
	$(PYTHON) -m app.calibrate_threshold

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .

typecheck:
	$(PYTHON) -m mypy .

check: lint typecheck test

