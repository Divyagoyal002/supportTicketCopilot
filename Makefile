.PHONY: install run eval eval-retrieval calibrate test lint typecheck check

install:
	python -m pip install -e '.[dev]'

run:
	python -m uvicorn app.main:app --host 0.0.0.0 --port 8000

eval:
	python -m app.eval

eval-retrieval:
	python -m app.eval_retrieval

calibrate:
	python -m app.calibrate_threshold

test:
	python -m pytest

lint:
	python -m ruff check .

typecheck:
	python -m mypy app

check: lint typecheck test

