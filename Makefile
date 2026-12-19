.PHONY: install data evaluate test lint

install:
	pip install -e ".[dev]"

data:
	git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git data/DeepPCB || true

evaluate:
	python scripts/evaluate.py --root data/DeepPCB/PCBData --split test.txt

test:
	pytest

lint:
	ruff check .
