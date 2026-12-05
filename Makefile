PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)
DATA_DIR ?= data
OUTPUT ?= artifacts/benchmark_report.json
SEED ?= 42

.PHONY: setup run test

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

run:
	$(PYTHON) -m src.main --data-dir "$(DATA_DIR)" --output "$(OUTPUT)" --seed $(SEED)

test:
	$(PYTHON) -m pytest -q
