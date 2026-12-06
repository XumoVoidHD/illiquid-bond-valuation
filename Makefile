PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)
BOOTSTRAP_PYTHON ?= $(shell if command -v python3.12 >/dev/null 2>&1; then echo python3.12; else echo python3; fi)
DATA_DIR ?= data
OUTPUT ?= artifacts/benchmark_report.json
SEED ?= 42

.PHONY: setup run test

setup:
	@$(BOOTSTRAP_PYTHON) -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 'Python 3.12 is required; set BOOTSTRAP_PYTHON=/path/to/python3.12')"
	$(BOOTSTRAP_PYTHON) -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

run:
	@if $(PYTHON) -c "import lightgbm, numpy, pandas, scipy, sklearn" >/dev/null 2>&1; then \
		$(PYTHON) -m src.main --data-dir "$(DATA_DIR)" --output "$(OUTPUT)" --seed $(SEED); \
	else \
		$(MAKE) setup && \
		.venv/bin/python -m src.main --data-dir "$(DATA_DIR)" --output "$(OUTPUT)" --seed $(SEED); \
	fi

test:
	@if $(PYTHON) -c "import pytest, lightgbm, numpy, pandas, scipy, sklearn" >/dev/null 2>&1; then \
		$(PYTHON) -m pytest -q; \
	else \
		$(MAKE) setup && \
		.venv/bin/python -m pytest -q; \
	fi
