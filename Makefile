# Common tasks. Set REFORM_DATA_ROOT to the unpacked benchmark data.
PY ?= python

.PHONY: install-cpu install-gpu test lint paper-tables download reproduce-eval reproduce-infer reproduce-full

install-cpu:
	pip install -r requirements/lock-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
	pip install -e . --no-deps
	pip install pytest==9.2.0 ruff==0.17.6

install-gpu:
	pip install -r requirements/lock-cu128.txt --extra-index-url https://download.pytorch.org/whl/cu128
	pip install -e . --no-deps
	pip install pytest==9.2.0 ruff==0.17.6

test:
	$(PY) -m pytest -q

lint:
	ruff check .

paper-tables:
	$(PY) scripts/paper_tables.py --out results/paper --check

download:
	$(PY) scripts/download_data.py
	$(PY) scripts/download_vlms.py
	$(PY) scripts/download_artifacts.py

reproduce-eval:
	$(PY) scripts/reproduce.py eval

reproduce-infer:
	$(PY) scripts/reproduce.py infer

reproduce-full:
	$(PY) scripts/reproduce.py full
