# Common tasks. Set REFORM_DATA_ROOT to the unpacked benchmark data.
PY ?= python

.PHONY: install-cpu install-gpu test lint paper-tables paper-figures data-tables paper download reproduce-eval reproduce-infer reproduce-full

install-cpu:
	pip install -r requirements/lock-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
	pip install -e . --no-deps
	pip install -r requirements/figures.txt
	pip install pytest==9.2.0 ruff==0.17.6

install-gpu:
	pip install -r requirements/lock-cu128.txt --extra-index-url https://download.pytorch.org/whl/cu128
	pip install -e . --no-deps
	pip install -r requirements/figures.txt
	pip install pytest==9.2.0 ruff==0.17.6

test:
	$(PY) -m pytest -q

lint:
	ruff check .

paper-tables:
	$(PY) scripts/paper_tables.py --out results/paper --check

paper-figures:
	$(PY) scripts/paper_figures.py --out results/paper/figures

# needs the benchmark data (REFORM_DATA_ROOT)
data-tables:
	$(PY) scripts/data_tables.py --out results/paper --check

# everything of the paper that needs no data and no GPU
paper: paper-tables paper-figures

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
