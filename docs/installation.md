# Installation

REFORM requires Python 3.12. Run the commands from the repository root. Use the CPU lock for the
archived-result checks, map-based evaluation, and tests. Use the CUDA 12.8 lock for the GPU
training and inference workflows. The original GPU runs used torch 2.8.0 with CUDA 12.8 on
NVIDIA RTX 4090 and RTX PRO 4500 cards.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

In Windows PowerShell, use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.
You can also invoke `.\.venv\Scripts\python.exe` in place of `python` without activating
the environment. The commands below work in either shell.

Install one of the two locks in the environment you just created.

```sh
# CPU
python -m pip install -r requirements/lock-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

```sh
# CUDA 12.8
python -m pip install -r requirements/lock-cu128.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

Install the local package and the extras for the test suite, which includes figure generation.

```sh
python -m pip install -e . --no-deps
python -m pip install -r requirements/figures.txt pytest==9.2.0
python -m pytest -q
```

The [CPU CI workflow](../.github/workflows/tests.yml) uses the CPU lock on Ubuntu. The
[reproducibility guide](reproducibility.md) describes the checks performed with the locked environment.

## Docker

`docker/Dockerfile` builds the CUDA environment on Python 3.12. GPU access requires the NVIDIA
Container Toolkit. The Docker image provides the locked runtime and pytest. It skips the
figure-generation test until you install `requirements/figures.txt` inside the container.

```bash
docker build -t reform:1.0.0 -f docker/Dockerfile .
docker run --rm --gpus all reform:1.0.0 python -m pytest -q
```

Mount the necessary data, artifact, and Hugging Face cache directories for reproduction. The
container defaults to offline Hugging Face access. Use `-e HF_HUB_OFFLINE=0` on a container
invocation that runs one of the download scripts. Preserve the mounted cache between download
and inference.

## Hardware

* Evaluation, statistics and tests: CPU with 8 GB RAM.
* Prediction: one GPU with at least 12 GB memory; prediction is CPU-bound (patch cutting, fusion, PNG writing),
  so give each GPU at least 12 CPU cores and 32 GB RAM. Training: one GPU with at least 16 GB memory.
* Disk: allow about 7 GB for the benchmark, 3 GB for VLMs, 1.5 GB for the two artifact archives,
  and roughly 6 GB for maps and caches from a full run. Keep additional space for extraction
  and parallel runs.
