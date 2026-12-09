# Installation

REFORM needs Python 3.12. All results were verified with the exact versions in `requirements/lock-cpu.txt`
(CPU) and `requirements/lock-cu128.txt` (GPU, CUDA 12.8); the original training and prediction ran with
torch 2.8.0 + CUDA 12.8 on NVIDIA RTX 4090 and RTX PRO 4500 GPUs.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
# GPU
pip install -r requirements/lock-cu128.txt --extra-index-url https://download.pytorch.org/whl/cu128
# or CPU only (evaluation, statistics, tests)
pip install -r requirements/lock-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e . --no-deps        # the `reform` command and package
pip install pytest==9.2.0          # for the tests
pytest -q
```

## Docker

`docker/Dockerfile` builds the GPU environment from the lock file on Python 3.12 (the CUDA 12.8 libraries come with the
torch wheels; running it needs the NVIDIA container toolkit). The verified environment is the lock file; the Docker
image itself was not used for the paper's results:

```bash
docker build -t reform:1.0.0 -f docker/Dockerfile .
docker run --gpus all -v $PWD/data:/work/data -v $HOME/.cache/huggingface:/root/.cache/huggingface reform:1.0.0 pytest -q
```

## Hardware

* Evaluation, statistics and tests: any CPU, 8 GB RAM.
* Prediction: one GPU with at least 12 GB memory; prediction is CPU-bound (patch cutting, fusion, PNG writing),
  so give each GPU at least 12 CPU cores and 32 GB RAM. Training: one GPU with at least 16 GB memory.
* Disk: 7 GB data, 3 GB VLMs, 1.5 GB released files, about 6 GB of maps and caches for a full re-run.
