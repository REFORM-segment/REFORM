# GPU environment of REFORM: Python 3.12, torch 2.8.0 + CUDA 12.8 and the locked packages.
FROM python:3.12.8-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /work
COPY requirements/ requirements/
RUN pip install --no-cache-dir -r requirements/lock-cu128.txt --extra-index-url https://download.pytorch.org/whl/cu128 \
 && pip install --no-cache-dir pytest==9.2.0
COPY . .
RUN pip install --no-cache-dir -e . --no-deps
ENV REFORM_DATA_ROOT=/work/data/medclipseg HF_HUB_OFFLINE=1
CMD ["reform", "--help"]
